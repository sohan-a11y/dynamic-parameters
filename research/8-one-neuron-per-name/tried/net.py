"""A small, open runner for normal (dense) Llama and Qwen3 models. Weights stay in memory (small model) or stream from Hugging Face layer by layer (big model)."""
import sys, os, json, math, time, re, torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer
sys.path.insert(0, "/home/claude/neurons")
from lw import Src, rope, rot
torch.set_grad_enabled(False); torch.set_num_threads(2)
BF = torch.bfloat16

def norm(x, w, eps):
    y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(BF)

class Net:
    def __init__(s, repo, keep=True, threads=32, log=None):
        s.repo = repo; s.S = Src(repo, threads=threads); c = s.c = s.S.cfg; s.d = c["hidden_size"]; s.nh = c["num_attention_heads"]
        s.hd = c.get("head_dim") or s.d // s.nh; s.eps = c.get("rms_norm_eps", 1e-5); s.nl = c["num_hidden_layers"]; s.log = log
        t = f"/tmp/tok_{repo.replace('/', '_')}.json"
        if not os.path.exists(t): open(t, "wb").write(s.S.file("tokenizer.json"))
        s.tok = Tokenizer.from_file(t); s.W = {}; s.keep = keep
        s.all = list(s.S.map or s.S.head(s.S.one)[0]); s.tie = c.get("tie_word_embeddings", False) or "lm_head.weight" not in s.all
        s.emb = s.S.get(["model.embed_tokens.weight"])["model.embed_tokens.weight"]
        s.fn = s.S.get(["model.norm.weight"])["model.norm.weight"]; s._head = None
        if keep:
            for i in range(s.nl): s.W[i] = s.read(i)
            s.head()
    def head(s):
        if s._head is None: s._head = s.emb if s.tie else s.S.get(["lm_head.weight"])["lm_head.weight"]
        return s._head
    def read(s, i):
        p = f"model.layers.{i}."; w = s.S.get([n for n in s.all if n.startswith(p) and n.endswith("weight")]); return {n[len(p):-7]: v for n, v in w.items()}
    def cs(s, T): return rope(s.c, torch.arange(T))
    def attn(s, W, h, cs, past=None, mask=None):
        B, T, _ = h.shape; f = lambda n: F.linear(h, W["self_attn." + n]).view(B, T, -1, s.hd).transpose(1, 2)
        q, k, v = f("q_proj"), f("k_proj"), f("v_proj")
        if "self_attn.q_norm" in W: q = norm(q, W["self_attn.q_norm"], s.eps); k = norm(k, W["self_attn.k_norm"], s.eps)
        c = [y.to(BF) for y in cs]; q = rot(q, c); k = rot(k, c)
        if past is not None: k = torch.cat([past[0], k], 2); v = torch.cat([past[1], v], 2)
        kv = (k, v); r = s.nh // k.shape[1]
        if r > 1: k = k.repeat_interleave(r, 1); v = v.repeat_interleave(r, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and past is None)
        return F.linear(y.transpose(1, 2).reshape(B, T, -1), W["self_attn.o_proj"]), kv
    def block(s, W, i, x, cs, hook=None, past=None, mask=None, kv=False):
        """x: float32 stream [B,T,d]. hook(i, where, value, ctx) may change the attention output, the neurons or the result."""
        a, k = (None, None) if hook and getattr(hook, "no_attn", lambda i: False)(i) else s.attn(W, norm(x, W["input_layernorm"], s.eps), cs, past, mask)
        if a is not None:
            if hook: a = hook(i, "attn", a, None)
            x = x + a.float()
        h = norm(x, W["post_attention_layernorm"], s.eps); z = F.silu(F.linear(h, W["mlp.gate_proj"])) * F.linear(h, W["mlp.up_proj"])
        if hook: z = hook(i, "neurons", z, (W, h, x))
        x = x + F.linear(z, W["mlp.down_proj"]).float()
        if hook: x = hook(i, "out", x, None)
        return (x, k) if kv else x
    def logits(s, x): return F.linear(norm(x, s.fn, s.eps), s.head()).float()
    def enc(s, t): return s.tok.encode(t, add_special_tokens=False).ids
    def stream(s, batches, visit, layers=None, hook=None, start=None):
        """batches: list of id tensors [B,T] (or float streams if start is a layer). visit(i, b, x) sees every batch after layer i (i=-1: word vectors)."""
        X = [s.emb[b].float() for b in batches] if start is None else batches; first = 0 if start is None else start; last = s.nl if layers is None else layers
        if start is None:
            for b, x in enumerate(X): visit(-1, b, x)
        cs = s.cs(max(x.shape[1] for x in X)); nx = ThreadPoolExecutor(1); t0 = time.time(); wait = 0; get = (lambda i: s.W[i]) if s.keep else s.read
        fut = nx.submit(get, first)
        for i in range(first, last):
            t = time.time(); W = fut.result(); wait += time.time() - t; fut = nx.submit(get, i + 1) if i + 1 < last else None
            for b in range(len(X)):
                T = X[b].shape[1]; hk = (lambda *a, b=b: hook(b, *a)) if hook else None
                if hk is not None and hasattr(hook, "no_attn"): hk.no_attn = lambda i, b=b: hook.no_attn(b, i)
                X[b] = s.block(W, i, X[b], [c[:T] for c in cs], hk); visit(i, b, X[b])
            del W
            if s.log and ((i + 1) % s.log == 0 or i + 1 == last): print(f"  layer {i+1}/{last} {time.time()-t0:.0f}s, read {s.S.bytes/1e9:.1f} GB, waited {wait:.0f}s", flush=True)
        return X

def pack(seqs, most=2048):
    """sort by length, cut into right-padded batches; returns [(item numbers, ids tensor)]"""
    o = sorted(range(len(seqs)), key=lambda k: len(seqs[k])); out = []; cur = []
    for k in o:
        if cur and (len(cur) + 1) * len(seqs[k]) > most: out.append(cur); cur = []
        cur.append(k)
    if cur: out.append(cur)
    r = []
    for c in out: T = len(seqs[c[-1]]); r.append((c, torch.tensor([seqs[k] + [0] * (T - len(seqs[k])) for k in c])))
    return r

def ridge(X, Y, lam=0.01, w=None):
    """best straight-line translation X -> Y with offset; returns (A, mx, my): y = (x - mx) @ A + my"""
    mx, my = X.mean(0), Y.mean(0); X0 = X - mx; Y0 = Y - my; G = X0.T @ X0; G += torch.eye(len(G)) * G.diagonal().mean() * lam
    return torch.linalg.solve(G, X0.T @ Y0), mx, my
