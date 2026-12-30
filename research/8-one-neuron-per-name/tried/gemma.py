"""Gemma 3 runner with the same handles as net.Net, and the open 'transcoders' (Gemma Scope 2): each feed-forward layer rewritten as a dictionary of callable parts."""
from net import *
from quest import Quest, layers

GPRE = "<bos><start_of_turn>user\n"; GPOST = " Reply with only the answer, nothing else.<end_of_turn>\n<start_of_turn>model\n"
def rms(x, w, eps=1e-6): y = x.float(); return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * (1 + w.float())

class Gemma:
    def __init__(s, repo, threads=32, log=None):
        s.S = Src(repo, threads=threads); c = s.S.cfg; c = s.c = c.get("text_config", c); s.d = c["hidden_size"]; s.nh = c.get("num_attention_heads", 8); s.hd = c.get("head_dim", 256); s.nl = c["num_hidden_layers"]; s.qs = c.get("query_pre_attn_scalar", 256) ** -0.5; s.log = log; s.keep = False; s.W = {}
        t = f"/tmp/tok_{repo.replace('/', '_')}.json"
        if not os.path.exists(t): b = s.S.file("tokenizer.json"); open(t, "wb").write(b)
        s.tok = Tokenizer.from_file(t); s.all = list(s.S.map or s.S.head(s.S.one)[0]); s.p = next(n for n in s.all if n.endswith("embed_tokens.weight"))[:-len("embed_tokens.weight")]
        s.emb0 = s.S.get([s.p + "embed_tokens.weight"])[s.p + "embed_tokens.weight"]; s.fn = s.S.get([s.p + "norm.weight"])[s.p + "norm.weight"]; s.emb = _Emb(s.emb0, s.d ** 0.5); s.pat = c.get("sliding_window_pattern", 6)
    def enc(s, t): return s.tok.encode(t, add_special_tokens=False).ids
    def read(s, i): p = f"{s.p}layers.{i}."; w = s.S.get([n for n in s.all if n.startswith(p) and n.endswith("weight")]); return {n[len(p):-7]: v for n, v in w.items()}
    def cs(s, T):
        out = []
        for th, f in ((s.c.get("rope_theta", 1e6), (s.c.get("rope_scaling") or {}).get("factor", 1.0)), (s.c.get("rope_local_base_freq", 1e4), 1.0)):
            q = 1 / (th ** (torch.arange(0, s.hd, 2).float() / s.hd)) / f; a = torch.arange(T).float()[:, None] * q[None]; a = torch.cat([a, a], -1); out += [a.cos(), a.sin()]
        return out
    def block(s, W, i, x, cs, hook=None, past=None, mask=None, kv=False):
        g = (i + 1) % s.pat == 0; c = [y.to(BF) for y in (cs[:2] if g else cs[2:])]; h = rms(x, W["input_layernorm"]).to(BF); B, T, _ = h.shape
        f = lambda n: F.linear(h, W["self_attn." + n]).view(B, T, -1, s.hd).transpose(1, 2); q = rms(f("q_proj"), W["self_attn.q_norm"]).to(BF); k = rms(f("k_proj"), W["self_attn.k_norm"]).to(BF); v = f("v_proj"); q = rot(q, c); k = rot(k, c)
        if past is not None: k = torch.cat([past[0], k], 2); v = torch.cat([past[1], v], 2)
        new = (k, v); r = s.nh // k.shape[1]
        if r > 1: k = k.repeat_interleave(r, 1); v = v.repeat_interleave(r, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and past is None, scale=s.qs); a = rms(F.linear(y.transpose(1, 2).reshape(B, T, -1), W["self_attn.o_proj"]), W["post_attention_layernorm"])
        if hook: a = hook(i, "attn", a, None)
        x = x + a; h = rms(x, W["pre_feedforward_layernorm"]); y = None
        if hook: y = hook(i, "instead", h, (W, x))                         # a full stand-in for the feed-forward part
        if y is None: y = s.ffn(W, h, hook, i)
        x = x + y
        if hook: x = hook(i, "out", x, None)
        return (x, new) if kv else x
    def ffn(s, W, h, hook=None, i=0):
        z = F.gelu(F.linear(h.to(BF), W["mlp.gate_proj"]), approximate="tanh") * F.linear(h.to(BF), W["mlp.up_proj"])
        if hook: z = hook(i, "neurons", z, (W, h, None))
        return rms(F.linear(z, W["mlp.down_proj"]), W["post_feedforward_layernorm"])
    def logits(s, x): return F.linear(rms(x, s.fn).to(BF), s.emb0).float()

class _Emb:
    def __init__(s, e, f): s.e, s.f = e, f
    def __getitem__(s, i): return s.e[i].float() * s.f

class Parts:
    """one layer's dictionary: x -> which parts fire -> their vectors are added; plus a small straight-line path"""
    def __init__(s, src, i, kind):
        w = src.get([f"transcoder_all/layer_{i}_width_{kind}/params.safetensors"]) if False else None
class PartSrc:
    """reads one layer's dictionary from Hugging Face and keeps it in half precision while it arrives"""
    def __init__(s, repo): s.S = _Raw(repo)
    def layer(s, i, kind, dec=True):
        t = s.S.load(f"transcoder_all/layer_{i}_width_{kind}/params.safetensors", skip=() if dec else ("w_dec",)); return dict(E=t["w_enc"].to(BF), D=t["w_dec"].to(BF) if "w_dec" in t else None, be=t["b_enc"].float(), bd=t["b_dec"].float(), th=t["threshold"].float(), A=t.get("affine_skip_connection"), i=i, kind=kind)
class _Raw(Src):
    def __init__(s, repo, threads=32): s.repo = repo; s.local = False; s.pool = ThreadPoolExecutor(threads); s.h = {}; s.url = {}; s.bytes = 0; import threading; s.lock = threading.Lock(); s.map = None
    def load(s, f, skip=()):
        h, o = s.head(f); J = []; out = {}; C = 16 << 20
        for n, m in h.items():
            if n == "__metadata__" or n in skip: continue
            a, b = m["data_offsets"]; big = (b - a) > 200 << 20; flat = torch.empty((b - a) // 4, dtype=BF if big else torch.float32); out[n] = flat.view(m["shape"])
            for x in range(a, b, C): J.append((flat, (x - a) // 4, o + x, o + min(b, x + C)))
        def job(j): flat, p, a, b = j; d = bytearray(s.rng(f, a, b)); s.bytes += len(d); v = torch.frombuffer(d, dtype=torch.float32); flat[p:p + len(v)] = v.to(flat.dtype)
        list(s.pool.map(job, J)); return out

def fire(P, h, cut=192, want=False):
    """h [n, d] (after the layer's norm) -> output [n, d], and how many parts fired per word"""
    Y = []; N = []; K = []
    for x in h.split(cut):
        a = (x.to(BF) @ P["E"].to(BF)).float() + P["be"]; m = a > P["th"].clamp_min(0); a = a.mul_(m); y = (a.to(BF) @ P["D"]).float() + P["bd"]
        if P["A"] is not None: y = y + (x.float() @ P["A"].float() if P.get("flip") else F.linear(x.float(), P["A"].float()))
        Y.append(y); N.append(m.sum(-1)); K.append(tuple(m.nonzero(as_tuple=True)) if want else None)
    return (torch.cat(Y), torch.cat(N), K) if want else (torch.cat(Y), torch.cat(N))
