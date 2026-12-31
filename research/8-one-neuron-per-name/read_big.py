"""Step 1. Read a big NORMAL model (every neuron in every word, no experts) once, straight from Hugging Face, and keep only what it says about the names on a list.
Every piece of weight is used for all questions at once and then dropped. Nothing of the big model is written to disk; memory holds the words of the questions and a few pieces.
What is kept: its 48 best words, with their chances, at every place of the answer.
usage: read_big.py repo tag n,many,land,code [system text] [largest neuron table in bytes]"""
import math, queue, resource, sys
from quest import *; from tokenizers import Tokenizer

class Stream:
    def __init__(s, repo, threads=48, look=2.6e9, slab=4096, zmax=5.5e9, log=10):
        s.S = Src(repo, threads=threads); c = s.c = s.S.cfg; s.d = c["hidden_size"]; s.nh = c["num_attention_heads"]; s.hd = c.get("head_dim") or s.d // s.nh; s.eps = c.get("rms_norm_eps", 1e-5); s.nl = c["num_hidden_layers"]; s.look, s.slab, s.zmax, s.log = look, slab, zmax, log; s.tok = Tokenizer.from_str(s.S.file("tokenizer.json").decode()); s.all = set(s.S.names())
    def enc(s, t): return s.tok.encode(t, add_special_tokens=False).ids
    def cs(s, T): return rope(s.c, torch.arange(T))
    def pickup(s, n, want):
        """only the rows of the word table that are needed"""
        u_ = torch.tensor(sorted(set(want)))
        with ThreadPoolExecutor(32) as p: out = list(p.map(lambda i: s.S.row(n, i), u_.tolist()))
        T = torch.zeros(int(u_.max()) + 1, dtype=torch.long); T[u_] = torch.arange(len(u_)); return T, torch.cat(out)
    def plan(s, N):
        """the order in which the pieces arrive; a very wide layer is read again for the next group of words, so that its neurons fit in memory"""
        s.parts = {}
        for i in range(s.nl):
            p = f"model.layers.{i}."
            for t in ("input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm"):
                if p + t + ".weight" in s.all: yield p + t + ".weight", 0, s.S.shape(p + t + ".weight")[0]
            g = p + "mlp.gate_proj.weight"
            if g in s.all:
                ff = s.S.shape(g)[0]; np_ = max(1, math.ceil(N * ff * 2 / s.zmax)); s.parts[i] = (ff, np_); R = max(256, s.slab * s.d // ff); yield p + "post_attention_layernorm.weight", 0, s.d
                for _ in range(np_):
                    for x in range(0, ff, s.slab): yield g, x, min(ff, x + s.slab); yield p + "mlp.up_proj.weight", x, min(ff, x + s.slab)
                    for x in range(0, s.d, R): yield p + "mlp.down_proj.weight", x, min(s.d, x + R)
    def run(s, Q):
        t0 = time.time(); T, E = s.pickup("model.embed_tokens.weight", [t for g in Q.G for t in g["pre"][0].tolist()] + [t for g in Q.G for b in g["B"] for t in b["ids"].flatten().tolist()]); X = [[E[T[g["pre"]]].float(), [E[T[b["ids"]]].float() for b in g["B"]]] for g in Q.G]
        N = sum(x[0].shape[1] + sum(y.shape[0] * y.shape[1] for y in x[1]) for x in X); P = list(s.plan(N)); q = queue.Queue(); have = [0]; cv = threading.Condition(); s.wait = 0; print("words through the big model:", N, flush=True)
        size = lambda n, a, b: (b - a) * math.prod(s.S.shape(n)[1:]) * 2; some = ThreadPoolExecutor(4)
        def feed():
            """asks for the pieces in their order, four at a time, and never more than fit into the memory that is set aside for waiting pieces"""
            try:
                for x in P:
                    with cv:
                        while have[0] > s.look: cv.wait()
                        have[0] += size(*x)
                    q.put((x, some.submit(s.S.rows, *x)))
            except Exception as e: q.put((None, e))
        threading.Thread(target=feed, daemon=True).start(); k = 0
        def nxt():
            nonlocal k
            t = time.time(); x, w = q.get()
            if x is None: raise w
            w = w.result(); s.wait += time.time() - t
            with cv: have[0] -= size(*x); cv.notify()
            k += 1; return x, w
        flat = lambda: torch.cat([z for x in X for z in [x[0][0]] + [y.reshape(-1, s.d) for y in x[1]]])
        for i in range(s.nl):
            p = f"model.layers.{i}."; W = {}
            while k < len(P) and P[k][0].startswith(p) and ".mlp." not in P[k][0] and "post_attention" not in P[k][0]: (n, _, _), w = nxt(); W[n[len(p):-7]] = w
            if "self_attn.q_proj" in W:
                for x, g in zip(X, Q.G):
                    a, kv = attention(s, W, norm(x[0], W["input_layernorm"], s.eps), [c[:g["P"]] for c in Q.cs]); x[0] = x[0] + a.float()
                    for j, b in enumerate(g["B"]): y = x[1][j]; B = y.shape[0]; a, _ = attention(s, W, norm(y, W["input_layernorm"], s.eps), Q.rope(b), past=(kv[0].expand(B, -1, -1, -1), kv[1].expand(B, -1, -1, -1)), mask=b["m"]); x[1][j] = y + a.float()
            del W
            if k < len(P) and P[k][0] == p + "post_attention_layernorm.weight":
                _, w = nxt(); h = norm(flat(), w, s.eps); ff, np_ = s.parts[i]; O = torch.zeros(len(h), s.d); step = math.ceil(len(h) / np_)
                for c0 in range(0, len(h), step):
                    hh = h[c0:c0 + step]; Z = torch.empty(len(hh), ff, dtype=BF)
                    while k < len(P) and P[k][0] == p + "mlp.gate_proj.weight": (_, a, b), g_ = nxt(); _, u_ = nxt(); Z[:, a:b] = F.silu(F.linear(hh, g_)) * F.linear(hh, u_); del g_, u_
                    while k < len(P) and P[k][0] == p + "mlp.down_proj.weight": (_, a, b), w = nxt(); O[c0:c0 + step, a:b] = F.linear(Z, w).float(); del w
                    del Z
                a = 0
                for x in X:
                    m = x[0].shape[1]; x[0] = x[0] + O[a:a + m][None]; a += m
                    for j, y in enumerate(x[1]): m = y.shape[0] * y.shape[1]; x[1][j] = y + O[a:a + m].view(y.shape); a += m
                del O, h
            if (i + 1) % s.log == 0 or i + 1 == s.nl: print(f"  layer {i+1}/{s.nl} {time.time()-t0:.0f}s, read {s.S.bytes/1e9:.0f} GB, waited {s.wait:.0f}s", flush=True)
        s.fn = s.S.rows("model.norm.weight"); return X

def said(s, Q, X, top=48):
    """for every question: does the big model's own first choice, word after word, spell an accepted answer? and its best words at every place"""
    pl = [(gi, bi, r, c) for gi, g in enumerate(Q.G) for bi, b in enumerate(g["B"]) for r, c in zip(b["ar"].tolist(), b["ac"].tolist())]; h = norm(torch.stack([X[gi][1][bi][r, c] for gi, bi, r, c in pl]), s.fn, s.eps); n = "lm_head.weight" if "lm_head.weight" in s.all else "model.embed_tokens.weight"; V = s.S.shape(n)[0]; L = torch.empty(len(h), V)
    for a in range(0, V, 16384): L[:, a:a + 16384] = F.linear(h, s.S.rows(n, a, min(V, a + 16384))).float()
    L = F.log_softmax(L, -1); a = 0; out = [None] * len(Q.R)
    for g in Q.G:
        for b in g["B"]:
            for k in b["k"]:
                r = Q.R[k]; m = len(r["ask"]); l = L[a:a + m]; a += m; am = l.argmax(-1); tg = torch.tensor(r["tgt"]); hit = am == tg; own = torch.tensor(r["own"]); gt = l[torch.arange(m), tg]; best = max(((bool(hit[own == j].all()), float(gt[own == j].sum()), -j) for j in range(r["nc"]))); w = own == -best[2]; tv, ti = l[w].topk(top, -1)
                out[k] = dict(right=best[0], lp=best[1], first=int(am[0]), words=tg[w].tolist(), top=(ti.int(), tv.half()))
    return out

if __name__ == "__main__":
    from exam_items import items, SHORT, END
    a = sys.argv; repo, tag = a[1], a[2]; which = [int(z) for z in a[3].split(",")]; sysm = a[4] if len(a) > 4 else ""; zmax = float(a[5]) if len(a) > 5 else 5.5e9; t0 = time.time()
    pre = "<|begin_of_text|>" + (f"<|start_header_id|>system<|end_header_id|>\n\n{sysm}<|eot_id|>" if sysm else "") + f"<|start_header_id|>user<|end_header_id|>\n\n{SHORT} "; I = [dict(x, pre=pre, post=END) for x in items(*which)]; M = Stream(repo, zmax=zmax); Q = Quest(M, I, answers=3); print("questions", len(I), flush=True); o = said(M, Q, M.run(Q)); peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    os.makedirs("out", exist_ok=True); torch.save(dict(out=o, repo=repo, read=M.S.bytes, seconds=time.time() - t0, waited=M.wait, args=a[1:], peak=peak), f"out/said_{tag}.pt"); print(f"{tag}: read {M.S.bytes/1e9:.0f} GB, peak memory {peak:.1f} GB, {time.time()-t0:.0f}s, waited for the network {M.wait:.0f}s", flush=True)
    for st in dict.fromkeys(x["set"] for x in I): r = [y["right"] for x, y in zip(I, o) if x["set"] == st]; print(f"  {st}: right {sum(r)} of {len(r)}", flush=True)
