"""Press skills into parts that act only while the answer is written. The question is read by the frozen small model alone, so in training only the words of the answers cost time."""
from net import *; import random as rnd_
def cut(K, size, micro):
    G = [[]]
    for k in sorted(K, key=size):
        if G[-1] and (len(G[-1]) + 1) * size(k) > micro: G.append([])
        G[-1].append(k)
    return G
def example(prompt, words, which, top=None, w=None, goal=None): return dict(prompt=list(prompt), words=list(words), which=which, top=top, w=w, goal=goal)
class Lessons:
    """examples prepared once: keys and values of the questions, and the stream of the answers below the first changed layer"""
    def __init__(s, S, E, l0, info=True):
        t0 = time.time(); s.S, s.E, s.l0 = S, E, l0; s.X = [None] * len(E); s.KV = [None] * len(E); CS = S.cs(4096); S.pack()
        for g in cut(range(len(E)), lambda k: len(E[k]["prompt"]) + len(E[k]["words"]), 7000):
            Tp = max(len(E[k]["prompt"]) - 1 for k in g); Ta = max(len(E[k]["words"]) for k in g); B = len(g); x, y, see, pos, posa = s.lay(g, Tp, Ta); r1 = [c[pos][:, None] for c in CS]; r2 = [c[posa][:, None] for c in CS]; m1 = ((torch.ones(Tp, Tp, dtype=torch.bool).tril()[None] & see[:, None]) | torch.eye(Tp, dtype=torch.bool)[None])[:, None]; m2 = torch.cat([see[:, None].expand(B, Ta, Tp), torch.ones(Ta, Ta, dtype=torch.bool).tril()[None].expand(B, Ta, Ta)], 2)[:, None]; kv = []
            for i in range(S.nl):
                gv = []; x = S.layer(i, x, r1, m1, give=gv)
                if i < l0: y = S.layer(i, y, r2, m2, past=gv[0])
                else: kv.append(gv[0])
            for r, k in enumerate(g): n = len(E[k]["prompt"]) - 1; s.X[k] = y[r, :len(E[k]["words"])].to(BF).clone(); s.KV[k] = [(a[r, :, Tp - n:].clone(), b[r, :, Tp - n:].clone()) for a, b in kv]
        S.packed = S.phead = None; s.words = sum(len(e["words"]) for e in E)
        if info: print(f"  prepared {len(E)} examples, {s.words} words of answers, {time.time()-t0:.0f}s", flush=True)
    def lay(s, g, Tp, Ta):
        E, S = s.E, s.S; pad = torch.tensor([Tp - (len(E[k]["prompt"]) - 1) for k in g]); x = S.emb[torch.tensor([[0] * int(p) + E[k]["prompt"][:-1] for k, p in zip(g, pad)])].float(); y = S.emb[torch.tensor([([E[k]["prompt"][-1]] + E[k]["words"][:-1] + [0] * Ta)[:Ta] for k in g])].float(); see = torch.arange(Tp)[None] >= pad[:, None]; pos = (torch.arange(Tp)[None] - pad[:, None]).clamp_min(0); posa = torch.arange(Ta)[None] + (Tp - pad)[:, None]; return x, y, see, pos, posa
    def logp(s, g, part=None, R=None):
        """log chances of all words at every place of the answers of the examples g, one below the other"""
        E, S = s.E, s.S; CS = S.cs(4096); B = len(g); Tp = max(len(E[k]["prompt"]) - 1 for k in g); Ta = max(len(E[k]["words"]) for k in g); y = torch.zeros(B, Ta, S.d); see = torch.zeros(B, Tp, dtype=torch.bool); posa = torch.zeros(B, Ta, dtype=torch.long); kv = [[torch.zeros(B, s.KV[g[0]][0][0].shape[0], Tp, S.hd, dtype=BF) for _ in range(2)] for _ in range(S.nl - s.l0)]
        for r, k in enumerate(g):
            n = len(E[k]["prompt"]) - 1; y[r, :len(E[k]["words"])] = s.X[k].float(); see[r, Tp - n:] = True; posa[r] = torch.arange(Ta) + n
            for a, b in zip(kv, s.KV[k]): a[0][r, :, Tp - n:] = b[0]; a[1][r, :, Tp - n:] = b[1]
        ro = [c[posa][:, None] for c in CS]; m = torch.cat([see[:, None].expand(B, Ta, Tp), torch.ones(Ta, Ta, dtype=torch.bool).tril()[None].expand(B, Ta, Ta)], 2)[:, None]
        for i in range(s.l0, S.nl): y = S.layer(i, y, ro, m, R, part, past=kv[i - s.l0])
        h = torch.cat([y[r, :len(E[k]["words"])] for r, k in enumerate(g)]); return F.log_softmax(S.logits(h[None])[0], -1)
    def loss(s, g, part, R):
        """sum over the examples of the mean distance per word"""
        E = s.E; lp = s.logp(g, part, R); a = 0; out = []
        for k in g:
            e = E[k]; n = len(e["words"]); l = lp[a:a + n]; a += n; w = torch.ones(n) if e["w"] is None else torch.tensor(e["w"]).float()
            if e["top"] is None: z = -l[torch.arange(n), torch.tensor(e["goal"] or e["words"])]
            else: i_, p = e["top"]; q = p.float().exp(); z = -(q * l.gather(1, i_.long())).sum(1) - (1 - q.sum(1)).clamp_min(0) * (1 - l.gather(1, i_.long()).exp().sum(1)).clamp_min(1e-6).log()
            out.append((z * w).sum() / w.sum().clamp_min(1))
        return torch.stack(out)
def learn(L, part, steps, per, lr, lra=None, micro=1400, warm=2, info=5, seed=0, decay=0.0):
    t0 = time.time(); E = L.E; lra = lra or lr; rnd = rnd_.Random(seed); by = {}; [by.setdefault(e["which"], []).append(k) for k, e in enumerate(E)]; Q = {k: [] for k in by}; P = {n: v.clone().requires_grad_() for n, v in part.p.items()}; hi = lambda n: n in ("a", "g", "u") or n.endswith(".a"); G = [dict(params=[v for n, v in P.items() if not hi(n)], base=lr)] + ([dict(params=[v for n, v in P.items() if hi(n)], base=lra)] if any(hi(n) for n in P) else []); opt = torch.optim.AdamW(G, lr=lr, betas=(0.9, 0.95), weight_decay=decay); hist = []
    for st in range(steps):
        B = []
        for k in by:
            for _ in range(min(per, len(by[k]))):
                if not Q[k]: Q[k] = by[k][:]; rnd.shuffle(Q[k])
                B.append(Q[k].pop())
        for g in opt.param_groups: g["lr"] = g["base"] * min(1, (st + 1) / warm) * (1 - 0.9 * st / steps)
        tot = 0
        for g in cut(B, lambda k: len(E[k]["words"]), micro):
            with torch.enable_grad(): part.p = P; R = part.rows(torch.tensor([E[k]["which"] for k in g])); part.at = torch.zeros(len(g), dtype=torch.long); l = L.loss(g, part, R).sum(); (l / len(B) * len(by)).backward()
            tot += l.item()
        opt.step(); opt.zero_grad(); hist.append(tot / len(B))
        if info and ((st + 1) % info == 0 or st == 0): print(f"  step {st+1}/{steps} left to learn per word {sum(hist[-info:])/len(hist[-info:]):.3f}  {time.time()-t0:.0f}s", flush=True)
    part.p = {n: v.detach() for n, v in P.items()}; part.at = None; return hist
