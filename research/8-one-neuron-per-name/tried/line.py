"""A normal model as: a small straight-line path at home + a few neurons called per word.
Each layer: result = L x + b  +  the k neurons that stray most from what the straight line expects of them. L is refitted while passing so that the thin model returns to the exact model's track.
usage: line.py repo tag ncal ntest k1,k2,... [lam] [repair 0/1]"""
import sys, json, gc; sys.path.insert(0, "/home/claude/recall")
from quest import *; import random
repo, tag, ncal, ntest = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); KS = [int(x) for x in sys.argv[5].split(",")]; lam = float(sys.argv[6]) if len(sys.argv) > 6 else 0.03; fix = int(sys.argv[7]) if len(sys.argv) > 7 else 1
t0 = time.time(); M = Net(repo, keep=os.path.isdir(repo)); ff = M.c["intermediate_size"]; NL = M.nl; print("loaded", f"{time.time()-t0:.0f}s", NL, M.d, ff, flush=True)
pop = json.load(open("/home/claude/recall/popular.json")); names = {x["sub"] for x in pop}; it = json.load(open("/home/claude/recall/items.json")); cal = [x for x in it["cal"] + it["test"] if x["sub"] not in names and len(x["sub"]) > 1]; random.Random(7).shuffle(cal)
C = Quest(M, cal[:ncal], answers=1, most=1500); Q = Quest(M, pop[:ntest], answers=4, most=1500); print("words to fit on", C.words, "test words", Q.words, flush=True)
def valid(q, b): return torch.tensor([[t < len(q.R[k]["t"]) for t in range(b["ids"].shape[1])] for k in b["k"]])
VC = {id(b): valid(C, b) for g in C.G for b in g["B"]}; VQ = {id(b): valid(Q, b) for g in Q.G for b in g["B"]}
CE, QE = C.begin(), Q.begin(); CV = {k: C.begin(dt=torch.float32) for k in KS}; QV = {k: Q.begin(dt=torch.float32) for k in KS}; log = []; use = {k: [] for k in KS}
def solve(H, Y, lam): G = H.T @ H; s = G.diagonal().mean(); return torch.linalg.solve(G + torch.eye(len(G)) * s * lam, H.T @ Y)
for i, W in layers(M):
    D = W["mlp.down_proj"]; dn = D.float().norm(dim=0); G = torch.zeros(M.d + 1, M.d + 1); K = torch.zeros(M.d + 1, ff); s1 = torch.zeros(ff); s2 = torch.zeros(ff); n = 0; one = 1.0
    def look(b, j, where, v, ctx):
        global n
        if where == "neurons" and b is not None:
            m = VC[id(b)]; h = F.pad(ctx[1][m].float(), (0, 1), value=one); z = v[m].float(); G.add_(h.T @ h); K.add_((h.to(BF).T @ z.to(BF)).float()); s1.add_(z.sum(0)); s2.add_(z.pow(2).sum(0)); n += len(z)
        return v
    CE = C.step(M, i, W, CE, look); QE = Q.step(M, i, W, QE); sc = G.diagonal().mean(); A = torch.linalg.solve(G + torch.eye(len(G)) * sc * lam, K); tot = ((s2 - s1 ** 2 / n) * dn ** 2).sum(); left = ((s2 - 2 * (A * K).sum(0) + (A * (G @ A)).sum(0)) * dn ** 2).sum() / tot; left = left.item(); A = A.to(BF); del K; gc.collect()
    row = [i, left]
    for k in KS:
        R = None; st = []
        def thin(b, j, where, v, ctx):
            """v: all neurons on the thin model's own stream; keep only the k that stray most from the straight line"""
            if where != "neurons": return v
            h = F.pad(ctx[1].float(), (0, 1), value=one).to(BF); e = h @ A; z = (v - e).float(); a = z.abs() * dn; ix = a.topk(k, -1).indices; keep = torch.zeros_like(z).scatter_(-1, ix, z.gather(-1, ix)); out = e + keep.to(BF)
            if collect: HS[id(b)] = ctx[1]; m = VC[id(b)]; hh = F.pad(ctx[1][m].float(), (0, 1), value=one); t = ce[id(b)][m].float() - ctx[2][m].float() - F.linear(out[m], D).float(); G2.add_(hh.T @ hh); K2.add_(hh.T @ t)
            return out
        ce = {id(b): x for (_, xs), g in zip(CE, C.G) for x, b in zip(xs, g["B"])}; G2 = torch.zeros(M.d + 1, M.d + 1); K2 = torch.zeros(M.d + 1, M.d); collect = bool(fix); HS = {}; NX = C.step(M, i, W, CV[k], thin); collect = False
        if fix:
            R = torch.linalg.solve(G2 + torch.eye(len(G2)) * G2.diagonal().mean() * lam, K2)
            def mend(b, j, where, v, ctx):
                if where == "neurons": mend.h = ctx[1]; return thin(b, j, where, v, ctx)
                if where == "out": return v + (F.pad(mend.h.float(), (0, 1), value=one) @ R)
                return v
            for (_, xs), g in zip(NX, C.G):
                for x, b in zip(xs, g["B"]): x += F.pad(HS[id(b)].float(), (0, 1), value=one) @ R
            CV[k] = NX; HS = None; QV[k] = Q.step(M, i, W, QV[k], mend)
        else: CV[k] = NX; QV[k] = Q.step(M, i, W, QV[k], thin)
        st = None; e0 = e1 = 0.0
        for (_, xs), (_, ys), g in zip(QV[k], QE, Q.G):
            for x, y, b in zip(xs, ys, g["B"]): m = VQ[id(b)]; y = y[m].float(); e0 += (x[m] - y).pow(2).sum().item(); e1 += (y - y.mean(0)).pow(2).sum().item()
        row.append(e0 / e1)
    log.append(row)
    if i < 2 or (i + 1) % 4 == 0 or i + 1 == NL: print(f"layer {i+1}/{NL} {time.time()-t0:.0f}s  straight line leaves {left:.0%}; off the exact track: " + ", ".join(f"k={k} {r:.0%}" for k, r in zip(KS, row[2:])), flush=True)
g0 = Q.grade(QE); r0 = g0["right"]
def dist(X):
    out = {}
    for (_, xs), g in zip(X, Q.G):
        for x, b in zip(xs, g["B"]):
            last = torch.tensor([Q.R[k]["ask"][0] for k in b["k"]]); lg = F.log_softmax(M.logits(x[torch.arange(len(last)), last].float()[None])[0], -1)
            for r, k in enumerate(b["k"]): out[k] = lg[r]
    return out
ref = dist(QE); print("exact model right", int(r0.sum()), "of", len(r0), flush=True); res = {}
for k in KS:
    g = Q.grade(QV[k]); d = dist(QV[k]); kl = sum((ref[j].exp() * (ref[j] - d[j])).sum().item() for j in d) / len(d); r = g["right"]; res[k] = dict(kept=r[r0].float().mean().item(), kl=kl, right=r.float().mean().item()); print(f"k={k} ({k/ff:.1%} of the neurons per word): facts kept {res[k]['kept']:.0%}  first word {g['first'][r0].float().mean():.0%}  KL {kl:.3f}  right in all {res[k]['right']:.0%}  {time.time()-t0:.0f}s", flush=True)
json.dump(dict(res=res, log=log, args=sys.argv), open(f"/home/claude/recall/line_{tag}.json", "w"))
