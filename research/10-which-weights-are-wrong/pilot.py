"""Which calculated correction works? One backward pass over 24 lessons, then arithmetic; judged on 12 other lessons of the same skill (how much is left to learn per word).
usage: pilot.py skills"""
from core import *
L0, LAST = 8, 27; KS = sys.argv[1].split(","); TMP = os.path.join(HERE, "tmp"); os.makedirs(TMP, exist_ok=True); t0 = time.time(); clock = lambda: f"{time.time()-t0:.0f}s"
S = Ray(); S.l0 = L0; K_ = json.load(open(XO + "keep.json")); from rounds import getpart
E, part = pool(S, KS, 24, 12, more=[("keep" if j % 3 else "keep_held", S.prompt(x["q"]), x["words"]) for j, x in enumerate(K_[::2])])
L = Talks(S, E, L0); P3, D3 = getpart(S, "bank3"); w_ = lambda K, k: {q: D3["kinds"].index(k) for q in K}
print("lessons", {k: (len(a), len(b)) for k, (a, b) in part.items()}, clock(), f"{memory():.1f} GB", flush=True)
kt, kh = part["keep"][0], part["keep_held"][0]; base = {k: L.mean(part[k][1]) for k in KS}; keep0 = L.mean(kh); print("left to learn: alone", {k: round(v, 3) for k, v in base.items()}, "pressed part", {k: round(L.mean(part[k][1], P3, w_(part[k][1], k)), 3) for k in KS}, "| general talk", round(keep0, 3), clock(), flush=True)
del P3
for i in range(L0): S.W[i] = None                                          # the lower layers are only needed to prepare the lessons
def save(name, X, D, who): torch.save(dict(X=X, D=D, who=who), f"{TMP}/{name}.pt")
def load_(name): return torch.load(f"{TMP}/{name}.pt", mmap=True)
def thin(X, D, who, n, seed=0): j = torch.randperm(len(who), generator=torch.Generator().manual_seed(seed))[:n]; return {k: v[j].clone() for k, v in X.items()}, {k: v[j].clone() for k, v in D.items()}, who[j]
save("care", *thin(*L.pulls(kt, draw=True), 900)); print("what the model cares about in general talk: read", clock(), f"{memory():.1f} GB", flush=True)
def solve(Y, Y0, rho=1.0):
    """Y (Y0'Y0/M + lam)^-1 with lam = rho x mean eigenvalue; directions that general talk uses a lot are left alone"""
    M, d = Y0.shape; lam = rho * float(Y0.pow(2).sum()) / M / d; C = torch.linalg.cholesky(lam * M * torch.eye(M) + Y0 @ Y0.T); return (Y - torch.cholesky_solve(Y0 @ Y.T, C).T @ Y0) / lam
def build(name, how):
    """the calculated correction for all matrices, and how much it should help for one unit of strength"""
    f = load_(name); u = f["who"].unique(); J = [(f["who"] == e).nonzero()[:, 0] for e in u]; c = load_("care") if how == "kfac" else None; dd, gain, cuts = {}, {}, {}
    for i in range(L0, LAST + 1):
        for n in NAMES:
            X, D = f["X"][i, ROLE[n]].float(), f["D"][i, n].float() / len(u)
            if how == "plain": v = g = D.T @ X
            if how == "kfac": v = solve(D, c["D"][i, n].float()).T @ solve(X, c["X"][i, ROLE[n]].float()); g = D.T @ X
            if how == "sure":
                g = torch.zeros(D.shape[1], X.shape[1]); q = torch.zeros_like(g)
                for j in J: G = (D[j] * len(u)).T @ X[j]; g += G; q += G * G
                g /= len(u); q = (q / len(u)).sqrt(); v = g / (q + q.mean() * .1); a = v.abs().flatten(); s_ = a[torch.randint(len(a), (400000,), generator=torch.Generator().manual_seed(1))]; cuts[i, n] = [float(s_.quantile(1 - p)) for p in (.01, .001, .0001)]; gain[i, n] = [float((g * v).sum())] + [float((g * v)[v.abs() >= t].sum()) for t in cuts[i, n]]
            else: gain[i, n] = [float((g * v).sum())]
            m = float(v.abs().max()); dd[i, n] = (v / m).to(BF); dd.setdefault("scale", {})[i, n] = m
    return dd, gain, cuts
def search(k, dd, gain, label, Z=(.25, .5, 1, 2, 4, 8, 16, 32)):
    """the strength: tried on a few values, judged on the checking lessons (only reading, no training)"""
    S.dd = dd; best = (base[k], 0); o = []
    for z in Z:
        S.eta = z * base[k] / gain; v = L.mean(part[k][1]); o.append(round(v, 3))
        if v < best[0]: best = (v, S.eta)
        if v > max(2 * best[0], base[k] * 1.3): break
    S.eta = best[1]; kp = L.mean(kh) if best[1] else keep0; tr = L.mean(part[k][0]) if best[1] else float("nan"); print(f"  {k:13s} {label:30s} {base[k]:.3f} -> {best[0]:.3f} (own lessons {tr:.3f}) | general talk {keep0:.3f} -> {kp:.3f} | {o} {clock()}", flush=True); S.dd = None; RES.append(dict(kind=k, way=label, base=base[k], left=best[0], own=tr, keep0=keep0, keep=kp, tried=o)); return best
RES = []; numbers = sum(S.W[L0][full(n)].numel() for n in NAMES) * (LAST - L0 + 1); print(f"{numbers/1e9:.2f} billion weights get a vote", flush=True)
for k in KS:
    save("k", *L.pulls(part[k][0])); import gc; gc.collect(); print(k, "votes counted", clock(), f"{memory():.1f} GB", flush=True)
    for how in ("plain", "kfac"): dd, gain, _ = build("k", how); search(k, dd, sum(v[0] for v in gain.values()), {"plain": "all weights, plain pull", "kfac": "all weights, general talk spared"}[how]); del dd
    dd, gain, cuts = build("k", "sure"); G = [sum(v[j] for v in gain.values()) for j in range(4)]; search(k, dd, G[0], "all weights, by how sure")
    for j, p in enumerate(("1%", "0.1%", "0.01%")):
        for q, t in cuts.items(): w = dd[q]; w[w.abs() < t[j] / dd["scale"][q]] = 0
        search(k, dd, G[j + 1], f"surest {p} only")
        if j == 1: sh = {q: (torch.roll(v, (1357, 411), (0, 1)) if q != "scale" else v) for q, v in dd.items()}; search(k, sh, G[2], "same changes, wrong places", (1, 4, 16)); del sh
    del dd; json.dump(RES, open(XO + f"pilot_{'_'.join(KS)[:30]}.json", "w"), indent=0)
print("DONE", clock(), f"{memory():.1f} GB")
