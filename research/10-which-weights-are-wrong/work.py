"""Calculated parts: the pulls of a few lessons are turned by a formula (natural gradient with both factors; general talk is spared) into a small change of the model's own matrices, kept with r rows and columns. No training steps: read the lessons once, calculate, choose the strength on other lessons. Passes > 1: read the same lessons again with what was calculated before, and calculate the rest.
usage: work.py out skills lessons passes ranks [rho]"""
from core import *
L0, LAST = 8, 27; LAY = range(L0, LAST + 1)
class Care:
    """what general talk uses: inputs and pulls of 900 words, drawn from the model itself"""
    def __init__(s, L, K, rho, n=900):
        s.rho = rho; s.Y, s.C = {}, {}; words = sum(len(L.E[k]["words"]) for k in K); G = L.pulls(K, draw=True, thin=min(1, n / words), name="care")
        for i in LAY:
            for k, Y in G.layer(i).items(): M, d = Y.shape; lam = rho * float(Y.pow(2).sum()) / M / d; s.Y[i, k] = Y.to(BF); s.C[i, k] = (torch.linalg.cholesky(lam * M * torch.eye(M) + Y @ Y.T), lam)
        G.drop()
    def spare(s, k, Y):
        if s.rho >= 1e6: return Y
        C, lam = s.C[k]; Y0 = s.Y[k].float(); return (Y - torch.cholesky_solve(Y0 @ Y.T, C).T @ Y0) / lam
def small(D, X, r, seed=0):
    """the r strongest directions of D'X"""
    g = torch.Generator().manual_seed(seed); k = min(r + 12, *D.shape, X.shape[1]); Q = torch.linalg.qr(D.T @ (X @ torch.randn(X.shape[1], k, generator=g)))[0]; Q = torch.linalg.qr(D.T @ (X @ (X.T @ (D @ Q))))[0]; U, S_, V = torch.linalg.svd((Q.T @ D.T) @ X, full_matrices=False); return (Q @ U[:, :r] * S_[:r]).T, V[:r]      # b (r, out), a (r, in)
def sample(o): return torch.arange(0, o, 128)
def calc(L, K, care, r, part=None, tag=None, strong=None):
    """(part with r rows, how much it should help for strength 1)"""
    S = L.S; G = L.pulls(K, part=part, strong=strong); N = len(K); P = {}; gain = 0; who = G.who; half = torch.tensor([K.index(int(x)) % 2 for x in who]) if tag else None; VOTE, WHERE = {}, {}
    for n in NAMES: o, i = S.W[L0][full(n)].shape; P[n + ".a"] = torch.zeros(1, len(LAY), r, i); P[n + ".b"] = torch.zeros(1, len(LAY), r, o)
    for j, i in enumerate(LAY):
        V = G.layer(i); Xs = {t: V[t] for t in ("h", "oi", "m", "di")}; Xt = {t: care.spare((i, t), v) for t, v in Xs.items()}
        for n in NAMES:
            d = V[n] / N
            if tag: o = sample(d.shape[1]); VOTE[i, n] = [(lambda m: m / m.pow(2).mean().sqrt().clamp_min(1e-20))(2 * d[half == h][:, o].T @ Xs[ROLE[n]][half == h]).half() for h in (0, 1)]; WHERE[i, n] = [float(torch.linalg.matrix_norm(d.T @ (Xs[ROLE[n]] @ torch.randn(d.shape[1] * 0 + Xs[ROLE[n]].shape[1], 24, generator=torch.Generator().manual_seed(1))))) / 24 ** .5, float(d.pow(2).sum()), float(Xs[ROLE[n]].pow(2).sum())]
            b, a = small(care.spare((i, n), d), Xt[ROLE[n]], r); gain += float(((d @ b.T) * (Xs[ROLE[n]] @ a.T)).sum()); P[n + ".a"][0, j] = a; P[n + ".b"][0, j] = b
    if tag: torch.save(dict(vote=VOTE, where=WHERE, words=len(who)), f"{XO}vote_{tag}.pt")
    return P, gain
def shell(S, P, r): q = Part.__new__(Part); q.form, q.layers, q.r, q.on, q.K, q.at, q.p = "lora", list(LAY), r, NAMES, 1, None, P; return q
def scaled(P, e): return {n: v * e if n.endswith(".b") else v for n, v in P.items()}
def tune(L, K, base, P, gain, r, old=None, r0=0, Z=(1, 2, 3, 4.5, 7, 11)):
    """the strength: a few values, judged on lessons that were not used for the calculation"""
    w = {k: 0 for k in K}; best = (base, 0); o = []
    for z in Z:
        e = z * base / max(gain, 1e-9); Q = scaled(P, e); Q = Q if old is None else {n: torch.cat([old[n], Q[n]], 2) for n in Q}; v = L.mean(K, shell(L.S, Q, r + r0), w); o.append(round(v, 3))
        if v < best[0]: best = (v, e)
        elif len(o) > 1 and v > o[-2]: break
        elif v > 1.5 * base: break
    return best, o
if __name__ == "__main__":
    out, KS, N, PASS, RK = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), [int(x) for x in sys.argv[5].split(",")]; rho = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0; t0 = time.time(); clock = lambda: f"{time.time()-t0:.0f}s"; S = Ray(); S.l0 = L0; K_ = json.load(open(XO + "keep.json")); HELD = 10; E, sets = pool(S, KS, N, HELD, more=[("keep" if j % 3 else "keep_held", S.prompt(x["q"]), x["words"]) for j, x in enumerate(K_[::3])]); L = Talks(S, E, L0)
    for i in range(L0): S.W[i] = None
    f = torch.ops.mkldnn._reorder_linear_weight; S.packed = [None] * L0 + [{full(n): f(S.W[i][full(n)], 128) for n in (*NAMES, "k_proj")} for i in LAY]; kh = sets["keep_held"][0]; keep0 = L.mean(kh); care = Care(L, sets["keep"][0], rho); print(f"prepared {clock()} {memory():.1f} GB, general talk {keep0:.3f}", flush=True); res = []; allp = {r: [] for r in RK}
    for k in KS:
        tr, he = sets[k]; b0 = L.mean(he)
        for r in RK:
            P, v, r_ = None, b0, 0
            for p in range(PASS):
                import gc, ctypes; gc.collect(); ctypes.CDLL('libc.so.6').malloc_trim(0)
                t1 = time.time(); Q, g = calc(L, tr, care, r, shell(S, P, r_) if P else None, k if p == 0 and r == RK[0] else None); (v2, e), o = tune(L, he, v, Q, g, r, P, r_, Z=(1, 2, 3, 4.5, 7) if p == 0 else (.3, .6, 1, 1.7, 2.6, 4))
                if not e or (p and v2 > .93 * v): print(f"  {k} r {r} pass {p+1}: nothing more to gain {o}", flush=True); break
                Q = scaled(Q, e); P = Q if P is None else {n: torch.cat([P[n], Q[n]], 2) for n in Q}; r_ += r; kp = L.mean(kh, shell(S, P, r_), {q: 0 for q in kh}); res.append(dict(kind=k, r=r, step=p + 1, before=v, left=v2, keep=kp, tried=o, seconds=time.time() - t1)); print(f"  {k:13s} r {r:3d} pass {p+1}: {v:.3f} -> {v2:.3f} | general talk {keep0:.3f} -> {kp:.3f} | {o} {time.time()-t1:.0f}s {memory():.1f} GB", flush=True); v = v2
            allp[r].append((k, P, r_)); torch.save([(k_, {n: x.half() for n, x in P_.items()} if P_ else None, q_) for k_, P_, q_ in allp[r]], f"{XO}part_{out}_r{r}.pt")
        json.dump(res, open(f"{XO}work_{out}.json", "w"), indent=0)
    print("DONE", clock())
