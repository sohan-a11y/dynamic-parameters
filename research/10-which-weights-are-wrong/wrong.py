"""The direct test: a program marks the weights that the lessons call wrong, writes new numbers only there, once, and the model answers new questions. Control: the same changes written in other places.
usage: wrong.py skill"""
from core import *; import free_exam as FE
L0, LAST = 8, 27; k = sys.argv[1]; t0 = time.time(); clock = lambda: f"{time.time()-t0:.0f}s"; S = Ray(); S.l0 = L0; K_ = json.load(open(XO + "keep.json")); E, sets = pool(S, [k], 24, 12, more=[("keep_held", S.prompt(x["q"]), x["words"]) for x in K_[::9]]); L = Talks(S, E, L0); tr, he = sets[k]; kh = sets["keep_held"][0]
for i in range(L0): S.W[i] = None
G = L.pulls(tr, name="w"); S.W = [None] * 28; import gc, ctypes; trim = lambda: (gc.collect(), ctypes.CDLL("libc.so.6").malloc_trim(0))
for e in tr: L.KV[e] = L.X[e] = None
trim(); S.S.file  # the weights are read again in the packed form
base_ = S.S; f = torch.ops.mkldnn._reorder_linear_weight; S.W = [{n: base_.rows(f"model.layers.{i}.{n}.weight") for n in ("input_layernorm", "post_attention_layernorm")} for i in range(28)]; S.packed = [{full(n): f(base_.rows(f"model.layers.{i}.{full(n)}.weight"), 128) for n in (*NAMES, "k_proj")} for i in range(28)]; S.phead = f(S.emb, 128); S.head = None; S.light = True
b0, kp0 = L.mean(he), L.mean(kh); who = G.who; J = [(who == e).nonzero()[:, 0] for e in who.unique()]; M = len(J); print(f"{k}: left to learn {b0:.3f}, general talk {kp0:.3f}, {len(who)} words of {M} lessons, {clock()} {memory():.1f} GB", flush=True); dd, gain, cut_, place = {"scale": {}}, {}, {}, {}; PS = (.01, .001, .0001); num = 0
S.phead = None; S.head = S.emb; trim()
for i in range(L0, LAST + 1):
    trim(); V = G.layer(i)
    for n in NAMES:
        X, D = V[ROLE[n]], V[n]; g = torch.zeros(D.shape[1], X.shape[1]); q = torch.zeros_like(g); h1 = None
        for c, j in enumerate(J): g_ = D[j].T @ X[j]; g += g_; q.addcmul_(g_, g_)
        g /= M; q = (q / M).sqrt_(); v = g / (q + q.mean() * .1); a = v.abs(); s_ = a.flatten()[torch.randint(a.numel(), (400000,), generator=torch.Generator().manual_seed(1))]; cut_[i, n] = [float(s_.quantile(1 - p)) for p in PS]; gain[i, n] = [float((g * v)[a >= t].sum()) for t in cut_[i, n]] + [float((g * v).sum())]; num += a.numel()
        m = float(a.max()); dd[i, n] = (v / m).to(BF); dd["scale"][i, n] = m
del V, X, D, g, q, v, a, s_, g_; trim()
print(f"{num/1e9:.2f} billion weights judged, {clock()} {memory():.1f} GB", flush=True); json.dump({f"{i} {n}": v for (i, n), v in gain.items()}, open(XO + f"gain_{k}.json", "w"))
I = [i for i in FE.sets(["everyday", "data/free.json", "data/free2.json"]) if i[1] == k]; zero = Part.__new__(Part); zero.form, zero.layers, zero.r, zero.on, zero.K, zero.at, zero.p, zero.scale = "vec", [27], 1, (), 1, None, dict(v=torch.zeros(1, 1, S.d)), [1.0]; RES = dict(kind=k, base=b0, keep0=kp0)
def exam(label):
    O = S.gen([S.prompt(FIRST[KINDS[k][1]] + "\n\n" + q) for _, _, q, _ in I], zero, [0] * len(I), most=220, batch=64, calc=True); R = [dict(q=q, answer=S.text(o), right=bool(FE.good(s, S.text(o), q))) for (_, _, q, s), (o, _) in zip(I, O)]; return sum(r["right"] for r in R), R
def form(packed):
    for q in cut_: dd[q] = f(dd[q], 32) if packed else dd[q].to_dense()
def go(label, j, Z):
    form(True)
    g = sum(v[j] for v in gain.values()); best = (b0, 0); o = []
    for z in Z:
        S.dd, S.eta = dd, z * b0 / g; v = L.mean(he); o.append(round(v, 3))
        if v < best[0]: best = (v, S.eta)
        elif len(o) > 1 and v > o[-2]: break
    S.eta = best[1]; kp = L.mean(kh) if best[1] else kp0; n, R = exam(label) if best[1] else (None, None); RES[label] = dict(left=best[0], keep=kp, tried=o, right=n, of=len(I), R=R); print(f"  {label:34s} {b0:.3f} -> {best[0]:.3f} | general talk {kp0:.3f} -> {kp:.3f} | right {n} of {len(I)} | {o} {clock()}", flush=True); S.dd = None; form(False); json.dump(RES, open(XO + f"wrong_{k}.json", "w"), ensure_ascii=False, indent=0)
S.dd = None; n, R = exam("alone"); RES["alone"] = dict(right=n, of=len(I)); print(f"  alone: right {n} of {len(I)} {clock()}", flush=True)
for j, (p, Z) in enumerate(zip(("1%", "0.1%", "0.01%"), ((2, 3.5, 5), (1, 2, 3.5, 5), (.5, 1, 2, 4)))):
    cnt = 0
    for q, t in cut_.items(): w = dd[q]; w[w.abs() < t[j] / dd["scale"][q]] = 0; cnt += int((w != 0).sum())
    print(f"  {cnt/1e6:.2f} million weights", flush=True); go(f"surest {p} rewritten", j, Z)
    if j < 2:
        for q in cut_: dd[q] = torch.roll(dd[q], (1357 % dd[q].shape[0], 411), (0, 1))
        go(f"same changes, other places ({p})", j, (1, 3.5, 12))
        for q in cut_: dd[q] = torch.roll(dd[q], (-(1357 % dd[q].shape[0]), -411), (0, 1))
print("DONE", clock())
