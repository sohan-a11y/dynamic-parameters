"""Do facts survive when a normal model's feed-forward layers are swapped for callable parts? usage: tc_test.py model scope kinds(,) nitems out"""
import sys, json, gc, resource; sys.path.insert(0, "/home/claude/recall")
from gemma import *; import data as D
repo, scope, kinds, n, out = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4]), sys.argv[5]; t0 = time.time(); M = Gemma(repo); P = PartSrc(scope)
J = json.load(open("/home/claude/recall/popular.json")); items = [dict(x, pre=GPRE, post=GPOST) for x in J[:n]]; Q = Quest(M, items, answers=4, most=1500); print("questions", len(items), "words", Q.words, flush=True); mid = M.nl // 2
V = {"exact": None}
for k in kinds: V[f"{k}: every layer"] = dict(kind=k)
k = kinds[0]; V[f"{k}: upper half"] = dict(kind=k, lo=mid); V[f"{k}: lower half"] = dict(kind=k, hi=mid)
X = {v: Q.begin(dt=torch.float32) for v in V}; fv = {k: [] for k in kinds}; nf = {k: [] for k in kinds}
def masks(b): m = torch.zeros(b["ids"].shape, dtype=torch.bool); m[b["r"], b["c"]] = True; return m

for i, W in layers(M, log=None):
    t = time.time(); Pk = None; gc.collect(); Pk = {k: P.layer(i, k) for k in kinds}; wait = time.time() - t
    st = {k: [0, 0, 0, 0, 0] for k in kinds}
    def watch(b, j, where, h, ctx):
        if where != "instead": return h
        y = M.ffn(W, h); ok = torch.zeros(b["ids"].shape, dtype=torch.bool)
        for r, q in enumerate(b["k"]): ok[r, :len(Q.R[q]["t"])] = True
        hh, yy = h[ok], y[ok]
        for k in kinds:
            if i == 0 and "flip" not in Pk[k]: a = [((fire(dict(Pk[k], flip=fl), hh)[0] - yy).pow(2).sum()).item() for fl in (False, True)]; FL[k] = a[1] < a[0]
            z, c = fire(dict(Pk[k], flip=FL.get(k, False)), hh); s = st[k]; s[0] += (z - yy).pow(2).sum().item(); s[1] += yy.pow(2).sum().item(); s[2] = s[2] + yy.sum(0); s[3] += len(yy); s[4] += c.float().sum().item()
        return y
    if i == 0: FL = {}
    X["exact"] = Q.step(M, i, W, X["exact"], watch)
    for k in kinds: s = st[k]; fv[k].append(s[0] / (s[1] - (s[2].pow(2).sum() / s[3]).item())); nf[k].append(s[4] / s[3])
    for v, m in V.items():
        if m is None: continue
        on = m.get("lo", 0) <= i < m.get("hi", 999); part = dict(Pk[m["kind"]], flip=FL[m["kind"]])
        def hook(b, j, where, h, ctx, m=m, part=part):
            if where != "instead" or not on: return None if where == "instead" else h
            B, T, dd = h.shape; z = fire(part, h.reshape(-1, dd))[0].view(B, T, dd)
            if "where" in m: k_ = masks(b); k_ = k_ if m["where"] == "name" else ~k_; z = torch.where(k_[..., None], z, M.ffn(W, h))
            return z
        X[v] = Q.step(M, i, W, X[v], hook)
    if i < 2 or (i + 1) % 4 == 0 or i + 1 == M.nl: print(f"layer {i+1}/{M.nl} {time.time()-t0:.0f}s read {P.S.bytes/1e9:.0f}+{M.S.bytes/1e9:.0f} GB waited {wait:.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB  " + "  ".join(f"{k}: missed {fv[k][-1]:.0%}, parts per word {nf[k][-1]:.0f}" for k in kinds), flush=True)
base = None; R = {}; SAY = {}
for v in V:
    g = Q.grade(X[v]); say = list(Q.say); r = g["right"]
    SAY[v] = say
    if base is None: base, bs = r, say
    R[v] = dict(right=r.float().mean().item(), kept=r[base].float().mean().item(), same=sum(a == b for a, b in zip(say, bs)) / len(bs)); print(f"{v:48s} right {R[v]['right']:.0%}  of the facts the exact model knows {R[v]['kept']:.0%}  same first word {R[v]['same']:.0%}", flush=True)
for a in range(8): print(items[a]["q"], "|", items[a]["obj"], "|", {v: M.tok.decode([SAY[v][a]]) for v in V}, flush=True)
json.dump(dict(R=R, missed=fv, parts=nf), open(f"/home/claude/recall/{out}.json", "w"))
