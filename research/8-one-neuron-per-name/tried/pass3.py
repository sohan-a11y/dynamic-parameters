"""One streamed pass of a big model: what it would say (whole distribution) on thousands of teaching questions, and many tests of what the name really needs."""
import sys, json; sys.path.insert(0, "/home/claude/recall")
from quest import *; from graft import Map, L, O
repo, tag, nteach, ntest = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); J = json.load(open("/home/claude/recall/items.json")); test, cal = J["test"], J["cal"]; t0 = time.time(); M = Net(repo, keep=False)
g0, s0 = L(f"{tag}_grade"), L("S3_test_grade"); mr, sr = g0["g"]["right"], s0["g0"]["right"]; only = [i for i in range(len(test)) if mr[i] and not sr[i]]; both = [i for i in range(len(test)) if mr[i] and sr[i]]; pick = only[:ntest * 3 // 4] + both[:ntest // 4]; items = [test[i] for i in pick]; pos = {tuple(x): r for r, x in enumerate(g0["order"])}
tk = [i for i in range(len(cal)) if cal[i]["pop"] >= 300][:nteach]; Te = Quest(M, [cal[i] for i in tk], answers=1); XT = Te.begin(); print("teaching questions", len(tk), "words", Te.words, "name words", len(Te.nm), flush=True)
V = Quest(M, items, answers=3); rows = torch.tensor([pos[(pick[k], j)] for k, j in V.nm]); print("tests on", len(items), "questions, words each", V.words, flush=True); SB = {}
def small(l):
    if l not in SB: SB[l] = L(f"S3_testnames_{l}")[rows]
    return SB[l]
X = {}; mode = {}
def add(name, **k): X[name] = V.begin(); mode[name] = k
add("full")
for k in (4, 8, 12, 16, 20): add(f"frozen after {k}", freeze=k)
for k0, l in ((4, 4), (8, 8), (12, 10)): add(f"small model up to {k0}", start=k0, H=Map(L(f"S3_cal_{l}"), L(f"{tag}_cal_{k0}"), 0.3)(small(l)))
for k in (0.01, 0.03, 0.1, 0.3): add(f"{k:.0%} of the neurons", top=k)
add("no attention after 6", noatt=6); add("no attention after 12", noatt=12)
add("small up to 8, then 10% neurons, frozen after 16", start=8, H=mode["small model up to 8"]["H"], top=0.1, freeze=16)
add("10% neurons, no attention after 6, frozen after 16", top=0.1, noatt=6, freeze=16)
print("tests", len(X), "words in all", Te.words + len(X) * V.words, flush=True); use = {}
def cut(v, k, dn, mu): a = (v.float() - mu).abs() * dn; q = max(1, int(a.shape[-1] * k)); own = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, a.topk(q, -1).indices, True); return torch.where(own, v, mu.to(v.dtype))
for i, W in layers(M, log=4):
    dn = W["mlp.down_proj"].float().norm(dim=0); acc = [0, 0]
    def look(b, j, where, v, ctx):
        if where == "neurons": z = v[b["r"], b["c"]].float(); acc[0] = acc[0] + z.sum(0); acc[1] += len(z)
        return v
    XT = Te.step(M, i, W, XT, look); mu = acc[0] / acc[1]
    if (i + 1) % 2 == 0: torch.save(Te.at(XT).to(BF), f"{O}{tag}_teach_{i+1}.pt")
    torch.save(mu, f"{O}{tag}_mu_{i}.pt")
    for name in X:
        m = mode[name]
        def hook(b, j, where, v, ctx, m=m):
            if j < m.get("start", 0): return v
            if where == "neurons" and "top" in m: v = v.clone(); v[b["r"], b["c"]] = cut(v[b["r"], b["c"]], m["top"], dn, mu)
            if where == "attn" and m.get("noatt", 99) <= j: v = v.clone(); v[b["r"], b["c"]] = 0
            return v
        old = V.at(X[name]) if m.get("freeze", 99) <= i else None; X[name] = V.step(M, i, W, X[name], hook if ("top" in m or "noatt" in m) else None)
        if old is not None: V.put(X[name], old)
        if m.get("start") == i + 1: V.put(X[name], m["H"])
        if (i + 1) in (8, 10, 12, 14, 16, 18, 20) and ("top" in m or "noatt" in m or "start" in m or name == "full"): torch.save(V.at(X[name]).to(BF), f"{O}{tag}_v_{list(X).index(name)}_{i+1}.pt")
out = {}; no = set(range(ntest * 3 // 4 if len(only) >= ntest * 3 // 4 else len(only)))
for name in X:
    g = V.grade(X[name]); r = g["right"]; o = torch.tensor([k in no for k in range(len(items))]); out[name] = dict(right=r.float().mean().item(), only=r[o].float().mean().item(), first=g["first"].float().mean().item(), lp=g["lp"].mean().item()); print(f"{name:52s} right {out[name]['right']:.0%} (facts the small one lacks {out[name]['only']:.0%}) first word {out[name]['first']:.0%} log chance {out[name]['lp']:.2f}", flush=True)
json.dump(dict(out=out, names=list(X), pick=pick), open(f"{O}{tag}_pass3.json", "w")); torch.save(dict(pick=pick, nm=V.nm), f"{O}{tag}_v_order.pt")
g = Te.grade(XT, top=48); torch.save(dict(items=tk, nm=Te.nm, g=g, dist=Te.dist, tgt=[r["tgt"] for r in Te.R], say=Te.say), f"{O}{tag}_teach.pt"); print("teaching facts right", g["right"].float().mean().item(), f"{time.time()-t0:.0f}s", flush=True)
