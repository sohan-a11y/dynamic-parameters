"""Press what the big model knows about a name into one new neuron of the small model: the name calls it, its value is added to the small model's stream at layer l.
usage: rows.py tag nfacts l steps lr"""
import sys, json; sys.path.insert(0, "/home/claude/recall")
from teach2 import *; import phr
tag, nf, l, steps, lr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]); t0 = time.time(); S = Net("/home/claude/hf/L3"); J = json.load(open("/home/claude/recall/items.json")); test = J["test"]
gM, gS = L("M8_grade"), L("S3_test_grade"); mr, sr = gM["g"]["right"], gS["g0"]["right"]; only = [test[i] for i in range(1000) if mr[i] and not sr[i] and test[i]["prop"] in phr.P][:nf]; print("facts that only the big model knows", len(only), flush=True)
def desk(which, answers): return Desk(S, [dict(x, fact=k) for k, it in enumerate(only) for x in phr.items(it, which)], l, answers=answers, most=1400)
tr, te = desk(0, 1), desk(1, 4); fact = lambda d: torch.tensor([d.Q.items[k]["fact"] for k, _ in d.Q.nm]); ft, fe = fact(tr), fact(te); size = tr.own[tr.Q.last].norm(dim=1).mean().item(); print("ready", f"{time.time()-t0:.0f}s", "words per step", tr.Q.words, "size of a state", round(size, 2), flush=True)
def report(name, d, f, fc):
    g = d.grade(f); r = g["right"]; k = torch.tensor([it["fact"] for it in d.Q.items]); print(f"{name:40s} right {r.float().mean():.0%}  first word {g['first'].float().mean():.0%}  {time.time()-t0:.0f}s", flush=True); return r
report("small model alone, test wording", te, None, fe)
V = torch.zeros(len(only), S.d, requires_grad=True); opt = torch.optim.Adam([V], lr=lr * size / S.d ** 0.5); plug = lambda d, fc: (lambda i, x: x + V[fc[i]] * d.Q.last[i][:, None])
for st in range(steps):
    tot = 0; n = 0
    for gi, bi in tr.J:
        b = tr.Q.G[gi]["B"][bi]; tg = torch.tensor([t for k in b["k"] for t in tr.Q.R[k]["tgt"]])
        with torch.enable_grad(): x = tr.fwd(gi, bi, plug(tr, ft)(b["i"], tr.own[b["i"]])); lp = F.log_softmax(S.logits(x[b["ar"], b["ac"]][None])[0], -1); los = -lp[torch.arange(len(tg)), tg].sum() / 3; los.backward()
        tot += los.item(); n += len(b["k"]) / 3
    for g in opt.param_groups: g["lr"] = lr * size / S.d ** 0.5 * (1 - 0.8 * st / steps)
    opt.step(); opt.zero_grad(); print(f"  step {st+1} loss per fact {tot/n:.2f}  neuron size {V.detach().norm(dim=1).mean()/size:.2f}  {time.time()-t0:.0f}s", flush=True)
    if (st + 1) in (steps // 2, steps):
        with torch.no_grad(): report("  with the called neuron, known wording", tr, plug(tr, ft), ft) if st + 1 == steps else None; r = report("  with the called neuron, new wording", te, plug(te, fe), fe)
torch.save(dict(V=V.detach(), only=only, l=l, size=size), f"/home/claude/recall/st/rows_{tag}.pt")
