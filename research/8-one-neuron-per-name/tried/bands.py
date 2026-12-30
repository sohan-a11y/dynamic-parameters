"""When must a neuron be called? Every neuron of a normal model gets a default (what it says when nobody calls it) and a weight (how much its deviation matters for the answer).
usage: bands.py repo tag ncal ntest"""
import sys, json, gc; sys.path.insert(0, "/home/claude/recall")
from quest import *; import random
repo, tag, ncal, ntest = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); O = "/home/claude/recall/st/"; t0 = time.time(); M = Net(repo); print("loaded", f"{time.time()-t0:.0f}s", M.nl, M.d, M.c["intermediate_size"], flush=True)
pop = json.load(open("/home/claude/recall/popular.json")); names = {x["sub"] for x in pop}; it = json.load(open("/home/claude/recall/items.json")); cal = [x for x in it["cal"] + it["test"] if x["sub"] not in names and len(x["sub"]) > 1 and x["pop"] >= 200]; random.Random(7).shuffle(cal); cal = cal[:ncal]
ff = M.c["intermediate_size"]; NL = M.nl; dn = torch.stack([M.W[i]["mlp.down_proj"].float().norm(dim=0) for i in range(NL)])
C = Quest(M, cal, answers=1, most=1200); print("words to learn from", C.words, flush=True)
def cls(q, b):
    """0 name, 1 rest of the question, 2 last word, 3 answer, -1 padding"""
    m = torch.full(b["ids"].shape, -1); 
    for r, k in enumerate(b["k"]):
        R = q.R[k]; n0 = len([1 for x in R["br"] if x == 0]); m[r, :n0] = 1; m[r, :R["n"]] = 0; m[r, n0 - 1] = 2; m[r, n0:len(R["t"])] = 3
    return m
# defaults: the mean per kind of word, and overall
S0 = torch.zeros(4, NL, ff); N0 = torch.zeros(4); keep = []; X = C.begin()
def look(b, i, where, v, ctx):
    if where == "neurons":
        m = cls(C, b)
        for k in range(4):
            z = v[m == k].float()
            if len(z): S0[k, i] += z.sum(0)
            if i == 0: N0[k] += len(z)
    return v
C.run(visit=None, hook=look); mu = S0 / N0[:, None, None]; mall = S0.sum(0) / N0.sum(); print("defaults ready", f"{time.time()-t0:.0f}s", N0.tolist(), flush=True)
# how much each neuron matters: draw the next word from the model itself and see how much its chance moves with the neuron (one backward pass)
F2 = torch.zeros(NL, ff); cnt = 0; gen = torch.Generator().manual_seed(1); G = C.G; kvs = []
with torch.no_grad():
    for g in G:
        xp = M.emb[g["pre"]].float(); kv = []
        for i in range(NL): xp, q = M.block(M.W[i], i, xp, [c[:g["P"]] for c in C.cs], kv=True); kv.append(q)
        kvs.append(kv)
for gi, g in enumerate(G):
    for b in g["B"]:
        B, T = b["ids"].shape; x = M.emb[b["ids"]].float(); eps = [torch.zeros(B, T, ff, dtype=BF, requires_grad=True) for _ in range(NL)]
        with torch.enable_grad():
            h = lambda i, where, v, ctx: v + eps[i] if where == "neurons" else v
            for i in range(NL): kv = kvs[gi][i]; x = M.block(M.W[i], i, x, C.rope(b), h, past=(kv[0].expand(B, -1, -1, -1), kv[1].expand(B, -1, -1, -1)), mask=b["m"])
            if not len(b["ar"]): continue
            lg = F.log_softmax(M.logits(x[b["ar"], b["ac"]][None])[0], -1); y = torch.multinomial(lg.detach().exp(), 1, generator=gen)[:, 0]; l = lg[torch.arange(len(y)), y].sum(); l.backward()
        for i in range(NL): F2[i] += eps[i].grad.float().pow(2).sum((0, 1))
        cnt += B; del eps, x, lg, l
se = (F2 / cnt).sqrt(); print("weights ready", f"{time.time()-t0:.0f}s", flush=True); torch.save(dict(mu=mu, mall=mall, se=se, dn=dn), f"{O}bands_{tag}.pt")
# the exam
Q = Quest(M, pop[:ntest], answers=4, most=1500); ref = {}
def dist(X):
    out = {}
    for (_, xs), g in zip(X, Q.G):
        for x, b in zip(xs, g["B"]):
            R = [Q.R[k] for k in b["k"]]; last = torch.tensor([r["ask"][0] for r in R]); lg = F.log_softmax(M.logits(x[torch.arange(len(R)), last].float()[None])[0], -1)
            for r, k in enumerate(b["k"]): out[k] = lg[r]
    return out
X = Q.run(); g0 = Q.grade(X); r0 = g0["right"]; ref = dist(X); print("exact model right", int(r0.sum()), "of", len(r0), f"{time.time()-t0:.0f}s", flush=True); CL = {id(b): cls(Q, b) for g in Q.G for b in g["B"]}
def exam(name, rule, defaults, tau, perlayer=False):
    st = [0, 0]; un = {}; tot = torch.zeros(NL)
    def hook(b, i, where, v, ctx):
        if where != "neurons": return v
        m = CL[id(b)]; c = (mu[:, i][m.clamp_min(0)] if defaults == "kind" else mall[i][None, None]); d = v.float() - c
        a = d.abs() * (se[i] if rule == "matter" else dn[i] if rule == "size" else 1.0); ok = m >= 0
        if perlayer: v0 = a[ok]; k = max(1, int(v0.numel() * tau)); th = v0.flatten().kthvalue(v0.numel() - k + 1).values if v0.numel() < 16e6 else v0.flatten()[torch.randint(0, v0.numel(), (4000000,))].quantile(1 - tau) if False else torch.quantile(v0.flatten()[::max(1, v0.numel() // 4000000)], 1 - tau); on = a > th
        else: on = a > tau
        on &= ok[..., None]; st[0] += on.sum().item(); st[1] += ok.sum().item() * ff; tot[i] += on.sum().item()
        for r, k in enumerate(b["k"]): un.setdefault(k, []).append(on[r].any(0).float().mean().item())
        return torch.where(on, v, c.to(v.dtype).expand_as(v))
    X = Q.run(hook=hook); g = Q.grade(X); d = dist(X); kl = sum((ref[k].exp() * (ref[k] - d[k])).sum().item() for k in d) / len(d); r = g["right"]; u = sum(sum(x) / len(x) for x in un.values()) / len(un)
    print(f"{name:44s} neurons per word {st[0]/st[1]:6.1%}  per question {u:4.0%}  facts kept {r[r0].float().mean():4.0%}  first word {g['first'][r0].float().mean():4.0%}  KL {kl:.3f}  {time.time()-t0:.0f}s", flush=True); return dict(name=name, word=st[0] / st[1], question=u, kept=r[r0].float().mean().item(), kl=kl, layers=(tot / tot.sum()).tolist())
res = []
if __name__ == "__main__" and "noexam" not in sys.argv:
    for sh in (0.03, 0.12): res.append(exam(f"same share per layer, plain, one default", "plain", "one", sh, True)); res.append(exam(f"same share per layer, size, default by kind", "size", "kind", sh, True))
    # one bar for the whole model, on the weighted deviation
    smp = []
    def samp(b, i, where, v, ctx):
        if where == "neurons": m = CL[id(b)]; a = (v.float() - mu[:, i][m.clamp_min(0)]).abs()[m >= 0] * se[i]; smp.append(a.flatten()[torch.randint(0, a.numel(), (40000,))])
        return v
    Q.run(hook=samp); smp = torch.cat(smp)
    for sh in (0.01, 0.03, 0.06, 0.12, 0.25): tau = torch.quantile(smp[torch.randperm(len(smp))[:8000000]], 1 - sh).item(); res.append(exam(f"weighted by what matters, default by kind", "matter", "kind", tau))
    json.dump(res, open(f"/home/claude/recall/bands_{tag}.json", "w"))
