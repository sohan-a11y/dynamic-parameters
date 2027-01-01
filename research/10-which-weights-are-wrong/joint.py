"""One corrected model: lessons of all skills vote together, and one change of the model's own weights is calculated from all votes. Nothing has to be called later.
usage: joint.py out lessons_per_skill passes rows_per_pass [skills]"""
from work import *; import work
out, N, PASS, r = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); KS = sys.argv[5].split(",") if len(sys.argv) > 5 else ["remainder", "worktogether", "series", "clockangle", "sql", "regex", "cron", "strftime", "expression", "pandas", "lastletters", "countletter", "swaps", "roman", "shift"]
t0 = time.time(); clock = lambda: f"{time.time()-t0:.0f}s"; S = Ray(); S.l0 = L0; K_ = json.load(open(XO + "keep.json")); E, sets = pool(S, KS, N, 3, more=[("keep" if j % 3 else "keep_held", S.prompt(x["q"]), x["words"]) for j, x in enumerate(K_[::3])]); L = Talks(S, E, L0)
for i in range(L0): S.W[i] = None
S.packed = S.phead = None                                              # only the plain weights stay: slower, but 4 GB less memory
kh = sets["keep_held"][0]; tr = [e for k in KS for e in sets[k][0]]; he = [e for k in KS for e in sets[k][1]]; kind = {e: k for k in KS for s_ in sets[k] for e in s_}; keep0 = L.mean(kh); v = L.mean(he); care = Care(L, sets["keep"][0], 1.0); P, r_, res = None, 0, []; print(f"{len(tr)} lessons of {len(KS)} skills calculate, {len(he)} check; left to learn {v:.3f}, general talk {keep0:.3f}, {clock()} {memory():.1f} GB", flush=True)
def votes(G, name):
    """for the map: what every skill says about a fixed sample of the weights, from two halves of its lessons"""
    who = G.who; V_, W_ = {}, {}
    for i in LAY:
        V = G.layer(i)
        for n in NAMES:
            o = sample(V[n].shape[1])
            for k in KS:
                for h in (0, 1): j = torch.isin(who, torch.tensor(sets[k][0][h::2])); m = V[n][j][:, o].T @ V[ROLE[n]][j]; W_[k, h, i, n] = float(m.pow(2).mean().sqrt()); V_[k, h, i, n] = (m / max(W_[k, h, i, n], 1e-20)).half()
    torch.save(dict(vote=V_, size=W_, skills=KS), f"{XO}votes_{name}.pt")
old = Talks.pulls
def tapped(s, K, **a):
    s.heard = []; G = old(s, K, **a)
    if a.get("name", "k") == "k" and not os.path.exists(f"{XO}votes_{out}.pt"): print(f"  {len(G.who)} words kept, they carry {sum(s.heard)/len(s.heard)*100:.0f}% of the pull"); votes(G, out); print(f"  votes of every skill kept {clock()}", flush=True)
    return G
Talks.pulls = tapped
import ctypes, gc
for p in range(PASS):
    gc.collect(); ctypes.CDLL('libc.so.6').malloc_trim(0)
    t1 = time.time(); Q, g = calc(L, tr, care, r, shell(S, P, r_) if P else None, strong=.33); (v2, e), o = tune(L, he, v, Q, g, r, P, r_, Z=(1, 2, 3, 4.5, 7) if p == 0 else (.1, .2, .4, .7, 1.1, 1.8))
    if not e or v2 > .97 * v: print(f"  reading {p+1}: nothing more to gain {o}", flush=True); break
    Q = scaled(Q, e); P = Q if P is None else {n: torch.cat([P[n], Q[n]], 2) for n in Q}; r_ += r; kp = L.mean(kh, shell(S, P, r_), {q: 0 for q in kh}); by = {}
    for k in KS: by[k] = round(L.mean(sets[k][1], shell(S, P, r_), {q: 0 for q in sets[k][1]}), 3)
    res.append(dict(step=p + 1, before=v, left=v2, keep=kp, tried=o, by=by, seconds=time.time() - t1)); print(f"  reading {p+1}: {v:.3f} -> {v2:.3f} | general talk {keep0:.3f} -> {kp:.3f} | {o} | {by} {time.time()-t1:.0f}s {memory():.1f} GB", flush=True); v = v2; torch.save([(k, {n: x.half() for n, x in P.items()}, r_) for k in KS[:1]], f"{XO}part_{out}.pt"); json.dump(res, open(f"{XO}joint_{out}.json", "w"), indent=0)
print("DONE", clock())
