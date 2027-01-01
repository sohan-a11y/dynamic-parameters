"""Practice: the small model solves many practice problems with its part (or in its own way, if that works better); a program checks the answers; what was right is pressed again. Test problems are never used here.
usage: practise.py gate part[,part] n seed out [kinds]           which way is best for each kind, on n practice problems (small model alone or one of the parts)
       practise.py solve part gatefile n seed tries out  tries problems with the better way, keeps right solutions; writes also the part from which the pressing starts"""
from rounds import *; from lessons import WEAK
def ask_all(S, T, part, which, most=200, temp=0, seed=0, calc=True):
    O = S.gen([S.prompt(p["q"]) for p in T], part, which, most=most, temp=temp, seed=seed, batch=128, calc=calc); return [(o, d, bool(right(p["kind"], p["a"], S.text(o), p["q"]))) for p, (o, d) in zip(T, O)]
if __name__ == "__main__":
    a = sys.argv; S = Small(); t0 = time.time()
    if a[1] == "gate":
        names, n, seed, out = a[2].split(","), int(a[3]), int(a[4]), a[5]; WEAK = a[6].split(",") if len(a) > 6 and a[6] else WEAK; P = [getpart(S, x) for x in names]; S.slim(); T = [p for k in WEAK for p in problems(k, n, False, seed)]; R = {"alone": ask_all(S, T, None, None)}
        for x, (part, D) in zip(names, P): R[x] = ask_all(S, T, part, [D["kinds"].index(p["kind"]) if p["kind"] in D["kinds"] else -1 for p in T])
        G = {k: {x: sum(r[2] for p, r in zip(T, v) if p["kind"] == k) for x, v in R.items()} for k in WEAK}; best = {k: max(v, key=lambda x: (v[x], x == "alone")) for k, v in G.items()}; json.dump(dict(score=G, best=best, n=n), open(f"out/{out}.json", "w"), indent=0)
        for k in WEAK: print(f"{k:13s} {G[k]} -> {best[k]}")
        print(f"DONE {time.time()-t0:.0f}s; right with the best way {sum(G[k][best[k]] for k in WEAK)} of {len(T)}, alone {sum(v['alone'] for v in G.values())}")
    if a[1] == "solve":
        name, g, n, seed, tries, out = a[2], json.load(open(f"out/{a[3]}.json")), int(a[4]), int(a[5]), int(a[6]), a[7]; part, D = getpart(S, name); KS = a[8].split(",") if len(a) > 8 and a[8] else [k for k in WEAK if 0 < g["score"][k][g["best"][k]] < .95 * g["n"]]; S.slim(); T = [p for k in KS for p in problems(k, n, False, seed)]; which = [D["kinds"].index(p["kind"]) if g["best"][p["kind"]] != "alone" and p["kind"] in D["kinds"] else -1 for p in T]; R = [dict(kind=p["kind"], ask=p["ask"], share=1, good=[]) for p in T]; c = {k: 0 for k in KS}
        for z in range(tries):
            for r, (o, d, ok) in zip(R, ask_all(S, T, part, which, temp=0.7, seed=100 + z)):
                if ok and d: c[r["kind"]] += 1; o in r["good"] or r["good"].append(o)
            print(f"  try {z+1}: {time.time()-t0:.0f}s", flush=True); json.dump([r for r in R if r["good"]], open(f"out/{out}.json", "w"), ensure_ascii=False)
        for k in KS: print(f"{k:13s} ({g['best'][k]}) right tries {c[k]} of {n*tries}, different right solutions {sum(len(r['good']) for r in R if r['kind'] == k)}")
        KS = list(dict.fromkeys(r["kind"] for r in R if r["good"])); fresh = Part(D["form"], len(KS), type("X", (), dict(d=S.d, W=[{full(m): torch.empty(D["p"][m + ".b"].shape[-1], D["p"][m + ".a"].shape[-1]) for m in ("q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")}], rms=S.rms))(), D["layers"], D["r"], seed=5); p = {m: v.clone() for m, v in fresh.p.items()}
        for j, k in enumerate(KS):
            if g["best"][k] != "alone" and k in D["kinds"]: [p[m].__setitem__(j, D["p"][m][D["kinds"].index(k)].float()) for m in p]
        torch.save(dict(D, p={m: v.half() for m, v in p.items()}, kinds=KS), f"out/part_{out}_start.pt"); print(f"DONE {time.time()-t0:.0f}s")
