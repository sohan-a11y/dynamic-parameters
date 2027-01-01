"""The gate to the bank. Held-out practice tasks (never pressed, never an exam task), some in the practice form and some in everyday words: from varied.py (word "varied") or written by the small model itself. A part gets in only if it helps.
usage: gate.py OUT n seed part[,part ...] [kinds] [varied]        each part: the name of a file out/part_NAME.pt. The best one of each kind is chosen; "alone" wins a draw"""
from reword import *; from practise import ask_all
if __name__ == "__main__":
    out, n, seed, names = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","); S = Small(); P = [getpart(S, x) for x in names]; S.slim(); t0 = time.time(); KS = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] else list(dict.fromkeys(k for _, D in P for k in D["kinds"])); T = [p for k in KS for p in problems(k, n, False, seed)]
    W = []
    if "varied" in sys.argv: from varied import varied; W = [dict(p, old=1) for k in KS for p in varied(k, 2 * n, seed)]
    else:
        O = S.gen([S.prompt(ASK_R.format(p["ask"], h)) for p in T for h in HOW], most=170, temp=0.7, seed=11, batch=160, info=True)
        for j, p in enumerate(T):
            g = [t for t in (tidy(S.text(o)) for o, d in O[3 * j:3 * j + 3] if d) if fits(p["ask"], t, p["kind"])]
            if g: W.append(dict(p, ask=g[0], q=p["first"] + g[0], old=p["ask"]))
    print(f"{len(T)} tasks in the practice form, {len(W)} in everyday words, {time.time()-t0:.0f}s", flush=True); I = T + W; R = {"alone": dict(enumerate(ask_all(S, I, None, None)))}; print(f"alone {time.time()-t0:.0f}s", flush=True)
    for x, (part, D) in zip(names, P): J = [i for i, p in enumerate(I) if p["kind"] in D["kinds"]]; R[x] = dict(zip(J, ask_all(S, [I[i] for i in J], part, [D["kinds"].index(I[i]["kind"]) for i in J]))); print(f"{x} {time.time()-t0:.0f}s", flush=True)
    f = lambda v, k, w: sum(r[2] for i, r in v.items() if I[i]["kind"] == k and ("old" in I[i]) == w); has = {k: [x for x in R if x == "alone" or k in P[names.index(x)][1]["kinds"]] for k in KS}; G = {k: {x: [f(R[x], k, False), f(R[x], k, True)] for x in has[k]} for k in KS}; m = {k: [n, sum(p["kind"] == k for p in W)] for k in KS}; best = {k: max(v, key=lambda x: (sum(v[x]), x == "alone")) for k, v in G.items()}
    json.dump(dict(score=G, tasks=m, best=best, n=n, answers=[dict(kind=p["kind"], ask=p["ask"], everyday="old" in p, **{x: [S.text(R[x][i][0]), R[x][i][2]] for x in R if i in R[x]}) for i, p in enumerate(I)]), open(f"out/{out}.json", "w"), ensure_ascii=False, indent=0)
    for k in KS: print(f"{k:13s} practice form, everyday words of {m[k]}: {G[k]} -> {best[k]}")
    for x in R: K = [k for k in KS if x in has[k]]; print(f"ALL {x} ({len(K)} kinds): practice form {sum(G[k][x][0] for k in K)} (alone {sum(G[k]['alone'][0] for k in K)}) of {sum(m[k][0] for k in K)}, everyday words {sum(G[k][x][1] for k in K)} (alone {sum(G[k]['alone'][1] for k in K)}) of {sum(m[k][1] for k in K)}")
    print(f"DONE {time.time()-t0:.0f}s")
