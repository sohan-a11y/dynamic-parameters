"""How strongly should a part act? The same held-out practice tasks as in the gate, with the part at other strengths. usage: strength.py gate part strength[,strength ...]"""
from reword import *; from practise import ask_all
if __name__ == "__main__":
    g, name, F_ = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(",")]; J = json.load(open(f"out/{g}.json")); S = Small(); part, D = getpart(S, name); S.slim(); T = [p for k in J["score"] for p in problems(k, J["n"], False, int(sys.argv[4]) if len(sys.argv) > 4 else 47)]; I, at = list(T), 0; A = J["answers"]; assert [x["ask"] for x in A[:len(T)]] == [p["ask"] for p in T]
    for x in A[len(T):]:                                                       # which task does this everyday wording belong to?
        while not (T[at]["kind"] == x["kind"] and fits(T[at]["ask"], x["ask"], x["kind"])): at += 1
        I.append(dict(T[at], ask=x["ask"], q=T[at]["first"] + x["ask"], old=1)); at += 1
    print(len(T), "tasks,", len(I) - len(T), "in everyday words"); K = [i for i, p in enumerate(I) if p["kind"] in D["kinds"]]; which = [D["kinds"].index(I[i]["kind"]) for i in K]; O = {}; t0 = time.time(); B = {n: v.clone() for n, v in part.p.items()}
    f = lambda ok: (sum(z for i, z in zip(K, ok) if "old" not in I[i]), sum(z for i, z in zip(K, ok) if "old" in I[i])); print("alone", f([A[i]["alone"][1] for i in K]), "of", (sum("old" not in I[i] for i in K), sum("old" in I[i] for i in K)))
    for s in F_:
        part.p = {n: v * (s if n.endswith(".b") else 1) for n, v in B.items()}; ok = [r[2] for r in ask_all(S, [I[i] for i in K], part, which)]; O[s] = ok; print(f"strength {s}: practice form, everyday words {f(ok)}; by kind {({k: f2 for k in D['kinds'] for f2 in [(sum(z for i, z in zip(K, ok) if I[i]['kind'] == k and 'old' not in I[i]), sum(z for i, z in zip(K, ok) if I[i]['kind'] == k and 'old' in I[i]))]})} {time.time()-t0:.0f}s", flush=True); json.dump({str(a): b for a, b in O.items()}, open(f"out/strength_{name}.json", "w"))
    print("DONE")
