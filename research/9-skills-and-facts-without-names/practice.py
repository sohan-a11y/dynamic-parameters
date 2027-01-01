"""Practice without the giant. The small model has the giant's worked example before its eyes and solves many practice problems, each several times. What most of its own tries agree on is taken as right (nobody looks at the right answers).
usage: practice.py ways evening+evening n seed        tries every worked example on n problems: which one suits the small model best?
       practice.py solve out worked n seed tries      solves n problems per kind with the chosen way and keeps the solutions that agree       practice.py shots worked n                     for comparison: the test problems with the giant's worked examples as text in front of the question (nothing is pressed)"""
from net import *; from kinds import *; from lessons import WEAK; from worked import WAYS, STEPS, CODE, talk_; import collections, re
def norm_(t):
    """the final answer of a solution, in a form that can be compared"""
    z = re.sub(r"[`*$\\]+", "", final(t)).strip().lower()
    if "[" in z and "," in z or "'" in z: return re.sub(r"\s", "", z)
    if re.search(r"[()\[\]{}<>]", z) and not re.search(r"[a-z0-9]", z): return re.sub(r"[^)\]}>]", "", z)
    z = re.sub(r"(?<=\d),(?=\d\d\d)", "", z); m = re.findall(r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?", z)
    if m: return re.sub(r"\s", "", m[-1])
    if re.fullmatch(r"(?:[a-z][\s,\-.]*)+", z) and max(map(len, re.findall(r"[a-z]+", z))) == 1: return re.sub(r"[^a-z]", "", z)
    return re.sub(r"[^a-z ]", "", z.replace(",", " ")).strip() if " " in z.strip() and len(z.split()) > 3 else re.sub(r"[^a-z]", "", z)
def shown(names):
    """the giant's finished worked examples (rule first, then small steps): for each kind a list"""
    o = {}
    for name in names.split("+"):
        for r in json.load(open(f"out/{name}.json")):
            if r["way"] == "c" and r["over"]: o.setdefault(r["kind"], []).append((r["ask"], r["text"]))
    return o
def fewshot(S, ex, ask): h, t = talk_(ex, WAYS["c"], ask); return S.enc(h) + S.enc(t)
def vote(A):
    """share of the most frequent answer, and that answer"""
    c = collections.Counter(x for x in A if x); return (c.most_common(1)[0][1] / len(A), c.most_common(1)[0][0]) if c else (0, None)
if __name__ == "__main__":
    a = sys.argv; S = Small().slim(); t0 = time.time()
    if a[1] == "ways":
        W, n, seed = shown(a[2]), int(a[3]), int(a[4]); J = [(k, e, p) for k in STEPS for e in range(len(W.get(k, []))) for p in problems(k, n, False, seed)]; O = S.gen([fewshot(S, [W[k][e]], p["ask"]) for k, e, p in J], most=230, info=True); X = [dict(kind=k, way=e, ask=p["ask"], text=S.text(o), done=d, ok=bool(right(k, p["a"], S.text(o), p["ask"])), ans=norm_(S.text(o)) if d else "", n=len(o)) for (k, e, p), (o, d) in zip(J, O)]; json.dump(X, open(f"out/ways.json", "w"), ensure_ascii=False, indent=0); best = {}
        for k in STEPS:
            V = {}
            for x in X:
                if x["kind"] == k: V.setdefault(x["ask"], {})[x["way"]] = x
            ws = list(range(len(W.get(k, []))))
            if not ws: print(f"{k:13s} no worked example"); continue
            m = {q: vote([x["ans"] for x in v.values()])[1] for q, v in V.items()}; agree = {w: sum(v[w]["ans"] == m[q] and m[q] is not None for q, v in V.items()) for w in ws}; ok = {w: sum(v[w]["ok"] for v in V.values()) for w in ws}; ln = {w: sum(v[w]["n"] for v in V.values()) / max(1, len(V)) for w in ws}; best[k] = max(ws, key=lambda w: (agree[w], -ln[w])); print(f"{k:13s} right with example {list(ok.values())} | agrees with the others {list(agree.values())} | words {[round(z) for z in ln.values()]} | chosen {best[k]}", flush=True)
        json.dump(best, open(f"out/best.json", "w")); print(f"DONE {time.time()-t0:.0f}s; right with the chosen example {sum(x['ok'] for x in X if best[x['kind']] == x['way'])} of {sum(best[x['kind']] == x['way'] for x in X)}")
    if a[1] == "solve":
        out, name, n, seed, tries = a[2], a[3], int(a[4]), int(a[5]), int(a[6]); W = shown(name); best = json.load(open("out/best.json")); J = [(k, p) for k in STEPS if k in best for p in problems(k, n, False, seed)]; P = [fewshot(S, W[k][:3], p["ask"]) for k, p in J]; A = [S.gen(P, most=230, temp=0.7 if z else 0, seed=z, info=True) for z in range(tries)]; R = []
        for j, (k, p) in enumerate(J):
            T = [(S.text(o[j][0]), o[j][0]) for o in A if o[j][1]]; s, m = vote([norm_(t) for t, _ in T] + [""] * (tries - len(T))); R.append(dict(kind=k, ask=p["ask"], share=s, answer=m, right_answer_found=bool(m) and any(right(k, p["a"], t, p["ask"]) for t, _ in T if norm_(t) == m), good=[w for t, w in T if norm_(t) == m][:3], oks=[bool(right(k, p["a"], t, p["ask"])) for t, _ in T]))
        json.dump(R, open(f"out/{out}.json", "w"), ensure_ascii=False)
        for k in STEPS: r = [x for x in R if x["kind"] == k]; r and print(f"{k:13s} single tries right {sum(sum(x['oks']) for x in r)/(len(r)*tries):.0%}, the most frequent answer right {sum(x['right_answer_found'] for x in r)}/{len(r)}, where at least half of the tries agree {sum(x['right_answer_found'] for x in r if x['share'] >= .5)}/{sum(x['share'] >= .5 for x in r)}", flush=True)
        print(f"DONE {time.time()-t0:.0f}s")
    if a[1] == "shots":
        name, n = a[2], a[3]; lo, hi = map(int, n.split("-")) if "-" in n else (0, int(n)); W = shown(name); hd = {r["kind"]: r["head"] for r in json.load(open("out/w1.json")) if r["way"] == "code"}; J = [(k, p) for k in WEAK for p in problems(k, hi, True)[lo:] if k in hd or k in W]; O = S.gen([S.enc(hd[k]) + S.enc(talk_([], FIRST["code"], p["ask"])[1]) if k in hd else fewshot(S, W[k][:3], p["ask"]) for k, p in J], most=230, info=True, calc=True); R = [dict(kind=k, q=p["q"], ask=p["ask"], text=S.text(o), ok=bool(right(k, p["a"], S.text(o), p["ask"])), done=d, n=len(o)) for (k, p), (o, d) in zip(J, O)]; json.dump(R, open(f"out/e_shots_{n}.json", "w"), ensure_ascii=False, indent=0); print(f"RESULT shots_{n} | " + "  ".join(f"{k} {sum(x['ok'] for x in R if x['kind'] == k)}" for k in WEAK) + f" | ALL {sum(x['ok'] for x in R)} of {len(R)} | {time.time()-t0:.0f}s", flush=True)
