"""One corrected model answers: everyday questions of all skills, and general questions that should stay as good as before.
usage: ask_joint.py part(.pt)|alone answer|whole dev|last|general [out name]     whole: the change is written in for good and acts on every word; answer: only while the answer is written"""
from core import *; import free_exam as FE; from mixed import good as mark, D_
import pandas as pd
def one(f): k, p, r = torch.load(f, weights_only=False)[0]; q = Part.__new__(Part); q.form, q.layers, q.r, q.on, q.K, q.at, q.p = "lora", list(range(8, 28)), r, NAMES, 1, None, {n: v.float() for n, v in p.items()}; return q
f, mode, which = sys.argv[1:4]; t0 = time.time(); S = Ray(); S.l0 = 8; P = None if f == "alone" else one(f); S.slim(); S.sh = P.p if P else None; zero = Part.__new__(Part); zero.form, zero.layers, zero.r, zero.on, zero.K, zero.at, zero.p, zero.scale = "vec", [27], 1, (), 1, None, dict(v=torch.zeros(1, 1, S.d)), [1.0]; whole = mode == "whole"; P = zero if P and not whole else None; tag = f"{which}_{mode}_{os.path.basename(f).replace('.pt', '')}"
if which == "general":
    I = [x for x in json.load(open("out/mixed.json")) if x["set"] in ("other quiz questions", "word problems", "other kinds of problems")]; out = [None] * len(I)
    for m in (26, 220):
        J = [i for i, x in enumerate(I) if (26 if x["set"] == "other quiz questions" else 220) == m]
        for i, (o, d) in zip(J, S.gen([S.prompt(I[i]["text"]) for i in J], P, [0] * len(J) if P else None, most=m, batch=64, calc=True, whole=whole)): out[i] = S.text(o)
    R = [dict(kind=x["set"], q=x["q"], answer=o, right=bool(mark(x, o)), before=x["ok_alone"]) for x, o in zip(I, out)]
else:
    I = [i for i in FE.sets(["everyday", "data/free.json", "data/free2.json"] if which == "dev" else ["everyday2"]) if i[1] != "none"]; O = S.gen([S.prompt(FIRST[KINDS[k][1]] + "\n\n" + q) for _, k, q, _ in I], P, [0] * len(I) if P else None, most=220, batch=64, calc=True, whole=whole); R = [dict(kind=k, q=q, answer=S.text(o), right=bool(FE.good(s, S.text(o), q))) for (n, k, q, s), (o, _) in zip(I, O)]
json.dump(R, open(f"{XO}ask_{tag}.json", "w"), ensure_ascii=False, indent=0); KS = list(dict.fromkeys(r["kind"] for r in R)); print(tag, "|", ", ".join(f"{k} {sum(r['right'] for r in R if r['kind'] == k)}/{sum(r['kind'] == k for r in R)}" + (f" (before {sum(r['before'] for r in R if r['kind'] == k)})" if which == "general" else "") for k in KS), "| ALL", sum(r["right"] for r in R), "of", len(R), f"{time.time()-t0:.0f}s")
