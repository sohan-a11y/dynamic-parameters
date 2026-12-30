"""Step 3. The exam in wordings that were never used for pressing: the small model alone, and with the one neuron that the name calls.
usage: examine.py tag neurons n,many,land,code [first k questions only]"""
import json; from small import *; from exam_items import items, PRE, POST
a = sys.argv; tag, nn = a[1], a[2]; I = items(*[int(z) for z in a[3].split(",")]); I = I[:int(a[4]) if len(a) > 4 else len(I)]; t0 = time.time(); S = Net(); B = torch.load(f"out/neurons_{nn}.pt"); said = load_said(tag, S); row = {m: r for r, m in enumerate(B["names"])}
J = [(k, w, q.replace("{}", x["sub"])) for k, x in enumerate(I) for w, q in enumerate(x["forms"])]; P_ = [(p, z[0]) for p, z in (places(S, PRE + q + POST, [I[k]["sub"]]) for k, _, q in J)]; A = talk(S, [(p, []) for p, _ in P_]); print("alone done", f"{time.time()-t0:.0f}s", flush=True); C = talk(S, [(p, [(z, B["V"][row[I[k]["sub"]]])]) for (p, z), (k, _, _) in zip(P_, J)], l=B["l"])
R = [dict(k=k, w=w, set=I[k]["set"], q=q, answer=I[k]["obj"], alone=x, called=c, ok_alone=hit(x, I[k]["ans"]), ok_called=hit(c, I[k]["ans"]), big=bool(said[k]["right"]), big_sure=round(said[k]["sure"], 3)) for (k, w, q), x, c in zip(J, A, C)]; json.dump(R, open(f"out/exam_{nn}.json", "w"), ensure_ascii=False, indent=0)
for st in dict.fromkeys(x["set"] for x in I):
    for w, t in ((0, "wording the big model saw"), (1, "new wording 1"), (2, "new wording 2")):
        r = [x for x in R if x["set"] == st and x["w"] == w]; m = len(r); g = [x for x in r if x["big"]]; print(f"{st:6s} {t:26s} small alone {sum(x['ok_alone'] for x in r)}/{m}  with called neuron {sum(x['ok_called'] for x in r)}/{m}  big model {len(g)}/{m} | of what the big one knew: alone {sum(x['ok_alone'] for x in g)}, called {sum(x['ok_called'] for x in g)}", flush=True)
print(f"{time.time()-t0:.0f}s")
