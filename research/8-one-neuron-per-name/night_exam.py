"""Does the whole way work for questions that nobody answered for it? Random questions about names that were never used here before. The accepted answers are only opened for marking.
usage: night_exam.py make 100 [seed]      writes questions/new_100.txt (for night.py) and questions/new_100.json (the accepted answers, for marking)
       night_exam.py mark new_100 tag     marks the small model alone, with its new neurons, and the giant's own answers, all by the same rule"""
import json; from small import *; from exam_items import *
a = sys.argv
if a[1] == "make":
    n = int(a[2]); no = set(json.load(open(f"{HERE}/questions/popqa_test_ids.json"))); names = {x["sub"].lower() for x in items(300, 30, 50, 50)}; R = [r for r in popqa() if int(r["id"]) not in no and r["question"].count(r["subj"]) == 1 and "[" not in r["question"]]; random.Random(int(a[3]) if len(a) > 3 else 2027).shuffle(R); C = []
    for r in R:
        if r["subj"].lower() not in names and len(C) < n: names.add(r["subj"].lower()); C.append(r)
    open(f"{HERE}/questions/new_{n}.txt", "w").write("".join(cut(r["question"], r["subj"]).replace("{}", f"[{r['subj']}]") + "\n" for r in C)); json.dump([dict(id=int(r["id"]), prop=r["prop"], ans=json.loads(r["possible_answers"]), pop=int(r["s_pop"])) for r in C], open(f"{HERE}/questions/new_{n}.json", "w"), ensure_ascii=False, indent=0); print(len(C), "questions;", collections.Counter(r["prop"] for r in C))
else:
    K = json.load(open(f"{HERE}/questions/{a[2]}.json")); Z = torch.load(f"out/night_{a[3]}.pt", weights_only=False); I, O = Z["items"], Z["out"]; assert len(K) == len(I); t0 = time.time(); S = Net(); row = {m: r for r, m in enumerate(Z["names"])}
    J = [(k, w, f.replace("{}", x["sub"])) for k, (x, y) in enumerate(zip(I, K)) for w, f in enumerate([x["forms"][0]] + P[y["prop"]][1])]; P_ = [(p, z[0]) for p, z in (places(S, PRE + q + POST, [I[k]["sub"]]) for k, _, q in J)]; A = talk(S, [(p, []) for p, _ in P_]); c = [i for i, (k, _, _) in enumerate(J) if I[k]["sub"] in row]; C = list(A)
    for i, x in zip(c, talk(S, [(P_[i][0], [(P_[i][1], Z["V"][row[I[J[i][0]]["sub"]]])]) for i in c], l=Z["l"])): C[i] = x
    R = [dict(k=k, w=w, q=q, answer=K[k]["ans"][0], alone=x, called=y, giant=O[k]["text"], finished=O[k]["over"], sure=round(O[k]["sure"], 3), readings=O[k]["readings"], ok_alone=hit(x, K[k]["ans"]), ok_called=hit(y, K[k]["ans"]), ok_giant=O[k]["over"] and hit(O[k]["text"], K[k]["ans"])) for (k, w, q), x, y in zip(J, A, C)]; json.dump(R, open(f"out/night_{a[3]}.json", "w"), ensure_ascii=False, indent=0); n = len(I)
    for w, t in enumerate(("the wording that was typed", "new wording 1", "new wording 2")):
        r = [x for x in R if x["w"] == w]; g = [x for x in r if x["ok_giant"]]; print(f"{t:27s} small alone {sum(x['ok_alone'] for x in r)}/{n}, with new neurons {sum(x['ok_called'] for x in r)}/{n}, only neurons of which the giant was at least half sure {sum(x['ok_called'] if x['sure'] >= .5 else x['ok_alone'] for x in r)}/{n}, giant {len(g)}/{n} | of what the giant knew: alone {sum(x['ok_alone'] for x in g)}, called {sum(x['ok_called'] for x in g)}", flush=True)
    print(f"finished {sum(o['over'] for o in O)}/{n}; sure at least half: {sum(o['over'] and o['sure'] >= .5 for o in O)}; {time.time()-t0:.0f}s")
