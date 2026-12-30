"""Can a neuron be made so that the small model's other facts about the same name stay intact? A second kind of lesson is added: other questions about the name, with the small model's own answers as the goal (no big model needed).
Tested on names of which the small model alone knows another fact. The tested fact is never among the lessons. usage: keep_test.py [steps]"""
import json; from small import *; from exam_items import *; import press as PR
GROUP = [["director", "producer", "screenwriter", "composer", "genre"], ["author", "genre"], ["father", "mother", "occupation", "place of birth", "religion", "sport"], ["country", "capital", "capital of"]]
def own_words(S, its, most=10, top=48):
    """what the small model itself says to each question, in the form in which the big model's words are kept"""
    T = talk(S, [(S.enc(x["pre"] + x["q"] + x["post"]), []) for x in its], most=most); C = [S.enc(t)[:most] or S.enc("I") for t in T]; d = Desk(S, [dict(x, cand=[c]) for x, c in zip(its, C)], 8); out = [None] * len(its)
    for gi, bi in d.J:
        b = d.Q.G[gi]["B"][bi]; x = d.fwd(gi, bi, d.own[b["i"]]); tv, ti = F.log_softmax(S.logits(x[b["ar"], b["ac"]][None])[0], -1).topk(top, -1); a = 0
        for k in b["k"]: m = len(C[k]); out[k] = dict(words=C[k], right=True, top=(ti[a:a + m].int(), tv[a:a + m])); a += m
    return out
if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 12; t0 = time.time(); S = Net(); by = table(); F_ = {}; S_ = collections.defaultdict(list); [(F_.setdefault((x["subj"], p), s), S_[s].append(x)) for (s, p), x in by.items()]; I, said, tests, keep = [], [], [], []
    for tag, w in (("L70", (300,)), ("U253", (200, 30, 50, 50))):
        J, O = items(*w), load_said(tag, S); bad = json.load(open(f"out/more_{tag}.json"))["OTHER facts about the same names (not taught)"]["rows"]; know = {r[0].split("<|end_header_id|>\n\n")[1].split(" Reply with")[0] for r in bad if r[3]}; cnt = collections.Counter(x["sub"] for x in J)
        for x, y in zip(J, O):
            if cnt[x["sub"]] > 1 or x["sub"] in {z["sub"] for z in I}: continue
            o = [z for z in S_.get(F_.get((x["sub"], x["prop"])), []) if z["question"] in know and z["prop"] != x["prop"]]
            if o: I.append(x); said.append(y); tests.append(o[0]); g = next((g for g in GROUP if x["prop"] in g and o[0]["prop"] in g), GROUP[0]); keep.append([P[p][0][0].replace("{}", x["sub"]) for p in g if p not in (x["prop"], o[0]["prop"])][:2] + [f"What is {x['sub']}?"])
    print("names", len(I), flush=True); K = [dict(x, q=q, a=q.rfind(x["sub"])) for x, k in zip(I, keep) for q in (k * 3)[:3]]; OW = own_words(S, K); print("own words ready", f"{time.time()-t0:.0f}s", K[0]["q"], "|", S.tok.decode(OW[0]["words"]), flush=True)
    V0, NM = PR.press(S, I, said, steps=steps); plain_ways = PR.ways; extra = {(x["sub"]): [(K[3 * n + w]["q"], OW[3 * n + w]) for w in range(3)] for n, x in enumerate(I)}; V1, _ = PR.press(S, I, said, steps=steps, own=extra)
    ask = lambda text, m: (lambda p, z: (p, z[0]))(*places(S, PRE + text + POST, [m]))
    for name, V in (("without the second lesson", V0), ("with the second lesson", V1)):
        row = {m: V[r] for r, m in enumerate(NM)}
        for t, qs, an in (("the pressed fact, new wording", [x["forms"][1].replace("{}", x["sub"]) for x in I], [x["ans"] for x in I]), ("the other fact, never taught", [z["question"] for z in tests], [z["ans"] for z in tests])):
            A = talk(S, [(p, [(z, row[x["sub"]])]) for (p, z), x in ((ask(q, x["sub"]), x) for q, x in zip(qs, I))]); ok = [hit(a, n) for a, n in zip(A, an)]; g = [k for k in range(len(I)) if said[k]["right"]] if "pressed" in t else range(len(I)); print(f"{name}: {t}: right {sum(ok[k] for k in g)} of {len(g)}  {time.time()-t0:.0f}s", flush=True)
