"""The mixed exam: names, facts without a name, problems of many kinds, and questions for which nothing is in the bank, all shuffled together. The system must find out by itself what to call.
usage: mixed.py part-for-skills part-for-facts [least likeness for a skill] [for a fact] [least yes of the second look]"""
from keys import *; from judge2 import yes as second; from rounds import getpart
import kinds as KN
def exam():
    """(set, question, whole text of the user, how to mark)"""
    from exam_items import popqa
    R8 = ONE + "/"; Z = torch.load(R8 + "out/night_n100.pt", weights_only=False); ans = json.load(open(R8 + "questions/new_100.json")); from exam_items import P as FORMS; I = []
    for x, y in zip(Z["items"], ans): q = FORMS[y["prop"]][1][0].replace("{}", x["sub"]); I.append(dict(set="names", q=q, text=q + " " + SHORT.strip(), name=x["sub"], ans=y["ans"]))
    M, W, C = load("trivia"), ways("trivia"), {int(k): v for k, v in json.load(open("data/trivia_checked.json")).items()}; bank = torch.load("out/part_f2.pt", weights_only=False)["kinds"]
    for k in bank: w = [W[k][j] for i, j in ((0, 0), (1, 2)) if k in C and C[k][i]] or [W[k][1]]; I.append(dict(set="facts without a name", q=w[0], text=SHORT + w[0], k=k, ans=M[k]["ans"]))
    have = {x["q"] for x in M}; I += [dict(set="other quiz questions", q=x["q"], text=SHORT + x["q"], ans=x["ans"]) for x in [x for x in trivia(5000) if x["q"] not in have][-150:]]
    I += [dict(set="skills", q=p["ask"], text=p["q"], kind=k, a=p["a"]) for k in WEAK for p in problems(k, 40, True)[30:40]]; I += [dict(set="other kinds of problems", q=p["ask"], text=p["q"], kind=k, a=p["a"]) for k in KINDS if k not in WEAK for p in problems(k, 5, True)]
    g = pd.read_parquet(D_ + "gsm_test.parquet"); I += [dict(set="word problems", q=q.strip(), text=FIRST["steps"] + "\n\n" + q.strip(), ans=a.split("####")[1].strip().replace(",", "")) for q, a in zip(g.question[200:260], g.answer[200:260])]; return I, Z
def good(x, t):
    if "kind" in x: return bool(KN.right(x["kind"], x["a"], t, x["q"]))
    if x["set"] == "word problems": n = KN.numbers(KN.final(t)); return bool(n) and abs(n[-1] - float(x["ans"])) < 1e-6
    return hit(t, x["ans"])
if __name__ == "__main__":
    a = sys.argv + [""] * 5; ps, pf = a[1], a[2]; ls, lf, ly = float(a[3] or .3), float(a[4] or .35), float(a[5] or .54); t0 = time.time(); S = Small(); part, PD = getpart(S, ps) if ps != "-" else (None, None); FD = torch.load(f"out/part_{pf}.pt", weights_only=False); fv = S.rms(FD["layers"][0]) * FD["p"]["v"][:, 0].float(); S.slim(); I, Z = exam(); random.Random(7).shuffle(I); K = Key(); X = K(raw(S, [x["q"] for x in I])); M = load("trivia"); B = FD["kinds"]; W = ways("trivia")
    SK = torch.load("out/skillrows.pt"); s, r = (X @ SK["R"].T + SK["b"]).max(1); KF = F.normalize(K(raw(S, [M[k]["q"] for k in B])) + K(raw(S, [W[k][1] for k in B])), dim=-1); u, v = (X @ KF.T).max(1); near = [i for i in range(len(I)) if u[i] >= lf]; yes = dict(zip(near, second(S, [(M[B[int(v[i])]]["q"], I[i]["q"]) for i in near], "shots"))); NM = {m: j for j, m in enumerate(Z["names"])}; P, adds, which = [], [], []
    for i, x in enumerate(I):
        p = S.prompt(x["text"]); A = []; w = -1; x["calls"] = []
        m = [n for n in NM if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", x["q"])]
        if m: n = max(m, key=len); j = x["text"].rfind(n); l = x["text"][:j]; sp = l.endswith(" "); b = S.enc(PRE + l.rstrip(" ")) + S.enc((" " if sp else "") + n); p = b + S.enc(x["text"][j + len(n):] + POST); A.append((Z["l"] - 1, len(b) - 1, Z["V"][NM[n]].float())); x["calls"].append(("name", n))
        elif i in yes and yes[i] >= ly and s[i] < .6: A.append((FD["layers"][0], len(p) - 1, fv[int(v[i])])); x["calls"].append(("fact", B[int(v[i])]))
        elif s[i] >= ls and PD and SK["kinds"][int(r[i])] in PD["kinds"]: w = PD["kinds"].index(SK["kinds"][int(r[i])]); x["calls"].append(("skill", SK["kinds"][int(r[i])]))
        P.append(p); adds.append(A); which.append(w)
    print(f"keys and calls {time.time()-t0:.0f}s", flush=True); f = "out/mixed_alone.json"; most = [26 if x["set"] in ("names", "facts without a name", "other quiz questions") else 220 for x in I]
    def run(pt, wh, ad):
        out = [None] * len(I)
        for m in sorted(set(most)):
            J = [i for i in range(len(I)) if most[i] == m]
            for i, (o, d) in zip(J, S.gen([P[i] for i in J], pt, [wh[i] for i in J] if pt else None, most=m, adds=[ad[i] for i in J] if ad else None, batch=128, calc=True)): out[i] = S.text(o)
        return out
    if os.path.exists(f): A0 = json.load(open(f))
    else: A0 = run(None, None, None); json.dump(A0, open(f, "w"), ensure_ascii=False)
    old = {(x["q"], str(x["calls"])): x["called"] for x in json.load(open("out/mixed.json")) if x.get("bank") == ps or not any(c[0] == "skill" for c in x["calls"])} if os.path.exists("out/mixed.json") else {}; A1 = [old.get((x["q"], str([list(c) for c in x["calls"]]))) for x in I]; new = [i for i, z in enumerate(A1) if z is None]; print(f"{len(new)} questions call something else than before", flush=True)      # answers with the same calls are the same
    if new: keep = (I, P, which, adds, most); I, P, which, adds, most = [[z[i] for i in new] for z in keep]; B1 = run(part, which, adds); I, P, which, adds, most = keep; [A1.__setitem__(i, z) for i, z in zip(new, B1)]
    for x, p, q in zip(I, A0, A1): x.update(bank=ps, alone=p, called=q, ok_alone=good(x, p), ok_called=good(x, q)); x["right_call"] = {"names": ("name", x.get("name")), "facts without a name": ("fact", x.get("k")), "skills": ("skill", x.get("kind"))}.get(x["set"]) in x["calls"] if x["set"] in ("names", "facts without a name", "skills") else not x["calls"]
    json.dump(I, open("out/mixed.json", "w"), ensure_ascii=False, indent=0, default=str)
    for k in dict.fromkeys(x["set"] for x in sorted(I, key=lambda x: x["set"])): r = [x for x in I if x["set"] == k]; print(f"RESULT {k:26s} {len(r):3d} questions | called the right thing {sum(x['right_call'] for x in r)} | right: small model alone {sum(x['ok_alone'] for x in r)}, with its bank {sum(x['ok_called'] for x in r)} | right answers lost {sum(x['ok_alone'] and not x['ok_called'] for x in r)}", flush=True)
    print(f"DONE all {len(I)}: alone {sum(x['ok_alone'] for x in I)}, with the bank {sum(x['ok_called'] for x in I)}; {time.time()-t0:.0f}s")
