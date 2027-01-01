"""The seen questions in everyday words (everyday.py, free.json, free2.json) with the right part given: for building only. usage: devtest.py part [kinds]"""
import free_exam as FE
from rounds import *
if __name__ == "__main__":
    name = sys.argv[1]; S = Small(); part, D = getpart(S, name); S.slim(); KS = sys.argv[2].split(",") if len(sys.argv) > 2 else D["kinds"]; I = [i for i in FE.sets(["everyday", "data/free.json", "data/free2.json"]) if i[1] in KS]; t0 = time.time(); O = S.gen([S.prompt(FIRST[KINDS[k][1]] + "\n\n" + q) for _, k, q, _ in I], part, [D["kinds"].index(k) for _, k, _, _ in I], most=220, batch=96, calc=True); R = [dict(set=n, kind=k, q=q, answer=S.text(o), right=bool(FE.good(s, S.text(o), q))) for (n, k, q, s), (o, _) in zip(I, O)]; json.dump(R, open(f"out/dev_{name}.json", "w"), ensure_ascii=False, indent=0); B = json.load(open("out/free_exam_round1.json"))
    for k in KS: n = sum(r["kind"] == k for r in R); print(f"{k:13s} {name} {sum(r['right'] for r in R if r['kind'] == k)} | bank1 {sum(r['right'] for r in B['bank'] if r['kind'] == k)} | alone {sum(r['right'] for r in B['alone'] if r['kind'] == k)} of {n}")
    print(f"ALL {name} {sum(r['right'] for r in R)} | bank1 {sum(r['right'] for r in B['bank'] if r['kind'] in KS)} | alone {sum(r['right'] for r in B['alone'] if r['kind'] in KS)} of {len(R)}; DONE {time.time()-t0:.0f}s")
