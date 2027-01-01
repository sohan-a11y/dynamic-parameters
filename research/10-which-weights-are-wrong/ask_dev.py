"""Do the calculated parts give right answers? Everyday questions that were seen before (for building only), with the right part given.
usage: ask_dev.py parts(.pt) [set: dev|last] [out]"""
from core import *; import free_exam as FE
def joined(S, f):
    """all parts in one table, filled up to the same number of rows"""
    T = [x for x in torch.load(f, weights_only=False) if x[1]]; r = max(x[2] for x in T); q = Part.__new__(Part); q.form, q.layers, q.r, q.on, q.K, q.at = "lora", list(range(8, 28)), r, NAMES, len(T), None; q.p = {n: torch.cat([F.pad(x[1][n].float(), (0, 0, 0, r - x[2])) for x in T]) for n in T[0][1]}; return q, [x[0] for x in T]
if __name__ == "__main__":
    f = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else "dev"; S = Ray(); S.l0 = 8; P, KS = joined(S, f); S.slim(); I = [i for i in FE.sets(["everyday", "data/free.json", "data/free2.json"] if which == "dev" else ["everyday2"]) if i[1] in KS]; O = S.gen([S.prompt(FIRST[KINDS[k][1]] + "\n\n" + q) for _, k, q, _ in I], P, [KS.index(k) for _, k, _, _ in I], most=220, batch=int(os.environ.get("ROWS", 16)), calc=True); R = [dict(set=n, kind=k, q=q, answer=S.text(o), right=bool(FE.good(s, S.text(o), q))) for (n, k, q, s), (o, _) in zip(I, O)]; json.dump(R, open(XO + f"ask_{which}_{os.path.basename(f)[:-3]}.json", "w"), ensure_ascii=False, indent=0)
    for k in KS: print(f"{k:13s} {sum(r['right'] for r in R if r['kind'] == k)} of {sum(r['kind'] == k for r in R)}")
    print("ALL", sum(r["right"] for r in R), "of", len(R))
