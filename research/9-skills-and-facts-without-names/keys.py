"""One key for every question: the small model's own state while it reads the question (three places, all directions made equally loud). The same kind of key calls facts and skills. Nothing that is called can change a key, because nothing is called before the question has been read.
usage: keys.py make            measures the loudness on general questions, makes the keys of all skills
       keys.py test n          does a new problem call its own skill, and do other questions call nothing?"""
from facts2 import *; from kinds import *; from lessons import WEAK
L_ = [8, 18, 20]; D_ = f"{HERE}/data/"
def raw(S, Q): X = states(S, Q, L_); return torch.stack([X[:, 0, 0], X[:, 1, 0], X[:, 2, 1]], 1)            # mean of the question after layers 8 and 18, its last word after layer 20
class Key:
    def __init__(s, X=None, lam=0.1, keep=512, f="out/white.pt"):
        if X is not None:
            s.mu, s.M = X.mean(0), []
            for j in range(3): _, v, V = torch.linalg.svd(X[:, j] - s.mu[j], full_matrices=False); q = v ** 2 / len(X); s.M.append(V[:keep].T * (1 / (q + lam * q.mean()).sqrt())[:keep])
            torch.save(dict(mu=s.mu.half(), M=torch.stack(s.M).half()), f)
        else: D = torch.load(f); s.mu, s.M = D["mu"].float(), list(D["M"].float())
    def __call__(s, X): return torch.cat([F.normalize((X[:, j] - s.mu[j]) @ s.M[j], dim=-1) for j in range(3)], 1) / 3 ** .5
def general():
    """questions of all sorts that are in no bank"""
    have = {x["q"] for x in load("trivia")} | {x["q"] for x in load("science")}; o = [x["q"] for x in trivia(5000) + sciq(900) if x["q"] not in have]; return o[::2], o[1::2]
if __name__ == "__main__":
    a = sys.argv; S = Small().slim(); t0 = time.time(); gsm = lambda f, n: [q.strip() for q in pd.read_parquet(D_ + f).question[:n]]; sys.path.insert(0, f"{HERE}/one")
    from exam_items import items
    nm = [x["forms"][0].replace("{}", x["sub"]) for x in items(300)]
    if a[1] == "make":
        G = general()[0] + gsm("gsm_train.parquet", 150) + nm[:100]; X = raw(S, G); pr = [p["ask"] for k in WEAK for p in problems(k, 12, False, 2)]; Y = raw(S, pr); K = Key(torch.cat([X, Y[::3]])); C = F.normalize(K(Y).view(len(WEAK), 12, -1).mean(1), dim=-1); torch.save(dict(kinds=WEAK, C=C), "out/skillkeys.pt"); print(f"DONE {len(G)} general questions, {len(pr)} practice problems, {time.time()-t0:.0f}s")
    if a[1] == "test":
        n = int(a[2]); K = Key(); Z = torch.load("out/skillkeys.pt"); C = Z["C"]; T = [p for k in WEAK for p in problems(k, n, True)]; s, r = (K(raw(S, [p["ask"] for p in T])) @ C.T).max(1); ok = torch.tensor([WEAK[int(j)] == p["kind"] for j, p in zip(r, T)]); O = {"other kinds of problems": [p["ask"] for k in KINDS if k not in WEAK for p in problems(k, 15, True)], "quiz and science": general()[1][:400], "word problems": gsm("gsm_test.parquet", 150), "names": nm[150:]}; V = {k: (K(raw(S, q)) @ C.T).max(1) for k, q in O.items()}
        print(f"right skill most alike: {ok.float().mean():.1%} of {len(T)} new problems; mix-ups {collections.Counter((p['kind'], WEAK[int(j)]) for j, p in zip(r, T) if WEAK[int(j)] != p['kind']).most_common(8)}")
        for th in (.3, .35, .4, .45, .5, .55, .6, .65): print(f"from {th}: own skill called {((s >= th) & ok).float().mean():.1%}, wrong skill {((s >= th) & ~ok).float().mean():.1%} | calls something: " + ", ".join(f"{k} {(v[0] >= th).float().mean():.1%}" for k, v in V.items()))
        print("other kinds call:", collections.Counter((KINDS_, WEAK[int(j)]) for KINDS_, j, v in zip([k for k in KINDS if k not in WEAK for _ in range(15)], V["other kinds of problems"][1], V["other kinds of problems"][0]) if v >= .5).most_common(12)); print("DONE")
