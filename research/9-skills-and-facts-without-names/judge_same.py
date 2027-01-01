"""The second look by the small model itself: does the new question ask for exactly the same thing as the question for which the neuron was made? One short reading, no writing."""
from facts2 import *; import numpy as np
ASK_ = "Question 1: {}\nQuestion 2: {}\n\nDo both questions ask for exactly the same thing, so that they must have the same answer? Reply yes or no."
def same(S, pairs, batch=64):
    """chance of yes for each pair (stored question, new question)"""
    Y = [S.enc(w)[0] for w in ("Yes", "yes", " yes", "YES")]; N = [S.enc(w)[0] for w in ("No", "no", " no", "NO")]; P = [S.prompt(ASK_.format(a, b)) for a, b in pairs]; out = [None] * len(P); O = sorted(range(len(P)), key=lambda k: len(P[k])); CS = S.cs(1024)
    for a in range(0, len(O), batch):
        K = O[a:a + batch]; T = max(len(P[k]) for k in K); x = S.emb[torch.tensor([P[k] + [0] * (T - len(P[k])) for k in K])].float(); mk = torch.ones(T, T, dtype=torch.bool).tril()[None, None]; ro = [c[:T] for c in CS]
        for i in range(S.nl): x = S.layer(i, x, ro, mk)
        l = F.log_softmax(S.logits(torch.stack([x[r, len(P[k]) - 1] for r, k in enumerate(K)])[None])[0], -1); y, n = l[:, Y].logsumexp(1), l[:, N].logsumexp(1)
        for r, k in enumerate(K): out[k] = float(torch.sigmoid(y[r] - n[r]))
    return out
if __name__ == "__main__":
    import keytest as kt
    S = Small().slim(); M = load("trivia"); W = ways("trivia"); have = {x["q"] for x in M}; more = [x["q"] for x in trivia(5000) + sciq(600) if x["q"] not in have]; n = len(M); K = kt.K; B = kt.bank
    def cand(q): s, r = (q @ K.T).max(1); return s.tolist(), [B[int(j)] for j in r]
    s1, r1 = cand(kt.key(kt.X)); new = [W[k][w] for k, i, w in kt.P]; J1 = same(S, [(M[a]["q"], q) for a, q in zip(r1, new)]); s2, r2 = cand(kt.key(kt.A[kt.new])); nq = [more[i - n] for i in kt.new]; J2 = same(S, [(M[a]["q"], q) for a, q in zip(r2, nq)]); torch.save(dict(s1=s1, r1=r1, j1=J1, s2=s2, r2=r2, j2=J2), "out/judge_same.pt")
    for th in (.3, .35):
        for y in (0, .05, .1, .2, .3, .5, .7): print(f"likeness from {th}, yes from {y}: called right {sum(a == k and s >= th and j >= y for (k, _, _), a, s, j in zip(kt.P, r1, s1, J1))/len(r1):.1%}, wrong {sum(a != k and s >= th and j >= y for (k, _, _), a, s, j in zip(kt.P, r1, s1, J1))/len(r1):.1%} | other questions that call something {sum(s >= th and j >= y for s, j in zip(s2, J2))/len(s2):.1%} of {len(s2)}")
    for i in sorted(range(len(s2)), key=lambda i: -J2[i] * (s2[i] >= .3))[:10]: print(f"  yes {J2[i]:.2f} | {nq[i][:85]} | {M[r2[i]]['q'][:85]}")
    print("DONE")
