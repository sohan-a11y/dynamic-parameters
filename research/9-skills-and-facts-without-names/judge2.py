"""A sharper second look. Several ways to ask the small model whether two questions ask for the same thing; chosen on one half of the questions, checked on the other half."""
from facts2 import *
EX = [("What is a group of lions called?", "What is a group of crows called?", "no"), ("What is the young of a goat called?", "Tell me the word for a baby goat.", "yes"), ("Which metal is liquid at room temperature?", "What is the only metal that does not melt because it is already liquid in a warm room?", "yes"), ("What is hydrophobia a fear of?", "What is arachnophobia a fear of?", "no"), ("In which sport is a shuttlecock used?", "In which sport is a puck used?", "no"), ("What do you call a person who makes barrels?", "Somebody builds barrels for a living. What is the name of this trade?", "yes")]
WAYS2 = dict(plain=(lambda a, b: f"Question 1: {a}\nQuestion 2: {b}\n\nDo both questions ask for exactly the same thing, so that they must have the same answer? Reply yes or no.", False),
             shots=(lambda a, b: f"Question 1: {a}\nQuestion 2: {b}\n\nDo both questions ask for exactly the same thing, so that they must have the same answer? Reply yes or no.", True),
             swap=(lambda a, b: f"Question 1: {a}\nQuestion 2: {b}\n\nSomebody knows the answer to question 1. Is it, without any change, also the right answer to question 2? Reply yes or no.", True))
def yes(S, pairs, way, batch=64):
    f, shots = WAYS2[way]; head = PRE + "".join(f(a, b) + POST + w + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" for a, b, w in EX) if shots else PRE; h = S.enc(head); Y = [S.enc(w)[0] for w in ("Yes", "yes", " yes")]; N = [S.enc(w)[0] for w in ("No", "no", " no")]; P = [S.enc(f(a, b) + POST) for a, b in pairs]; out = [None] * len(P); O = sorted(range(len(P)), key=lambda k: len(P[k])); CS = S.cs(4096); n = len(h); x = S.emb[torch.tensor([h])].float(); KV = []
    for i in range(S.nl): g = []; x = S.layer(i, x, [c[:n][None, None] for c in CS], torch.ones(n, n, dtype=torch.bool).tril()[None, None], give=g); KV.append(g[0])      # the examples are read once
    for a in range(0, len(O), batch):
        K = O[a:a + batch]; T = max(len(P[k]) for k in K); x = S.emb[torch.tensor([P[k] + [0] * (T - len(P[k])) for k in K])].float(); m = torch.cat([torch.ones(T, n, dtype=torch.bool), torch.ones(T, T, dtype=torch.bool).tril()], 1)[None, None]; ro = [c[n:n + T][None, None] for c in CS]
        for i in range(S.nl): x = S.layer(i, x, ro, m, past=tuple(z.expand(len(K), -1, -1, -1) for z in KV[i]))
        l = F.log_softmax(S.logits(torch.stack([x[r, len(P[k]) - 1] for r, k in enumerate(K)])[None])[0], -1); y, q = l[:, Y].logsumexp(1), l[:, N].logsumexp(1)
        for r, k in enumerate(K): out[k] = float(torch.sigmoid(y[r] - q[r]))
    return out
if __name__ == "__main__":
    import keytest as kt
    S = Small().slim(); M = load("trivia"); W = ways("trivia"); have = {x["q"] for x in M}; more = [x["q"] for x in trivia(5000) + sciq(600) if x["q"] not in have]; n = len(M); B = kt.bank; K2 = F.normalize(kt.K + kt.key(kt.B[1][B]), dim=-1); near = lambda X: (kt.key(X) @ K2.T).max(1)
    off = [k for k in range(n) if k not in B]                                  # questions of the set without a neuron: for these the pairs (question, its own new wording) are right, neighbours are wrong
    KA = F.normalize(kt.key(kt.A[off]) + kt.key(kt.B[1][off]), dim=-1); pos0 = [(k, j) for k in off for j in (0, 2)]; s, r = (kt.key(torch.stack([kt.B[j][k] for k, j in pos0])) @ KA.T).max(1); A0 = [(M[off[int(b)]]["q"], W[k][j], off[int(b)] == k, float(a)) for (k, j), a, b in zip(pos0, s, r)]
    s, r = (kt.key(kt.A[kt.gen]) @ KA.T).max(1); N0 = [(M[off[int(b)]]["q"], more[i - n], False, float(a)) for i, a, b in zip(kt.gen, s, r) if a >= .3]
    s, r = near(kt.X); A1 = [(M[B[int(b)]]["q"], W[k][w], B[int(b)] == k, float(a)) for (k, i, w), a, b in zip(kt.P, s, r)]; s, r = near(kt.A[kt.new]); N1 = [(M[B[int(b)]]["q"], more[i - n], False, float(a)) for i, a, b in zip(kt.new, s, r) if a >= .3]; res = {}
    for way in WAYS2: res[way] = [yes(S, [(a, b) for a, b, _, _ in X], way) for X in (A0, N0, A1, N1)]
    torch.save(dict(res=res, sets=(A0, N0, A1, N1)), "out/judge2.pt")
    for way, (a0, n0, a1, n1) in res.items():
        for ls in (.3, .35, .4):
            best = None
            for y in [z / 100 for z in range(2, 99, 2)]:
                f0 = sum(x[3] >= ls and p >= y for x, p in zip(N0, n0)) / len(kt.gen); r0 = sum(x[2] and x[3] >= ls and p >= y for x, p in zip(A0, a0)) / len(A0)
                if f0 <= .03 and (best is None or r0 > best[1]): best = (y, r0, f0)
            if best: y = best[0]; print(f"{way:6s} likeness {ls} yes {y:.2f}: first half found {best[1]:.1%}, others {best[2]:.1%} | bank: found {sum(x[2] and x[3] >= ls and p >= y for x, p in zip(A1, a1))/len(A1):.1%} of {len(A1)}, others that call {sum(x[3] >= ls and p >= y for x, p in zip(N1, n1))/len(kt.new):.1%} of {len(kt.new)}")
    print("DONE")
