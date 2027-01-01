"""Calling by meaning: from which likeness on should a neuron be called? New wordings must find their neuron, hundreds of other questions must find nothing."""
import torch, torch.nn.functional as F, json, sys
name = "trivia"; D = torch.load(f"out/keys_{name}.pt"); A, B, L = D["A"].float(), [b.float() for b in D["B"]], D["L"]; n = B[0].shape[0]; bank = torch.load("out/part_f2.pt", weights_only=False)["kinds"]; C = {int(k): v for k, v in json.load(open("data/trivia_checked.json")).items()}; rest = list(range(n, A.shape[0]))
def white(K, lam=0.1, keep=512): mu = K.mean(0); _, S, V = torch.linalg.svd(K - mu, full_matrices=False); s = S ** 2 / len(K); w = 1 / (s + lam * s.mean()).sqrt(); return lambda x: F.normalize((x - mu) @ V[:keep].T * w[:keep], dim=-1)
F_ = [(0, 8), (0, 18), (1, 20)]; gen = rest[::2]; new = rest[1::2]                      # the loudness is measured on one half of the other questions, false calls are counted on the other half
W = [white(A[gen][:, L.index(l), t]) for t, l in F_]; key = lambda X: sum(0 for _ in ()) or torch.cat([w(X[:, L.index(l), t]) for w, (t, l) in zip(W, F_)], 1) / len(F_) ** .5
K = key(A[bank]); neg = (key(A[new]) @ K.T).max(1)[0]; out = []
P = [(k, i, w) for k in bank for i, w in ((0, 0), (1, 2)) if k in C and C[k][i]]; X = torch.stack([B[w][k] for k, i, w in P]); s, r = (key(X) @ K.T).max(1); ok = torch.tensor([bank[int(j)] == k for (k, _, _), j in zip(P, r)])
ev = (key(B[1][bank]) @ K.T); s2, r2 = ev.max(1); ok2 = r2 == torch.arange(len(bank)); own = (key(A[bank]) @ K.T).diagonal()
print(f"right neuron most alike: {ok.float().mean():.1%} of {len(P)} checked new wordings, {ok2.float().mean():.1%} of {len(bank)} everyday wordings")
for th in (.3, .35, .4, .45, .5, .55, .6): print(f"from {th}: called right {((s >= th) & ok).float().mean():.1%}, called wrong {((s >= th) & ~ok).float().mean():.1%} (checked wordings) | everyday wordings right {((s2 >= th) & ok2).float().mean():.1%} | other questions that call something {(neg >= th).float().mean():.1%} of {len(new)}")
print("\nwith two keys for each neuron (the question and its everyday wording):")
K2 = key(B[1][bank]); best = lambda Q: torch.maximum(key(Q) @ K.T, key(Q) @ K2.T); mean = lambda Q: key(Q) @ F.normalize(K + K2, dim=-1).T
for nm, f in (("the better of both", best), ("the middle of both", mean)):
    s, r = f(X).max(1); ok = torch.tensor([bank[int(j)] == k for (k, _, _), j in zip(P, r)]); neg = f(A[new]).max(1)[0]; print(nm, f"right neuron most alike {ok.float().mean():.1%}")
    for th in (.35, .4, .45, .5, .55): print(f"  from {th}: called right {((s >= th) & ok).float().mean():.1%}, called wrong {((s >= th) & ~ok).float().mean():.1%} | other questions that call something {(neg >= th).float().mean():.1%}")
j = (f(A[new]).max(1)); print("the most alike other questions:"); M = json.load(open("out/facts_trivia.json"))
import sys; sys.argv = ["x"]; from facts2 import trivia, sciq
have = {x["q"] for x in M}; more = [x["q"] for x in trivia(5000) + sciq(600) if x["q"] not in have]; nq = [more[i - n] for i in new]
for i in j[0].argsort(descending=True)[:12].tolist(): print(f"  {j[0][i]:.2f} | {nq[i][:95]} | calls: {M[bank[int(j[1][i])]]['q'][:95]}")
