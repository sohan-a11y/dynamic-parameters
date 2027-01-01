"""Better keys from the same states: whitening (all directions equally loud) and two states together. Chosen on half of the questions, checked on the other half."""
import torch, torch.nn.functional as F, json, sys
D = torch.load(f"out/keys_{sys.argv[1]}.pt"); A, B, L = D["A"].float(), [b.float() for b in D["B"]], D["L"]; n = B[0].shape[0]; N = A.shape[0]
def white(K, lam, keep=512):
    mu = K.mean(0); U, S, V = torch.linalg.svd(K - mu, full_matrices=False); s = (S ** 2 / len(K)); w = 1 / (s + lam * s.mean()).sqrt(); V = V[:keep]; w = w[:keep]; return lambda x: F.normalize((x - mu) @ V.T * w, dim=-1)
def acc(C, h): t = torch.arange(n); ok = (C.argmax(1) == t); return ok[h].float().mean().item()
h1, h2 = torch.arange(0, n, 2), torch.arange(1, n, 2); res = []; cache = {}
def feat(t, l, lam):
    if (t, l, lam) not in cache:
        K = A[:, L.index(l), t]; f = white(K, lam) if lam is not None else (lambda x, mu=K.mean(0): F.normalize(x - mu, dim=-1)); cache[(t, l, lam)] = (f(K), [f(b[:, L.index(l), t]) for b in B])
    return cache[(t, l, lam)]
for lam in (None, 1.0, 0.3, 0.1):
    for a in [((0, 18),), ((0, 22),), ((1, 20),), ((1, 22),), ((0, 14), (1, 20)), ((0, 18), (1, 20)), ((0, 22), (1, 22)), ((0, 8), (0, 18), (1, 20)), ((0, 8), (0, 18), (1, 22))]:
        Cs = [sum(feat(t, l, lam)[1][j] @ feat(t, l, lam)[0].T for t, l in a) / len(a) for j in range(3)]; res.append((sum(acc(C, h1) for C in Cs) / 3, [round(acc(C, h2), 3) for C in Cs], lam, a))
for r in sorted(res, key=lambda r: -r[0])[:10]: print(f"{r[0]:.3f} on the first half | second half by wording {r[1]} | whitening {r[2]}, states {r[3]}")
print("plain best single:", max((r for r in res if r[2] is None and len(r[3]) == 1), key=lambda r: r[0]))
