"""Joins the parts of several pressings into one bank. usage: merge.py out part part ..."""
import torch, sys
D = [torch.load(f"out/part_{n}.pt", weights_only=False) for n in sys.argv[2:]]; assert all(d["form"] == D[0]["form"] and d["layers"] == D[0]["layers"] and d["r"] == D[0]["r"] and not d["one"] for d in D); K, P = [], {n: [] for n in D[0]["p"]}
for d in D:
    for j, k in enumerate(d["kinds"]):
        if k in K: continue                                                    # the first one named wins
        K.append(k); [P[n].append(d["p"][n][j]) for n in P]
torch.save(dict(D[0], p={n: torch.stack(v) for n, v in P.items()}, kinds=K, args=sys.argv[2:]), f"out/part_{sys.argv[1]}.pt"); print(len(K), "parts:", K)
