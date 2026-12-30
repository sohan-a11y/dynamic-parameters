"""Only the name's words go through the model; the fixed words before the name are run once per question form and reused."""
import torch
from net import *
import data as D

class Names:
    def __init__(s, net, items, most=2048):
        s.net = net; s.items = items; G = {}
        for k, it in enumerate(items): p, nm = D.ids(net, it); G.setdefault(tuple(p[:nm[0]]), []).append((k, [p[x] for x in nm]))
        s.G = []; s.nm = []
        for pre, L in G.items():
            L.sort(key=lambda x: len(x[1])); cur = []; B = []
            for x in L:
                if cur and (len(cur) + 1) * len(x[1]) > most: B.append(cur); cur = []
                cur.append(x)
            B.append(cur); g = dict(pre=torch.tensor([list(pre)]), B=[])
            for c in B:
                T = len(c[-1][1]); P = len(pre); ids = torch.tensor([t + [0] * (T - len(t)) for _, t in c]); ok = torch.tensor([[1] * len(t) + [0] * (T - len(t)) for _, t in c]).bool()
                m = torch.cat([torch.ones(T, P, dtype=torch.bool), torch.ones(T, T, dtype=torch.bool).tril()], 1); g["B"].append(dict(ids=ids, ok=ok, mask=m[None, None], P=P))
                for k, t in c: s.nm += [(k, j - len(t)) for j in range(len(t))]
            s.G.append(g)
        s.n = len(s.nm); s.item = torch.tensor([a for a, _ in s.nm]); s.last = torch.tensor([b == -1 for _, b in s.nm]); s.words = s.n
        s.cs = net.cs(64)
    def begin(s, net=None):
        n = net or s.net; return [(n.emb[g["pre"]].float(), [n.emb[b["ids"]].float() for b in g["B"]]) for g in s.G]
    def flat(s, X): return torch.cat([x[b["ok"]] for (_, xs), g in zip(X, s.G) for x, b in zip(xs, g["B"])])
    def put(s, X, H):
        """write states back: H [n, d] in the order of s.nm"""
        a = 0
        for (_, xs), g in zip(X, s.G):
            for x, b in zip(xs, g["B"]): m = int(b["ok"].sum()); x[b["ok"]] = H[a:a + m].float(); a += m
        return X
    def step(s, n, i, W, X, hook=None):
        Y = []
        for (xp, xs), g in zip(X, s.G):
            P = xp.shape[1]; xp, kv = n.block(W, i, xp, [c[:P] for c in s.cs], kv=True); out = []
            for x, b in zip(xs, g["B"]):
                B, T, _ = x.shape; past = (kv[0].expand(B, -1, -1, -1), kv[1].expand(B, -1, -1, -1)); out.append(n.block(W, i, x, [c[P:P + T] for c in s.cs], hook, past=past, mask=b["mask"]))
            Y.append((xp, out))
        return Y
    def run(s, a=0, z=None, visit=None, hook=None, log=None, X=None):
        """visit(i, H): H = the stream after layer i at every name word [n, d], in the order of s.nm"""
        n = s.net; z = n.nl if z is None else z; X = X or s.begin()
        if visit: visit(-1, s.flat(X))
        for i, W in layers(n, a, z, log):
            X = s.step(n, i, W, X, hook)
            if visit: visit(i, s.flat(X))
        return s.flat(X)

def layers(n, a=0, z=None, log=None):
    """hands out the weights of one layer after another; the next one is already being read"""
    z = n.nl if z is None else z; nx = ThreadPoolExecutor(1); get = (lambda i: n.W[i]) if n.keep else n.read; fut = nx.submit(get, a) if a < z else None; t0 = time.time(); wait = 0
    for i in range(a, z):
        t = time.time(); W = fut.result(); wait += time.time() - t; fut = nx.submit(get, i + 1) if i + 1 < z else None
        yield i, W
        del W
        if log and ((i + 1) % log == 0 or i + 1 == z): print(f"  layer {i+1}/{z} {time.time()-t0:.0f}s, read {n.S.bytes/1e9:.1f} GB, waited {wait:.0f}s", flush=True)
