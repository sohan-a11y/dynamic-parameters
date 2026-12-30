"""The exam: every question is run once with up to six accepted answers behind it. Right = the model's own first choice, word by word, spells one of them."""
import torch, torch.nn.functional as F
from net import *
import data as D

def cands(net, it, most=6):
    out = []; seen = set()
    a = [it["obj"]] + sorted((x for x in it["ans"] if x != it["obj"] and len(x) > 2), key=len)
    for x in a:
        for y in (x[:1].upper() + x[1:], x):
            t = net.enc(y)
            if 0 < len(t) <= 10 and tuple(t) not in seen: seen.add(tuple(t)); out.append(t)
        if len(out) >= most: break
    return out[:most]

class Exam:
    """batches with per-word positions and masks: the prompt, then each accepted answer as its own branch"""
    def __init__(s, net, items, most=2048, answers=True):
        s.items = items; s.net = net; R = []
        for it in items:
            p, name = D.ids(net, it); c = cands(net, it) if answers else []; t = list(p); pos = list(range(len(p))); br = [0] * len(p); ask = []; tgt = []; own = []
            for j, a in enumerate(c):
                x0 = len(t); t += a[:-1]; pos += range(len(p), len(p) + len(a) - 1); br += [j + 1] * (len(a) - 1)
                ask += [len(p) - 1] + list(range(x0, x0 + len(a) - 1)); tgt += a; own += [j] * len(a)
            R.append(dict(ids=t, pos=pos, br=br, ask=ask, tgt=tgt, own=own, name=name, np=len(p), nc=len(c)))
        s.R = R; o = sorted(range(len(R)), key=lambda k: len(R[k]["ids"])); s.B = []; cur = []
        for k in o:
            if cur and (len(cur) + 1) * len(R[k]["ids"]) > most: s.B.append(cur); cur = []
            cur.append(k)
        if cur: s.B.append(cur)
        s.T = []
        for c in s.B:
            T = len(R[c[-1]]["ids"]); f = lambda n, z: torch.tensor([R[k][n] + [z] * (T - len(R[k][n])) for k in c])
            ids, pos, br = f("ids", 0), f("pos", 0), f("br", -1); tri = torch.ones(T, T, dtype=torch.bool).tril()
            m = tri[None] & ((br[:, None, :] == 0) | (br[:, None, :] == br[:, :, None])); m |= torch.eye(T, dtype=torch.bool)[None]
            s.T.append(dict(ids=ids, pos=pos, mask=m[:, None]))
        s.maxpos = max(max(r["pos"]) for r in R) + 1
        s.cs = net.cs(s.maxpos); s.words = sum(len(r["ids"]) for r in R)
        # name words: (batch, row, column) of each, and which item / which place in the name
        s.nm = []; where = {k: (b, r) for b, c in enumerate(s.B) for r, k in enumerate(c)}
        for k, r in enumerate(R):
            for j, x in enumerate(r["name"]): b, row = where[k]; s.nm.append((k, j - len(r["name"]), b, row, x))
        s.by = [[i for i, n in enumerate(s.nm) if n[2] == b] for b in range(len(s.B))]
        s.last = torch.tensor([n[1] == -1 for n in s.nm]); s.item = torch.tensor([n[0] for n in s.nm])
    def rc(s, b): i = s.by[b]; return torch.tensor([s.nm[k][3] for k in i], dtype=torch.long), torch.tensor([s.nm[k][4] for k in i], dtype=torch.long), torch.tensor(i, dtype=torch.long)
    def start(s, net=None, dt=torch.float32): return [(net or s.net).emb[t["ids"]].to(dt) for t in s.T]
    def rope(s, b): p = s.T[b]["pos"]; return [c[p][:, None] for c in s.cs]
    def run(s, X, a, z, hook=None, visit=None, net=None, log=None):
        """layers a..z-1 over all batches; hook(b, i, where, value, ctx); visit(i, b, x)"""
        n = net or s.net; nx = ThreadPoolExecutor(1); get = (lambda i: n.W[i]) if n.keep else n.read; fut = nx.submit(get, a) if a < z else None; t0 = time.time(); wait = 0
        for i in range(a, z):
            t = time.time(); W = fut.result(); wait += time.time() - t; fut = nx.submit(get, i + 1) if i + 1 < z else None
            for b in range(len(X)):
                hk = (lambda *q, b=b: hook(b, *q)) if hook else None
                X[b] = n.block(W, i, X[b], s.rope(b), hk, mask=s.T[b]["mask"])
                if visit: visit(i, b, X[b])
            del W
            if log and ((i + 1) % log == 0 or i + 1 == z): print(f"  layer {i+1}/{z} {time.time()-t0:.0f}s, read {n.S.bytes/1e9:.1f} GB, waited {wait:.0f}s", flush=True)
        return X
    def step(s, n, i, W, X, hook=None):
        for b in range(len(X)): x = n.block(W, i, X[b].float(), s.rope(b), (lambda *q, b=b: hook(b, *q)) if hook else None, mask=s.T[b]["mask"]); X[b] = x.to(X[b].dtype)
        return X
    def grade(s, X, net=None):
        """per item: right (any accepted answer is spelled by first choices), best answer's log chance per item, first word right"""
        n = net or s.net; right = [False] * len(s.R); lp = [-99.0] * len(s.R); first = [False] * len(s.R); s.say = [None] * len(s.R)
        for b, c in enumerate(s.B):
            rows = [r for r, k in enumerate(c) for _ in s.R[k]["ask"]]; cols = [x for k in c for x in s.R[k]["ask"]]
            L = F.log_softmax(n.logits(X[b][torch.tensor(rows), torch.tensor(cols)][None])[0], -1); am = L.argmax(-1); tg = torch.tensor([t for k in c for t in s.R[k]["tgt"]]); g = L[torch.arange(len(tg)), tg]; hit = am == tg; x = 0
            for k in c:
                r = s.R[k]; own = torch.tensor(r["own"]); m = len(own); h, gg, a = hit[x:x + m], g[x:x + m], am[x:x + m]; x += m; s.say[k] = int(a[0])
                for j in range(r["nc"]):
                    w = own == j; right[k] |= bool(h[w].all()); lp[k] = max(lp[k], float(gg[w].sum())); first[k] |= bool(h[w][0])
        return dict(right=torch.tensor(right), lp=torch.tensor(lp), first=torch.tensor(first))
