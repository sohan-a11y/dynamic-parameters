"""Questions cut at the name. The fixed words before the name are run once per question form; then come the name, the rest of the question and the accepted answers (each on its own branch)."""
from net import *
from names import layers
import data as D

def cands(tok, it, most=6):
    out = []; seen = set(); a = [it["obj"]] + sorted((x for x in it["ans"] if x != it["obj"] and len(x) > 2), key=len)
    for x in a:
        for y in (x[:1].upper() + x[1:], x):
            t = tok(y)
            if 0 < len(t) <= 10 and tuple(t) not in seen: seen.add(tuple(t)); out.append(t)
        if len(out) >= most: break
    return out[:most]

class Quest:
    def __init__(s, net, items, most=2048, answers=6, rest=True, eot=False):
        s.net, s.items = net, items; s.cs = net.cs(128); G = {}; s.R = []; end = net.enc("<|eot_id|>") if eot else []
        for k, it in enumerate(items):
            p, nm = D.ids(net, it); a0 = nm[0]; base = p[a0:] if rest else p[a0:nm[-1] + 1]; P = a0; c = [x + end for x in ((it["cand"] if it.get("cand") else cands(net.enc, it, answers)) if answers else [])] if rest else []
            t = list(base); pos = list(range(P, P + len(base))); br = [0] * len(base); ask = []; tgt = []; own = []
            for j, a in enumerate(c):
                x0 = len(t); t += a[:-1]; pos += range(P + len(base), P + len(base) + len(a) - 1); br += [j + 1] * (len(a) - 1); ask += [len(base) - 1] + list(range(x0, x0 + len(a) - 1)); tgt += a; own += [j] * len(a)
            s.R.append(dict(t=t, pos=pos, br=br, ask=ask, tgt=tgt, own=own, n=len(nm), nc=len(c))); G.setdefault(tuple(p[:a0]), []).append(k)
        s.G = []; s.nm = []; s.words = 0
        for pre, K in G.items():
            K.sort(key=lambda k: len(s.R[k]["t"])); cuts = []; cur = []; P = len(pre); g = dict(pre=torch.tensor([list(pre)]), P=P, B=[])
            for k in K:
                if cur and (len(cur) + 1) * len(s.R[k]["t"]) > most: cuts.append(cur); cur = []
                cur.append(k)
            cuts.append(cur)
            for c in cuts:
                T = len(s.R[c[-1]]["t"]); f = lambda n, z: torch.tensor([s.R[k][n] + [z] * (T - len(s.R[k][n])) for k in c]); br = f("br", -1); tri = torch.ones(T, T, dtype=torch.bool).tril()
                one = all(s.R[k]["nc"] <= 1 for k in c); m = tri[None] if one else (tri[None] & ((br[:, None, :] == 0) | (br[:, None, :] == br[:, :, None]))) | torch.eye(T, dtype=torch.bool)[None]
                m = torch.cat([torch.ones(m.shape[0], T, P, dtype=torch.bool), m], 2)[:, None]; r = [b for b, k in enumerate(c) for _ in range(s.R[k]["n"])]; cc = [j for k in c for j in range(s.R[k]["n"])]; a0 = len(s.nm)
                s.nm += [(k, j - s.R[k]["n"]) for k in c for j in range(s.R[k]["n"])]
                g["B"].append(dict(k=c, ids=f("t", 0), pos=f("pos", 0), m=m, r=torch.tensor(r), c=torch.tensor(cc), i=torch.arange(a0, len(s.nm)), ar=torch.tensor([b for b, k in enumerate(c) for _ in s.R[k]["ask"]], dtype=torch.long), ac=torch.tensor([x for k in c for x in s.R[k]["ask"]], dtype=torch.long)))
                s.words += len(c) * T
            s.G.append(g)
        s.last = torch.tensor([b == -1 for _, b in s.nm]); s.item = torch.tensor([a for a, _ in s.nm]); s.nb = sum(len(g["B"]) for g in s.G)
    def begin(s, net=None, dt=BF): n = net or s.net; return [(n.emb[g["pre"]].float(), [n.emb[b["ids"]].to(dt) for b in g["B"]]) for g in s.G]
    def rope(s, b): return [c[b["pos"]][:, None] for c in s.cs]
    def step(s, n, i, W, X, hook=None, before=None):
        """hook(b, i, where, value, ctx) sees attention output, neurons and result; b holds r, c (where the name's words are) and i (their numbers)"""
        Y = []
        for (xp, xs), g in zip(X, s.G):
            P = g["P"]; xp, kv = n.block(W, i, xp, [c[:P] for c in s.cs], kv=True); out = []
            for x, b in zip(xs, g["B"]):
                B = x.shape[0]; y = n.block(W, i, x.float(), s.rope(b), (lambda *q, b=b: hook(b, *q)) if hook else None, past=(kv[0].expand(B, -1, -1, -1), kv[1].expand(B, -1, -1, -1)), mask=b["m"]); out.append(y.to(x.dtype))
            Y.append((xp, out))
        return Y
    def at(s, X):
        """the stream at every name word, in the order of s.nm"""
        return torch.cat([x[b["r"], b["c"]].float() for (_, xs), g in zip(X, s.G) for x, b in zip(xs, g["B"])])
    def put(s, X, H, keep=None):
        for (_, xs), g in zip(X, s.G):
            for x, b in zip(xs, g["B"]): x[b["r"], b["c"]] = H[b["i"]].to(x.dtype)
        return X
    def run(s, a=0, z=None, X=None, visit=None, hook=None, log=None):
        n = s.net; X = X or s.begin()
        for i, W in layers(n, a, z, log):
            X = s.step(n, i, W, X, hook)
            if visit: r = visit(i, X); X = X if r is None else r
        return X
    def grade(s, X, net=None, top=0):
        """right: the first choices spell an accepted answer; which: the one spelled (or the most likely); top: keep the best words of the distribution at every asked place"""
        n = net or s.net; N = len(s.R); right = [False] * N; first = [False] * N; lp = [-99.0] * N; which = [0] * N; s.say = [None] * N; s.dist = {}
        for (_, xs), g in zip(X, s.G):
            for x, b in zip(xs, g["B"]):
                if not len(b["ar"]): continue
                Lg = F.log_softmax(n.logits(x[b["ar"], b["ac"]].float()[None])[0], -1); am = Lg.argmax(-1); tg = torch.tensor([t for k in b["k"] for t in s.R[k]["tgt"]]); gt = Lg[torch.arange(len(tg)), tg]; hit = am == tg; a = 0
                if top: tv, ti = Lg.topk(top, -1)
                for k in b["k"]:
                    r = s.R[k]; own = torch.tensor(r["own"]); m = len(own); h, y = hit[a:a + m], gt[a:a + m]; s.say[k] = int(am[a]); best = -1e9
                    for j in range(r["nc"]):
                        w = own == j; ok = bool(h[w].all()); v = float(y[w].sum()); first[k] |= bool(h[w][0])
                        if ok and not right[k]: right[k] = True; which[k] = j; best = 1e9
                        if v > best: best = v; which[k] = j
                        lp[k] = max(lp[k], v)
                    if top: s.dist[k] = (ti[a:a + m].int(), tv[a:a + m].half())
                    a += m
        return dict(right=torch.tensor(right), lp=torch.tensor(lp), first=torch.tensor(first), which=torch.tensor(which))
