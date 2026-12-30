"""Questions about names, cut at the name. The fixed words before the name are run once per question form; then come the name, the rest of the question, and the possible answers, each on a branch of its own."""
from weights import *

def ids(net, it):
    """word numbers of the whole prompt, the places of the words of the name, and the places where the name ends again in the beginning of the answer (it["lead"])"""
    left = it["pre"] + it["q"][:it["a"]]; name = it["sub"]; right = it["q"][it["a"] + len(name):] + it["post"]
    if left.endswith(" "): left, name = left[:-1], " " + name                # words carry the space before them
    A, B = net.enc(left), net.enc(name); o = A + B; more = []
    if it.get("lead"):
        x, y = it["lead"].split("{}"); right += x; m = it["sub"]
        if right.endswith(" "): right, m = right[:-1], " " + m
        o += net.enc(right) + net.enc(m); more.append(len(o) - 1); right = y
    return o + (net.enc(right) if right else []), list(range(len(A), len(A) + len(B))), more
def cands(tok, it, most):
    out = []; seen = set()
    for x in [it["obj"]] + sorted((x for x in it["ans"] if x != it["obj"] and len(x) > 2), key=len):
        for y in (x[:1].upper() + x[1:], x):
            t = tok(y)
            if 0 < len(t) <= 10 and tuple(t) not in seen: seen.add(tuple(t)); out.append(t)
        if len(out) >= most: break
    return out[:most]

class Quest:
    def __init__(s, net, items, most=2048, answers=3):
        s.net, s.items = net, items; s.cs = net.cs(128); G = {}; s.R = []
        for k, it in enumerate(items):
            p, nm, more = ids(net, it); P = nm[0]; base = p[P:]; c = it["cand"] if it.get("cand") else cands(net.enc, it, answers); t = list(base); pos = list(range(P, P + len(base))); br = [0] * len(base); ask, tgt, own = [], [], []
            for j, a in enumerate(c): x0 = len(t); t += a[:-1]; pos += range(P + len(base), P + len(base) + len(a) - 1); br += [j + 1] * (len(a) - 1); ask += [len(base) - 1] + list(range(x0, x0 + len(a) - 1)); tgt += a; own += [j] * len(a)
            s.R.append(dict(t=t, pos=pos, br=br, ask=ask, tgt=tgt, own=own, n=len(nm), nc=len(c), more=[x - P for x in more])); G.setdefault(tuple(p[:P]), []).append(k)
        s.G, s.nm, s.words = [], [], 0
        for pre, K in G.items():
            K.sort(key=lambda k: len(s.R[k]["t"])); cuts, cur, P = [], [], len(pre); g = dict(pre=torch.tensor([list(pre)]), P=P, B=[])
            for k in K:
                if cur and (len(cur) + 1) * len(s.R[k]["t"]) > most: cuts.append(cur); cur = []
                cur.append(k)
            cuts.append(cur)
            for c in cuts:
                T = len(s.R[c[-1]]["t"]); f = lambda n, z: torch.tensor([s.R[k][n] + [z] * (T - len(s.R[k][n])) for k in c]); br = f("br", -1); tri = torch.ones(T, T, dtype=torch.bool).tril(); m = tri[None] if all(s.R[k]["nc"] <= 1 for k in c) else (tri[None] & ((br[:, None, :] == 0) | (br[:, None, :] == br[:, :, None]))) | torch.eye(T, dtype=torch.bool)[None]
                m = torch.cat([torch.ones(m.shape[0], T, P, dtype=torch.bool), m], 2)[:, None]; pl = [(b, j, (k, j - s.R[k]["n"])) for b, k in enumerate(c) for j in range(s.R[k]["n"])] + [(b, j, (k, -1)) for b, k in enumerate(c) for j in s.R[k]["more"]]; r = [x[0] for x in pl]; cc = [x[1] for x in pl]; a0 = len(s.nm); s.nm += [x[2] for x in pl]
                g["B"].append(dict(k=c, ids=f("t", 0), pos=f("pos", 0), m=m, r=torch.tensor(r), c=torch.tensor(cc), i=torch.arange(a0, len(s.nm)), ar=torch.tensor([b for b, k in enumerate(c) for _ in s.R[k]["ask"]]), ac=torch.tensor([x for k in c for x in s.R[k]["ask"]]))); s.words += len(c) * T
            s.G.append(g)
        s.last = torch.tensor([b == -1 for _, b in s.nm])
    def rope(s, b): return [c[b["pos"]][:, None] for c in s.cs]
    def at(s, X): return torch.cat([x[b["r"], b["c"]].float() for (_, xs), g in zip(X, s.G) for x, b in zip(xs, g["B"])])
