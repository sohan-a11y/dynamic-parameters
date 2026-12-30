"""Hand the big model's inner state at the name to the small model, translated by a straight-line map, and see whether the small model can answer from it."""
from exam import *
from names import Names, layers
O = "/home/claude/recall/st/"
def L(f): return torch.load(O + f + ".pt")

class Map:
    """straight-line translation with offset, fitted on the calibration names; scaled per dimension so that a few huge dimensions do not rule"""
    def __init__(s, X, Y, lam=0.03):
        X, Y = X.float(), Y.float(); s.mx, s.my = X.mean(0), Y.mean(0); s.sx = (X - s.mx).pow(2).mean(0).sqrt() + 1e-6; X0 = (X - s.mx) / s.sx; Y0 = Y - s.my
        G = X0.T @ X0 / len(X0); G += torch.eye(len(G)) * lam; s.A = torch.linalg.solve(G, X0.T @ Y0 / len(X0))
    def __call__(s, X): return ((X.float() - s.mx) / s.sx) @ s.A + s.my

def fits(X, Y, lams, Xt, Yt):
    """share of the variance explained on names not used for the fit"""
    X, Y, Xt, Yt = X.float(), Y.float(), Xt.float(), Yt.float(); out = []
    for l in lams: m = Map(X, Y, l); r = (Yt - m(Xt)).pow(2).sum() / (Yt - m.my).pow(2).sum(); out.append((l, 1 - r.item()))
    return out

class Bench:
    """the small model on a set of questions, with its stream kept at some layers so that a change at the name can start from there"""
    def __init__(s, S, items, keep, order):
        s.S = S; s.E = Exam(S, items); s.keep = {}; X = s.E.start(); s.own = {}
        def v(i, b, x):
            if i + 1 in keep: s.keep.setdefault(i + 1, {})[b] = x.to(BF)
            r, c, i_ = s.E.rc(b)
            if len(r): s.own.setdefault(i + 1, torch.zeros(len(s.E.nm), S.d))[i_] = x[r, c].float()
        X = s.E.run(X, 0, S.nl, visit=v); s.base = s.E.grade(X)
        pos = {tuple(x): r for r, x in enumerate(order)}; s.pos = pos
    def rows(s, ids):
        """row numbers in a recorded state file (order = (item, place)) for every name word of this bench; ids: item number in the recording for each item here"""
        return torch.tensor([s.pos[(ids[n[0]], n[1])] for n in s.E.nm])
    def go(s, l, H, only=None, add=False, more=None):
        """replace (or add to) the stream after layer l at the name words by H [n, d]; more = {layer: H} further changes on the way up"""
        X = [s.keep[l][b].float() for b in range(len(s.E.B))]; sel = torch.ones(len(s.E.nm), dtype=torch.bool) if only is None else only
        def put(X, H, b):
            r, c, i = s.E.rc(b); k = sel[i]; r, c, i = r[k], c[k], i[k]
            if add: X[b][r, c] += H[i].float()
            else: X[b][r, c] = H[i].float()
        for b in range(len(X)): put(X, H, b)
        vis = (lambda i, b, x: put(X, more[i + 1], b) if i + 1 in more else None) if more else None
        X = s.E.run(X, l, s.S.nl, visit=vis); return s.E.grade(X)

def show(name, g, base, big, log=None):
    """gain = share of the facts only the big model knew that are now right; kept = share of the small model's own facts still right"""
    r, b, m = g["right"], base["right"], big; G = m & ~b; K = b; x = dict(gain=r[G].float().mean().item(), first=g["first"][G].float().mean().item(), kept=r[K].float().mean().item(), lp=(g["lp"] - base["lp"])[G].mean().item())
    t = f"{name:58s} gain {x['gain']:.0%} (first word {x['first']:.0%})  kept {x['kept']:.0%}  log chance {x['lp']:+.2f}"; print(t, flush=True)
    if log: open(log, "a").write(t + "\n")
    return x
