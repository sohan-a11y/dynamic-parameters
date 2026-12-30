"""Teach only the translator. Both models stay frozen. The lesson: with the big model's state plugged in at the name, the small model should say what the big model would say."""
from quest import *
from graft import Map, L, O
import random
ck = torch.utils.checkpoint if hasattr(torch.utils, "checkpoint") else None

class Desk:
    """a set of questions prepared for the small model S: its stream after layer l is computed once, then only the layers above are run"""
    def __init__(s, S, items, l, answers=1, most=2048):
        s.S, s.l, s.Q = S, l, Quest(S, items, most=most, answers=answers); s.nl = S.nl; X = s.Q.begin(); s.kv = []
        for i in range(S.nl):
            W = S.W[i]; Y = []; kvs = []
            for (xp, xs), g in zip(X, s.Q.G):
                P = g["P"]; xp, kv = S.block(W, i, xp, [c[:P] for c in s.Q.cs], kv=True); kvs.append(kv)
                if i < l: xs = [S.block(W, i, x.float(), s.Q.rope(b), past=(kv[0].expand(x.shape[0], -1, -1, -1), kv[1].expand(x.shape[0], -1, -1, -1)), mask=b["m"]).to(BF) for x, b in zip(xs, g["B"])]
                Y.append((xp, xs))
            X = Y; s.kv.append(kvs)
        s.X = X; s.J = [(gi, bi) for gi, g in enumerate(s.Q.G) for bi in range(len(g["B"]))]; s.own = s.Q.at(X)
    def fwd(s, gi, bi, new=None, more=None):
        """new: values for the name words after layer l. more: {layer: function(x at names) -> new x at names} for further places. Returns the stream at the end"""
        b = s.Q.G[gi]["B"][bi]; x = s.X[gi][1][bi].float()
        if new is not None: x = x.index_put((b["r"], b["c"]), new)
        ro = s.Q.rope(b); B = x.shape[0]
        for i in range(s.l, s.nl):
            kv = s.kv[i][gi]; x = s.S.block(s.S.W[i], i, x, ro, past=(kv[0].expand(B, -1, -1, -1), kv[1].expand(B, -1, -1, -1)), mask=b["m"])
            if more and i + 1 in more: x = x.index_put((b["r"], b["c"]), more[i + 1](b, x[b["r"], b["c"]]))
        return x
    def grade(s, f=None, more=None, top=0):
        """f(name word numbers, own states) -> new states"""
        X = []
        for gi, g in enumerate(s.Q.G): X.append((None, [s.fwd(gi, bi, f(b["i"], s.own[b["i"]]) if f else None, more) for bi, b in enumerate(g["B"])]))
        return s.Q.grade(X, s.S, top=top)

class Line(torch.nn.Module):
    """x' = x + g * (A h + c - x). Starts as the closed-form straight line"""
    def __init__(s, m, gate=0.7):
        super().__init__(); s.register_buffer("mx", m.mx.clone()); s.register_buffer("sx", m.sx.clone()); s.A = torch.nn.Parameter(m.A.clone()); s.c = torch.nn.Parameter(m.my.clone()); s.g = torch.nn.Parameter(torch.full((len(m.my),), float(gate)))
    def forward(s, h, x): return x + s.g * (((h.float() - s.mx) / s.sx) @ s.A + s.c - x)
    def groups(s, lr): return [dict(params=[s.A], lr=lr), dict(params=[s.c], lr=lr * 10), dict(params=[s.g], lr=lr * 100)]

def loss_like(lg, ids, lps, w):
    """cross-entropy to the big model's own distribution (its best words, the rest as one bucket)"""
    lp = F.log_softmax(lg, -1).gather(1, ids.long()); p = lps.float().exp(); rest = (1 - p.sum(1)).clamp(0, 1); q = (1 - lp.exp().sum(1)).clamp_min(1e-6)
    ent = -(p * lps.float()).sum(1) - torch.where(rest > 0, rest * rest.clamp_min(1e-9).log(), torch.zeros_like(rest)); return ((-(p * lp).sum(1) - rest * q.log() - ent) * w).sum()

def teach(desk, T, H, dist, steps, lr=3e-4, log=25, test=None, every=0, seed=0, later=0.3, file=None, warm=20, clip=1.0, t0=None):
    """H: big states for the name words in the desk's order; dist[k] = (best words, their log chances) at every asked place of question k"""
    opt = torch.optim.AdamW(T.groups(lr), weight_decay=0.0, betas=(0.9, 0.98)); R = random.Random(seed); order = []; t0 = t0 or time.time(); run = []; out = []; base = [g["lr"] for g in opt.param_groups]
    for st in range(steps):
        if not order: order = list(desk.J); R.shuffle(order)
        gi, bi = order.pop(); b = desk.Q.G[gi]["B"][bi]; f = min(1, (st + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * st / steps)))
        for g, z in zip(opt.param_groups, base): g["lr"] = z * f
        ids = torch.cat([dist[k][0] for k in b["k"]]); lps = torch.cat([dist[k][1] for k in b["k"]]); w = torch.cat([torch.tensor(([1.0] + [later] * (len(dist[k][0]) - 1)) if len(dist[k][0]) else []) for k in b["k"]])
        with torch.enable_grad():
            x = desk.fwd(gi, bi, T(H[b["i"]], desk.own[b["i"]])); los = loss_like(desk.S.logits(x[b["ar"], b["ac"]][None])[0], ids, lps, w) / len(b["k"]); los.backward()
        torch.nn.utils.clip_grad_norm_(T.parameters(), clip); opt.step(); opt.zero_grad(set_to_none=True); run.append(los.item())
        if (st + 1) % log == 0:
            m = f"  step {st+1}/{steps} loss {sum(run[-log:])/log:.3f} gate {T.g.mean().item() if hasattr(T, 'g') else 0:.2f} {time.time()-t0:.0f}s"; print(m, flush=True)
            if file: open(file, "a").write(m + "\n")
        if test and every and (st + 1) % every == 0: out.append((st + 1, test(T)))
    return out

@torch.no_grad()
def lesson_loss(desk, dist, T, H, js, later=0.3):
    tot = 0; n = 0
    for gi, bi in js:
        b = desk.Q.G[gi]["B"][bi]; ids = torch.cat([dist[k][0] for k in b["k"]]); lps = torch.cat([dist[k][1] for k in b["k"]]); w = torch.cat([torch.tensor(([1.0] + [later] * (len(dist[k][0]) - 1)) if len(dist[k][0]) else []) for k in b["k"]])
        x = desk.fwd(gi, bi, T(H[b["i"]], desk.own[b["i"]]) if T else None); tot += loss_like(desk.S.logits(x[b["ar"], b["ac"]][None])[0], ids, lps, w).item(); n += len(b["k"])
    return tot / n
