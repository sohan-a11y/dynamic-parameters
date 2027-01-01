"""X-ray of a language model: every lesson votes on every weight. For each of the model's own weights we work out
   pull   how the right answers want it to move (mean over the lessons)
   sure   do the lessons agree? (pull divided by its own scatter: a t-test for each single weight)
and from these a correction is calculated. Nothing is trained: one backward pass over the lessons, then arithmetic."""
import sys, os, json, time, math; HERE = os.path.dirname(os.path.abspath(__file__)); NINE = os.path.join(HERE, "..", "9-skills-and-facts-without-names"); sys.path.insert(0, NINE); os.chdir(NINE)      # the small model, the lessons and the tests are those of folder 9
from rounds import *; from kinds import FIRST, KINDS; import random as R_, numpy as np
XO = os.path.join(HERE, "out", ""); os.makedirs(XO, exist_ok=True); NAMES = ("q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"); ROLE = dict(q_proj="h", v_proj="h", o_proj="oi", gate_proj="m", up_proj="m", down_proj="di")
class Ray(Small):
    """the small model with a microscope (cap: inputs and pulls of every matrix) and with changed weights (dd: what is added to its matrices while the answer is written)"""
    cap = None; dd = None; eta = 1.0; sh = None                                # sh: one small part that every text shares (no copies for every row)
    def lin(s, i, n, x, P, j):
        y = super().lin(i, n, x, P, j)
        if s.cap is not None and torch.is_grad_enabled() and i >= s.l0 and n != "k_proj":
            y.retain_grad(); s.cap.append((i, n, x.detach(), y))
        if s.sh is not None and i >= 8 and n + ".a" in s.sh: z = F.linear(F.linear(x.float(), s.sh[n + ".a"][0, i - 8]), s.sh[n + ".b"][0, i - 8].T); y = y + (z if s.on is None else z * s.on[..., None].float()).to(y.dtype)
        if s.dd is not None and (i, n) in s.dd:
            w = s.dd[i, n]; z = F.linear(x, w) if w.layout == torch.strided else torch.ops.mkldnn._linear_pointwise(x, w, None, 'none', [], ''); e = s.eta * s.dd.get("scale", {}).get((i, n), 1.0); y = y + (z.float() * e * (1.0 if s.on is None else s.on[..., None].float())).to(y.dtype)
        return y
    def logits(s, x):
        if s.packed is not None and s.phead is None: return F.linear(norm(x, s.fn, s.eps), s.head).float()
        return super().logits(x)
class Talks(Lessons):
    """lessons whose answers can be followed back to every matrix"""
    def logp(s, g, part=None, R=None):
        E, S = s.E, s.S; CS = S.cs(4096); B = len(g); Tp = max(len(E[k]["prompt"]) - 1 for k in g); Ta = max(len(E[k]["words"]) for k in g); y = torch.zeros(B, Ta, S.d); see = torch.zeros(B, Tp, dtype=torch.bool); posa = torch.zeros(B, Ta, dtype=torch.long); kv = [[torch.zeros(B, s.KV[g[0]][0][0].shape[0], Tp, S.hd, dtype=BF) for _ in range(2)] for _ in range(S.nl - s.l0)]
        for r, k in enumerate(g):
            n = len(E[k]["prompt"]) - 1; y[r, :len(E[k]["words"])] = s.X[k].float(); see[r, Tp - n:] = True; posa[r] = torch.arange(Ta) + n
            for a, b in zip(kv, s.KV[k]): a[0][r, :, Tp - n:] = b[0]; a[1][r, :, Tp - n:] = b[1]
        if torch.is_grad_enabled(): y.requires_grad_()
        ro = [c[posa][:, None] for c in CS]; m = torch.cat([see[:, None].expand(B, Ta, Tp), torch.ones(Ta, Ta, dtype=torch.bool).tril()[None].expand(B, Ta, Ta)], 2)[:, None]
        for i in range(s.l0, S.nl): y = S.layer(i, y, ro, m, R, part, past=kv[i - s.l0])
        h = torch.cat([y[r, :len(E[k]["words"])] for r, k in enumerate(g)]); return F.log_softmax(S.logits(h[None])[0], -1)
    def mean(s, K, part=None, which=None, micro=2400):
        """how much is left to learn per word, for the lessons K"""
        t = 0; one = part is not None and part.K == 1; s.S.sh = part.p if one else None
        for g in cut(K, lambda k: len(s.E[k]["words"]), micro):
            R = part.rows(torch.tensor([which[k] for k in g])) if part is not None and not one else None; t += float(s.loss(g, None if one else part, R).sum())
        s.S.sh = None; return t / len(K)
    def loud(s, ok, share):
        """the words with the strongest pulls: most words are right already and say nothing"""
        z = sum(y.grad[ok].float().pow(2).sum(1) / y.grad[ok].float().pow(2).sum().clamp_min(1e-30) for i, n, x, y in s.S.cap if i % 4 == 0); j = z.topk(max(1, round(share * len(z))))[1].sort()[0]; s.heard = s.heard + [float(z[j].sum() / z.sum())] if hasattr(s, "heard") else [float(z[j].sum() / z.sum())]; return j
    def pulls(s, K, micro=420, draw=False, seed=0, part=None, thin=None, name="k", strong=None):
        """inputs X and pulls D of every matrix at every word of the lessons K; the change that helps most is D'X. They are laid on the disk, layer by layer. draw: the words are drawn from the model itself (how much does it care about each weight?). thin: keep only that share of the words"""
        S = s.S; G = Pulls(name); S.sh = part.p if part is not None else None
        for g in cut(K, lambda k: len(s.E[k]["words"]), micro):
            S.cap = []
            with torch.enable_grad():
                if draw:
                    lp = s.logp(g); t = torch.multinomial(lp.detach().exp(), 1, generator=torch.Generator().manual_seed(seed + g[0])); l = -lp.gather(1, t).sum()
                else: l = s.loss(g, None, None).sum()
                l.backward(); del l
            ok = torch.zeros(len(g), max(len(s.E[k]["words"]) for k in g), dtype=torch.bool); who = []
            for r, k in enumerate(g): ok[r, :len(s.E[k]["words"])] = True; who += [k] * len(s.E[k]["words"])
            j = torch.arange(len(who)) if thin is None and strong is None else s.loud(ok, strong) if strong else torch.randperm(len(who), generator=torch.Generator().manual_seed(g[0]))[:max(1, round(thin * len(who)))].sort()[0]; lay = {}
            for i, n, x, y in S.cap: z = lay.setdefault(i, {}); z[n] = -y.grad[ok][j]; z.setdefault(ROLE[n], x[ok][j])
            S.cap = None; del x, y; G.add(lay, torch.tensor(who)[j])
        S.sh = None; return G
TMP = os.path.join(HERE, "tmp"); os.makedirs(TMP, exist_ok=True)
class Pulls:
    """inputs and pulls on the disk, one small file for every layer and group of lessons"""
    def __init__(s, name): s.name, s.n, s.w = name, 0, []; [os.remove(f"{TMP}/{f}") for f in os.listdir(TMP) if f.startswith(name + "_")]
    def add(s, lay, who): [torch.save(v, f"{TMP}/{s.name}_{i}_{s.n}.pt") for i, v in lay.items()]; s.n += 1; s.w.append(who)
    def drop(s): [os.remove(f"{TMP}/{f}") for f in os.listdir(TMP) if f.startswith(s.name + "_")]
    @property
    def who(s): return torch.cat(s.w)
    def layer(s, i): L_ = [torch.load(f"{TMP}/{s.name}_{i}_{c}.pt") for c in range(s.n)]; return {k: torch.cat([l[k] for l in L_]).float() for k in L_[0]}
def pool(S, KS, train, held, files=None, seed=5, more=()):
    """lessons for each skill, cut into calculating and checking lessons; more: other lessons (kind, prompt, words)"""
    files = files or {k: ("va1" if k in ("remainder", "worktogether", "series", "clockangle", "lastletters", "countletter", "swaps", "roman") else "va4" if k == "shift" else "va3" if k in ("regex", "strftime") else "va2g") for k in KS}; eot = S.enc("<|eot_id|>")[0]; E, part = [], {}
    for k in KS:
        R = [r for r in json.load(open(f"out/{files[k]}.json")) if r["kind"] == k]; R_.Random(seed).shuffle(R); a = []
        for r in R[:train + held]: w = list(r["good"][0]); w = w if w[-1] == eot else w + [eot]; E.append(example(S.prompt(FIRST[KINDS[k][1]] + "\n\n" + r["ask"]), w, 0)); a.append(len(E) - 1)
        h = min(held, len(a) // 3); part[k] = (a[h:], a[:h])
    for k, p, w in more: E.append(example(p, w, 0)); part.setdefault(k, ([], [])); part[k][0].append(len(E) - 1)
    return E, part
def memory(): return int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9
