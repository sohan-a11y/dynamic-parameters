"""The exam with questions that the frozen small model has read once for all: every test of a part then only costs the words of the answers."""
from learn2 import *; from kinds import *; from calc import Pocket; import gc
class Mock:
    def __init__(s, S, T, name, batch=80):
        """T: problems. The keys and values of the questions are kept in a scratch file"""
        s.S, s.T = S, T; P = [S.prompt(p["q"]) for p in T]; O = sorted(range(len(P)), key=lambda k: len(P[k])); s.G = [O[a:a + batch] for a in range(0, len(O), batch)]; s.P = P; s.f = f"/home/claude/skill/tmp_{name}"; CS = S.cs(4096); t0 = time.time(); S.pack()
        for j, K in enumerate(s.G):
            if os.path.exists(f"{s.f}_{j}.pt"): continue
            Tp = max(len(P[k]) - 1 for k in K); pad = torch.tensor([Tp - len(P[k]) + 1 for k in K]); x = S.emb[torch.tensor([[0] * int(p) + P[k][:-1] for k, p in zip(K, pad)])].float(); see = torch.arange(Tp)[None] >= pad[:, None]; ro = [c[(torch.arange(Tp)[None] - pad[:, None]).clamp_min(0)][:, None] for c in CS]; m = ((torch.ones(Tp, Tp, dtype=torch.bool).tril()[None] & see[:, None]) | torch.eye(Tp, dtype=torch.bool)[None])[:, None]; kv = []
            for i in range(S.nl): g = []; x = S.layer(i, x, ro, m, give=g); kv.append((g[0][0].clone(), g[0][1].clone()))
            torch.save(dict(kv=kv, pad=pad), f"{s.f}_{j}.pt")
        print(f"  exam: {len(T)} questions read by the small model, {time.time()-t0:.0f}s", flush=True)
    def run(s, part=None, which=None, most=130, calc=False):
        """answers of the small model with the part `which[k]` for problem k. Returns [(words, finished?)]"""
        S = s.S; S.packed or S.pack(); END_ = {S.enc("<|eot_id|>")[0], S.enc("<|end_of_text|>")[0]}; out = [None] * len(s.T); CS = S.cs(4096)
        for j, K in enumerate(s.G):
            D = torch.load(f"{s.f}_{j}.pt", mmap=True); pad = D["pad"]; Tp = D["kv"][0][0].shape[2]; B = len(K); kv = []
            for a, b in D["kv"]: q = [torch.empty(B, a.shape[1], Tp + most, S.hd, dtype=BF) for _ in range(2)]; q[0][:, :, :Tp] = a; q[1][:, :, :Tp] = b; kv.append(q)
            see = torch.zeros(B, Tp + most, dtype=torch.bool); see[:, :Tp] = torch.arange(Tp)[None] >= pad[:, None]; P = part.rows(torch.tensor([which[k] for k in K])) if part is not None else None; nx = torch.tensor([s.P[k][-1] for k in K]); act = list(range(B)); txt = [[] for _ in K]; done = [False] * B; pk = Pocket(S.tok, B) if calc else None
            for st in range(most):
                keep = [r for r, z in enumerate(act) if not done[z]]
                if not keep: break
                if len(keep) < 0.7 * len(act):
                    z = torch.tensor(keep); act = [act[r] for r in keep]; nx = nx[z]; see = see[z]; P = {n_: v[z] for n_, v in P.items()} if P is not None else None
                    for q in kv: q[0] = q[0][z]; q[1] = q[1][z]
                at = Tp + st; see[:, at] = True; x = S.emb[nx[:, None]].float(); ro = [c[(at - pad[torch.tensor(act)])[:, None]][:, None] for c in CS]; mk = see[:, None, None, :at + 1]
                if part is not None: part.at = torch.zeros(len(act), dtype=torch.long) if st == 0 else None
                for i in range(S.nl): x = S.layer(i, x, ro, mk, P, part, kv[i], at)
                nx = S.logits(x)[:, 0].argmax(-1)
                if pk: nx = torch.tensor([t if done[r] else pk(r, t, txt[r]) for r, t in zip(act, nx.tolist())])
                for r, t in zip(act, nx.tolist()):
                    if not done[r]:
                        done[r] = t in END_
                        if not done[r]: txt[r].append(t)
            for r, k in enumerate(K): out[k] = (txt[r], done[r])
        if part is not None: part.at = None
        return out
    def mark(s, O): return [bool(right(p["kind"], p["a"], s.S.text(o), p["q"])) for p, (o, _) in zip(s.T, O)]
    def table(s, ok, kinds): return "  ".join(f"{k} {sum(bool(z) for p, z in zip(s.T, ok) if p['kind'] == k)}" for k in kinds)
