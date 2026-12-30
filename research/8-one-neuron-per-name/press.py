"""Step 2. Press what the big model said about each name into ONE new neuron of the small model: one row of 3,072 numbers that is added to the small model's stream after layer l when the last word of that name is read.
Both models stay frozen. A row is made in a few steps: change it so that the small model's next word comes closer to what the big model said. A name with several facts still gets one row.
usage: press.py tag out n,many,land,code [l=8] [steps=12] [size of a step=0.15] [first k questions only] [first: use only the first word of its answers] [chat: add a lesson in normal chat]"""
from small import *; from exam_items import items, P, END, LEAD
def ways(x):
    """the ways in which a fact comes up; one is used in every step. Three are questions with a short answer. The fourth, only with "chat", is normal chat, where the answer stands inside a sentence. The wordings of the test are never used here"""
    n = x["sub"]; q = x["forms"][0].replace("{}", n); lead = LEAD.get(n) or LEAD.get(x["prop"])
    w = ([q] + [t.replace("{}", n) for t in P[x["prop"]][0] if t.replace("{}", n) != q])[:3] if x["prop"] in P else [q, "Quick question: " + q, "Can you tell me this? " + q]
    return [(z, None) for z in w] + [(q, lead) if lead else (w[0], None)]
def inside(tok, y):
    """the same answer in the middle of a sentence: its first word now carries a space"""
    sp = lambda t: tok.encode(" " + tok.decode([t]), add_special_tokens=False).ids; w = tok.encode(" " + tok.decode(y["words"]), add_special_tokens=False).ids; i, p = y["top"]
    if sp(y["words"][0]) == w[:1] and w[1:] == list(y["words"][1:]):
        z = [(sp(t), q) for t, q in zip(i[0].tolist(), p[0].float().tolist())]; z = [(a[0], q) for a, q in z if len(a) == 1]; z += [(z[-1][0], -30.0)] * (i.shape[1] - len(z)); j = i.clone(); r = p.float().clone(); j[0] = torch.tensor([a for a, _ in z]); r[0] = torch.tensor([q for _, q in z]); return dict(y, words=w, top=(j, r))
    if not y["right"]: return None
    j = torch.zeros(len(w), i.shape[1], dtype=torch.int32); r = torch.full(j.shape, -30.0); j[:, 0] = torch.tensor(w); r[:, 0] = 0.0; return dict(y, words=w, top=(j, r))          # cut into other pieces: then simply this answer
def press(S, I, said, l=8, steps=12, lr=0.15, group=54, save=None, keep=None, first=False, chat=False, own=None):
    """I: the questions; said: what the big model said to each. keep: only these questions are used. first: use only the first word of the big model's answer. chat: add the lesson in normal chat (then use 16 steps). own: {name: [(other question, the small model's own words) for each lesson]}, so that its other knowledge about the name stays. Returns the rows and the names"""
    t0 = time.time(); names = {}; [names.setdefault(x["sub"], []).append(k) for k, x in enumerate(I) if keep is None or k in keep]; NM = list(names); V = torch.zeros(len(NM), S.d); G = [[]]; log = []
    for r, m in enumerate(NM):
        if sum(len(names[NM[z]]) for z in G[-1]) + len(names[m]) > group: G.append([])
        G[-1].append(r)
    for R in G:
        A = [[] for _ in range(4 if chat else 3)]
        for r in R:
            for k in names[NM[r]]:
                for w, (q, lead) in enumerate(ways(I[k])[:len(A)]):
                    y = said[k] if lead is None else inside(S.tok, said[k])
                    if y is None: q, lead, y = ways(I[k])[0][0], None, said[k]
                    A[w].append((dict(I[k], q=q, a=q.rfind(I[k]["sub"]), cand=[list(y["words"])], **(dict(lead=lead, post=END) if lead else {})), y, r - R[0]))
            if own:
                for w, (q, y) in enumerate(own[NM[r]][:len(A)]): A[w].append((dict(I[names[NM[r]][0]], q=q, a=q.rfind(NM[r]), cand=[list(y["words"])]), y, r - R[0]))
        T = [Desk(S, [x[0] for x in a], l) for a in A]
        size = T[0].own[T[0].Q.last].norm(dim=1).mean().item(); v = torch.zeros(len(R), S.d, requires_grad=True); step = lr * size / S.d ** 0.5; opt = torch.optim.Adam([v], lr=step); hist = []
        for st in range(steps):
            d, z = T[st % len(T)], A[st % len(A)]; row = torch.tensor([z[k][2] for k, _ in d.Q.nm]); tot = 0
            for g in opt.param_groups: g["lr"] = step * (1 - 0.7 * st / steps)
            for gi, bi in d.J:
                b = d.Q.G[gi]["B"][bi]; O = [z[k][1] for k in b["k"]]; i = b["i"]
                with torch.enable_grad():
                    x = d.fwd(gi, bi, d.own[i] + v[row[i]] * d.Q.last[i][:, None]); w = torch.tensor([float(j == 0 or (o["right"] and not first)) for o in O for j in range(len(o["words"]))])          # where the big model's answer is not one of the accepted ones, only its first word is known
                    e = distance(S.logits(x[b["ar"], b["ac"]][None])[0], torch.cat([o["top"][0] for o in O]), torch.cat([o["top"][1] for o in O]), w); e.backward()
                tot += e.item()
            opt.step(); opt.zero_grad(); hist.append(tot / len(z))
        V[torch.tensor(R)] = v.detach(); log.append(hist); print(f"  names {R[-1]+1}/{len(NM)}  left to learn per fact: {' '.join(f'{h:.2f}' for h in hist)}  size of a neuron {v.detach().norm(dim=1).mean()/size:.2f}  {time.time()-t0:.0f}s", flush=True)
        if save: torch.save(dict(V=V, names=NM, l=l, log=log, seconds=time.time() - t0, done=R[-1] + 1, **save[1]), save[0])
    return V, NM
if __name__ == "__main__":
    a = sys.argv; tag, out = a[1], a[2]; I = items(*[int(z) for z in a[3].split(",")]); l = int(a[4]) if len(a) > 4 else 8; steps = int(a[5]) if len(a) > 5 else 12; lr = float(a[6]) if len(a) > 6 else 0.15; k = int(a[7]) if len(a) > 7 else len(I); S = Net(); said = load_said(tag, S); assert len(said) == len(I); press(S, I[:k], said[:k], l, steps, lr, save=(f"out/neurons_{out}.pt", dict(tag=tag, args=a[1:])), first="first" in a, chat="chat" in a)
