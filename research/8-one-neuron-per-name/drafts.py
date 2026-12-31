"""How many readings does a new question need, when nobody knows the answer beforehand? In a stream the giant gives one word per reading. But the small model can write a draft first: the giant then reads the whole draft at once,
and we see its own best word at every place. The draft is good up to the first place where the giant wants another word, and that word is known too. From there the small model writes the next draft.
For the facts that a giant knew, its own path is in our notes, so the number of readings can be counted without reading the giant again.
usage: drafts.py tag n,many,land,code [drafts per reading=1]"""
import json; from small import *; from exam_items import items, PRE, POST
a = sys.argv; tag = a[1]; I = items(*[int(z) for z in a[2].split(",")]); K = int(a[3]) if len(a) > 3 else 1; t0 = time.time(); S = Net(); said = load_said(tag, S); assert len(said) == len(I); F_ = [k for k, y in enumerate(said) if y["right"]]; G = {k: list(said[k]["words"]) for k in F_}; known = {k: 0 for k in F_}; words_at, end_at = {}, {}; log = []
def drafts(k_):
    """the small model's K drafts for each question: its K best next words, each written on to the end"""
    base = {k: S.enc(PRE + I[k]["forms"][0].replace("{}", I[k]["sub"]) + POST) + G[k][:known[k]] for k in k_}; D = {k: [] for k in k_}
    if K == 1: return {k: [(o, d)] for k, (o, d) in zip(k_, talk(S, [(base[k], []) for k in k_], most=12, raw=True))}
    J = []
    for c in range(0, len(k_), 48):
        ks = k_[c:c + 48]; T = max(len(base[k]) for k in ks); x = torch.tensor([base[k] + [0] * (T - len(base[k])) for k in ks]); h = S.emb[x].float(); m = torch.ones(T, T, dtype=torch.bool).tril()[None, None]
        for i in range(S.nl): h, _ = S.block(i, h, S.cs(T), mask=m)
        for k, t in zip(ks, S.logits(torch.stack([h[r, len(base[k]) - 1] for r, k in enumerate(ks)])).topk(K, -1)[1].tolist()): J += [(k, z) for z in t]
    stop = set(S.enc("<|eot_id|>") + S.enc("<|end_of_text|>"))
    for (k, z), (o, d) in zip(J, talk(S, [(base[k] + [z], []) for k, z in J], most=11, raw=True)): D[k].append(([], True) if z in stop else ([z] + o, d))
    return D
r = 0
while len(end_at) < len(F_) and r < 12:
    r += 1; open_ = [k for k in F_ if k not in end_at]; D = drafts(open_)
    for k in open_:
        g = G[k]; best = known[k]
        for o, d in D[k]:
            w = g[:known[k]] + o; n = 0
            while n < min(len(w), len(g)) and w[n] == g[n]: n += 1
            if n == len(g): words_at.setdefault(k, r); end_at[k] = r           # the giant has read every word of its own answer: now it also says that the answer is over
            best = max(best, min(len(g), n + 1))
        known[k] = best
        if best == len(g): words_at.setdefault(k, r)
    log.append(dict(reading=r, words=len(words_at), over=len(end_at))); print(f"{tag}, {K} draft(s): after reading {r} all words known {len(words_at)}/{len(F_)}, and confirmed as finished {len(end_at)}/{len(F_)}  {time.time()-t0:.0f}s", flush=True)
L = [len(G[k]) for k in F_]; print(f"words per answer: {sum(L)/len(L):.1f} on average, {min(L)} to {max(L)}. Readings until an answer is finished: {sum(L)/len(L)+1:.1f} on average without drafts (one per word and one for the end), {sum(end_at.values())/max(1,len(end_at)):.1f} with drafts")
json.dump(dict(tag=tag, drafts=K, facts=len(F_), log=log, words=L, words_at=[words_at.get(k) for k in F_], over_at=[end_at.get(k) for k in F_]), open(f"out/drafts_{tag}_{K}.json", "w"))
