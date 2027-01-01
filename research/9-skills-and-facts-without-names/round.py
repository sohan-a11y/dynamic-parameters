"""One round of lessons. The small model (with the parts it has so far) writes complete answers to practice problems. The giant streams past once and shows at every word what it would have written there itself.
usage: round.py out per-kind seed most [parts for the drafts] [again: same problems as in the round `again`] [kinds] [extra=facts:150]"""
from writer import *; from kinds import *; from lessons import WEAK
def ask(S, p): return S.prompt(p["q"])
if __name__ == "__main__":
    import gc; a = sys.argv + [""] * 6; keep = "keep" in a or bool(a[6]); out, n, seed, most, pt, again, KS, extra = a[1], int(a[2]), int(a[3]), int(a[4]), a[5], a[6], (a[7].split(",") if a[7] else WEAK), a[8]; S = Small(); part = which = None; t0 = time.time()
    I = json.load(open(f"out/{again}.json")) if again else [dict(kind=p["kind"], q=p["q"], first=p["first"], a=p["a"]) for k in KS for p in problems(k, n, False, seed)]
    if extra: from facts import sciq, SHORT; m = int(extra.split(":")[1]); I += [dict(kind="science", q=SHORT + "\n\n" + x["q"], first=SHORT + "\n\n", a=dict(ans=x["ans"])) for x in sciq(m)]
    P = [S.prompt(x["q"]) for x in I]; sh = [len(S.enc(PRE + x["first"])) for x in I]; assert all(p[:h] == S.enc(PRE + x["first"]) for p, h, x in zip(P, sh, I)); R0 = len(P)
    if pt: from skilltest import getpart; part, D_ = getpart(S, pt); which = [D_["kinds"].index(x["kind"]) if x["kind"] in D_["kinds"] else -1 for x in I]
    eot = S.enc("<|eot_id|>")[0]; store = f"/home/claude/skill/kv_{again or out}.bin"; S.pack(); O = [dict(prompt=p, words=[], which=(which[k] if which else -1)) for k, p in enumerate(P)]; D = drafts(S, O, most, part); S.packed = S.phead = None; td = time.time() - t0; D = [d + [eot] if e else d for d, e in D]; print(f"drafts: {sum(map(len, D))} words, {td:.0f}s", flush=True)
    if not keep: S.W = S.emb = S.head = None; gc.collect()                       # the small model is not needed while the giant reads
    room = (lambda p, d: len(p) + most + 8) if keep else (lambda p, d: len(p) + len(d) + 1); G = Giant(cap=sum(room(p, d) for p, d in zip(P, D)) + 200, store=store if keep else None, go_on=bool(again)); J, X_, copies, place = [], [], [], {}
    for p, d, h in zip(P, D, sh):
        at = G.room(room(p, d)); c = tuple(p[:h])
        if again: J.append((at, len(p) - 1, [p[-1]] + d)); continue                # the giant has read these questions before
        if c not in place: place[c] = G.room(len(c)); X_.append((place[c], 0, list(c)))
        copies.append((place[c], at, h)); J.append((at, h, p[h:] + d))
    R = G.read(J + X_, copies=copies)[:len(J)]; T = []
    for x, p, d, (at, m, w), r in zip(I, P, D, J, R):
        o = len(w) - len(d) - 1; i_, q_, own = r["i"][o:o + len(d)].clone(), r["p"][o:o + len(d)].half().clone(), r["own"][o:o + len(d)].clone(); T.append(dict(kind=x["kind"], prompt=p, words=d, top=(i_, q_), own=own))
    torch.save(dict(T=T, drafts=pt, seconds=time.time() - t0, bytes=G.S.bytes), f"out/{out}.pt"); ok = [None if x["kind"] == "science" else bool(right(x["kind"], x["a"], S.text([z for z in d if z != eot]), x["q"])) for x, d in zip(I, D)]; json.dump([dict(x, text=S.text([z for z in d if z != eot]), ok=z) for x, d, z in zip(I, D, ok)], open(f"out/{out}.json", "w"), ensure_ascii=False, indent=0, default=str)
    ag = [float((t["top"][0][:, 0] == torch.tensor(t["words"])).float().mean()) for t in T]
    print("drafts right: " + "  ".join(f"{k} {sum(bool(z) for x, z in zip(I, ok) if x['kind'] == k)}/{sum(x['kind'] == k for x in I)}" for k in dict.fromkeys(x["kind"] for x in I))); print(f"DONE {out}: {len(T)} texts, {sum(len(t['words']) for t in T)} words of lessons, the giant agrees with {sum(ag)/len(ag):.0%} of them, {time.time()-t0:.0f}s, {G.S.bytes/1e9:.0f} GB passed by", flush=True)
