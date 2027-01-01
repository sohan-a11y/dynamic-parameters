"""Rounds of lessons -> parts -> exam. Lessons: at every word of the small model's own drafts the giant's best words with their chances.
usage: rounds.py press out rounds form layers r epochs per lr lra [start=part to go on from] [kinds] [options: one, hard, only=N, w=decay]
       rounds.py test part n|from-to [right|wrong] [kinds] [calc]      part: name of the parts, or alone"""
from mock import *
def load(names, KS=None, only=None, hard=False):
    """names: rounds joined with +. only: at most that many texts for a kind"""
    E, kinds = [], list(KS or [])
    for name in names.split("+"):
        c = {}
        for t in torch.load(f"out/{name}.pt", weights_only=False)["T"]:
            k = t["kind"]
            if (KS and k not in KS) or k == "science" or not t["words"]: continue
            c[k] = c.get(k, 0) + 1
            if only and c[k] > only: continue
            if k not in kinds: kinds.append(k)
            i, p = t["top"]; E.append(example(t["prompt"], t["words"], kinds.index(k), None if hard else (i, p.float()), goal=i[:, 0].tolist() if hard else None))
    return E, kinds
def lessons(S, names, KS=None, hard=False, most=3, ways=None, each=2):
    """all kinds of lessons joined with +: rounds (the giant read whole drafts), worked (the giant's own finished solutions), practice (solutions on which the small model's own tries agree)"""
    from kinds import FIRST, KINDS; E, kinds = [], list(KS or []); eot = S.enc("<|eot_id|>")[0]
    RW = json.load(open(f"out/{ways}.json")) if ways else {}; dice = rnd_.Random(4)
    def add(k, prompt, words, top=None, goal=None, ask=None):
        """ask: the task itself. With other wordings at hand, `each` of them are used, at least one of them new"""
        if KS and k not in KS: return
        if k not in kinds: kinds.append(k)
        W = RW.get(f"{k}|{ask}", []) if ask else []
        if W:
            first = FIRST[KINDS[k][1]] + "\n\n"; new = dice.sample(W, min(each, len(W)))
            if len(new) == each and dice.random() < .5: new = new[:-1] + [ask]
            elif len(new) < each: new = new + [ask]
            [E.append(example(S.prompt(first + q), words, kinds.index(k), top, goal=goal)) for q in new]; return
        E.append(example(prompt, words, kinds.index(k), top, goal=goal))
    for name in names.split("+"):
        R = json.load(open(f"out/{name}.json"))
        if "good" in R[0]:                                                     # practice
            for r in R:
                if r["share"] >= .5: [add(r["kind"], S.prompt(FIRST[KINDS[r["kind"]][1]] + "\n\n" + r["ask"]), list(w) + [eot], ask=r["ask"]) for w in r["good"][:most]]
            continue
        for r, t in zip(R, torch.load(f"out/{name}.pt", weights_only=False)["T"]):
            k = r["kind"]
            if k in ("science", "trivia") or not t["words"] or ("over" in t and not t["over"] and (r.get("way") != "c" or len(t["words"]) < 40)): continue      # of an unfinished solution with steps the part that the giant has approved is used
            if "way" in r:
                if r["way"] not in ("code", "c"): continue
                n = len(t["words"]); i, p = torch.stack([z[0] for z in t["top"][:n]]), torch.stack([z[1] for z in t["top"][:n]]).float(); add(k, S.prompt(FIRST[KINDS[k][1]] + "\n\n" + r["ask"]), t["words"], None if hard else (i, p), ask=r["ask"])
            else: i, p = t["top"]; add(k, t["prompt"], t["words"], None if hard else (i, p.float()), i[:, 0].tolist() if hard else None)
    return E, kinds
def anchored(L, al):
    """softer corrections: the goal at every word lies between what the giant says and what the small model says by itself (share al), so its own way of talking stays and clear mistakes still change"""
    S, E = L.S, L.E; t0 = time.time(); S.pack(); C = Part("vec", 1, S, [S.nl - 1]); C.p["v"] = torch.zeros(1, 1, S.d)
    for g in cut(range(len(E)), lambda k: len(E[k]["words"]), 2500):
        lp = L.logp(g); a = 0
        for k in g:
            e = E[k]; n = len(e["words"]); l = lp[a:a + n]; a += n; i, p = e["top"]; i = i[:n].long(); p = p[:n].float(); q = l.gather(1, i); rs, rt = (1 - q.exp().sum(1)).clamp_min(1e-7).log(), (1 - p.exp().sum(1)).clamp_min(1e-7).log(); z = torch.cat([al * q + (1 - al) * p, (al * rs + (1 - al) * rt)[:, None]], 1); e["top"] = (i.int(), z.log_softmax(1)[:, :-1])
    S.packed = S.phead = None; print(f"  goals between both models made, {time.time()-t0:.0f}s", flush=True)
def getpart(S, name):
    D = torch.load(f"out/part_{name}.pt", weights_only=False); P = Part(D["form"], 1 if D["one"] else len(D["kinds"]), S, D["layers"], D["r"]); P.p = {n: v.float() for n, v in D["p"].items()}; return P, D
def press(S, out, names, form, lay, r, ep, per, lr, lra, start="", KS=None, opt=()):
    x, y, *z = map(int, lay.split("-")); layers = range(x, y + 1, z[0] if z else 1); o = dict(q.split("=") if "=" in q else (q, "1") for q in opt); E, KS = load(names, KS, int(o["only"]), "hard" in o) if "only" in o else lessons(S, names, KS, "hard" in o, int(o.get("most", 3)), o.get("ways"), int(o.get("each", 2))); one = "one" in o
    if one: [e.__setitem__("which", 0) for e in E]
    K = 1 if one else len(KS); part = Part(form, K, S, layers, int(r))
    if start:                                                                  # go on from parts that are there already
        P, D = getpart(S, start)
        for j, k in enumerate(KS):
            if k in D["kinds"]: [part.p[m].__setitem__(j, P.p[m][D["kinds"].index(k)]) for m in part.p]
    steps = max(1, round(float(ep) * len(E) / K / int(per))); print(f"{out}: {form}, layers {lay}, r {r}: {part.size()/1e3:.0f} thousand numbers for a skill; {len(E)} texts, {sum(len(e['words']) for e in E)} words, {len(KS)} skills, {steps} steps", flush=True); t0 = time.time()
    if "cut" in o: E = [dict(e, w=[1.0 if j < int(o["cut"]) else 0.0 for j in range(len(e["words"]))]) for e in E]
    L = Lessons(S, E, x); "anchor" in o and anchored(L, float(o["anchor"])); H = learn(L, part, steps, int(per), float(lr), float(lra), decay=float(o.get("w", 0)), info=4); del L; gc.collect(); torch.save(dict(p={n_: v.half() for n_, v in part.p.items()}, form=form, layers=part.layers, r=int(r), kinds=KS, hist=H, one=one, whole=False, seconds=time.time() - t0, args=[names, form, lay, r, ep, per, lr, lra, start, *opt]), f"out/part_{out}.pt"); print(f"PRESSED {out} {time.time()-t0:.0f}s, left to learn {sum(H[:4])/len(H[:4]):.3f} -> {sum(H[-4:])/len(H[-4:]):.3f}", flush=True); return part, KS
def test(S, X, T, part, KS, mode, tag, one=False, calc=False):
    t0 = time.time(); n = len(KS); f = lambda k: 0 if one else (KS.index(k) + (n // 2 + 1 if mode == "wrong" else 0)) % n if k in KS else -1; O = X.run(part, [f(p["kind"]) for p in T] if part else None, most=200, calc=calc); ok = X.mark(O); json.dump([dict(kind=p["kind"], q=p["q"], ask=p["ask"], text=S.text(w), ok=z, done=d, n=len(w)) for p, (w, d), z in zip(T, O, ok)], open(f"out/e_{tag}.json", "w"), ensure_ascii=False, indent=0); Z = list(dict.fromkeys(p["kind"] for p in T)); print(f"RESULT {tag} | {X.table(ok, Z)} | ALL {sum(ok)} of {len(ok)} | {time.time()-t0:.0f}s, words {sum(len(w) for w, _ in O)/len(O):.0f}, finished {sum(d for _, d in O)}", flush=True); return ok
if __name__ == "__main__":
    a = sys.argv + [""] * 6; S = Small()
    if a[1] == "press": press(S, *a[2:11], start=a[11], KS=a[12].split(",") if a[12] else None, opt=[q for q in a[13:] if q])
    if a[1] == "test":
        name, n, mode = a[2], a[3], a[4] or "right"; lo, hi = (map(int, n.split("-")) if "-" in n else (0, int(n))); part = D = None; one = False
        if name != "alone": part, D = getpart(S, name); one = D["one"]
        KS = a[5].split(",") if a[5] else (list(KINDS) if name == "alone" and mode == "all" else D["kinds"] if D else WEAK); T = [p for k in KS for p in problems(k, hi, True)[lo:]]; X = Mock(S, T, f"exam{len(KS)}x{n}x{KS[0]}"); calc = "calc" in a; test(S, X, T, part, D["kinds"] if D else KS, mode, f"{name}_{mode}_{n}" + ("_calc" if calc else ""), one, calc)
