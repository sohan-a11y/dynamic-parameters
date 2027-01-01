"""The small model writes, the giant reads with a red pen. In one reading of the giant all drafts are checked at every word at once. Where the giant would not have written a word (its chance is below `tol`),
its own word is put there and the small model writes on from that place. After a few readings every solution is one that the giant itself could have written, although it never wrote more than a few words of it."""
import re, collections
from net import *; from giant import *
def drafts(S, O, most, part):
    """the small model writes on; with a called part, the part acts from the end of the question on"""
    if part is None:
        D = [None] * len(O); key = lambda t: (t.get("most", most), tuple(t["prompt"][:t.get("h", 0)]))           # texts with the same beginning and the same greatest length together
        for z in dict.fromkeys(map(key, O)):
            K = [k for k, t in enumerate(O) if key(t) == z]; h = len(z[1])
            for k, d in zip(K, S.gen_after(list(z[1]), [O[k]["prompt"][h:] + O[k]["words"] for k in K], most=min(z[0], most) + 2)): D[k] = d
        return D
    return S.gen([t["prompt"] + t["words"] for t in O], part, [t["which"] for t in O], most=most, batch=96, start=[len(t["prompt"]) - 1 for t in O])
def red_pen(S, G, P, readings=6, tol=0.2, most=200, exact=None, save=None, part=None, which=None, T=None, shared=None, name=None):
    """P: prompts (word numbers); most: longest solution, one number or one for each prompt. tol (one or one for each prompt): a word of the small model stays when the giant gives it at least this chance; exact: the same for words with a digit in them. Returns for every prompt: words, best words and chances of the giant at every place, finished?
    shared: how many first words of each prompt are the same as in other prompts; the giant reads them only once. part, which: called parts that help the small model with its drafts. T: go on with these texts"""
    eot = S.enc("<|eot_id|>")[0]; M = most if isinstance(most, list) else [most] * len(P); L_ = tol if isinstance(tol, list) else [tol] * len(P); digit = {}; shared = shared or [0] * len(P); log = []; J0 = []
    if T is None:
        T, place = [], {}
        for k, p in enumerate(P):
            h = shared[k]; c = tuple(p[:h])
            if h and c not in place: place[c] = G.room(h); J0.append((place[c], 0, list(c)))
            T.append(dict(prompt=list(p), words=[], top=[], n=h, at=G.room(len(p) - h + M[k] + 8) - h, begin=place.get(c, 0), h=h, over=False, changed=[], first=None, which=(which[k] if which else -1), most=M[k], tol=L_[k], readings=0))
    for r in range(readings):
        O = [t for t in T if not t["over"] and len(t["words"]) < t["most"]]
        if not O: break
        t0 = time.time(); G.buf = {}; f = f"{save}.drafts"; mark = [(len(t["prompt"]), len(t["words"])) for t in O]; old = torch.load(f, weights_only=False) if save and os.path.exists(f) else None
        if old and old["mark"] == mark: D = old["D"]                           # drafts of a broken-off run
        else:
            S.light or S.pack(); D = drafts(S, O, max(t["most"] for t in O) + 4, part)
            if save: torch.save(dict(mark=mark, D=D), f)
        if not S.light: S.packed = S.phead = None
        t1 = time.time(); J = []
        for t, (d, e) in zip(O, D): d = d + ([eot] if e else []); t["draft"] = d[:t["most"] - len(t["words"])]; J.append((t["at"], t["n"], (t["prompt"] + t["words"] + t["draft"])[t["n"]:], t["begin"], t["h"]))
        b0 = G.S.bytes; far = S.light and sum(len(j[2]) for j in J) > 12000
        if far: S.rest()
        R = G.read(J + (J0 if r == 0 else []))[:len(J)]; seen = agree = 0; G.buf = {}
        if far: S.wake()
        for t, x in zip(O, R):
            off = len(t["prompt"]) + len(t["words"]) - 1 - t["n"]; d = t["draft"]; i, p, own = x["i"][off:], x["p"][off:], x["own"][off:]; k = 0; t["readings"] += 1
            if t["first"] is None: t["first"] = (d, [round(float(z), 2) for z in own[:len(d)]], [int(z) for z in i[:len(d), 0]])
            def need(x):
                if x not in digit: digit[x] = bool(re.search(r"\d", S.tok.decode([x])))
                return max(t["tol"], exact) if exact and digit[x] else t["tol"]
            while k < len(d) and (int(i[k, 0]) == d[k] or float(own[k]) >= math.log(need(d[k]))): k += 1
            seen += min(k + 1, len(d)); agree += k; t["top"] += [(i[j].clone(), p[j].half().clone()) for j in range(min(k + 1, len(i)))][:k + (k < len(d))]
            if k == len(d): t["words"] += d; t["over"] = bool(d) and d[-1] == eot
            else: c = int(i[k, 0]); t["changed"].append((len(t["words"]) + k, d[k], c)); t["words"] += d[:k] + [c]; t["over"] = c == eot
            t["n"] = len(t["prompt"]) + len(t["words"]) - 1                    # the last word is read once more, because its answer is needed
        log.append(dict(texts=len(O), finished=sum(t["over"] for t in T), agree=agree, seen=seen, draft_s=t1 - t0, read_s=time.time() - t1, bytes=G.S.bytes - b0)); print(f"reading {r+1}: {len(O)} texts, finished {log[-1]['finished']} of {len(T)}, words kept {agree} of {seen}; drafts {t1-t0:.0f}s, reading {time.time()-t1:.0f}s, {(G.S.bytes-b0)/1e9:.0f} GB passed by", flush=True)
        if save: torch.save(dict(T=[{k: v for k, v in t.items() if k != "draft"} for t in T], log=log, used=G.used), save); os.path.exists(f) and os.remove(f)
    return T, log
