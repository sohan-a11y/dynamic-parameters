"""The small model says every practice task again in other words, so that a part learns the skill and not the sentence. A simple check keeps only wordings in which all numbers, names, quoted words and table names are still there.
usage: reword.py out lessons+lessons... kinds"""
from rounds import *
HOW = ["Say the same task in everyday words, the way a friend would ask it in a chat.", "Say the same task as a short request from somebody who needs the answer right now. Use a very different sentence.", "Tell the same task as a little situation from daily life or work, and end with the question."]
ASK_R = "Here is a task:\n\n{}\n\n{} Keep all numbers, names, words in quotes and the names of tables and columns exactly as they are. Do not solve it and do not leave anything out. Write only the new text."
def keeps(a, b, kind):
    """is everything that matters still there?"""
    w = lambda p, t: re.findall(p, t); L = lambda t: [x.lower() for x in w(r"[A-Za-z_]+", t)]
    if not set(w(r"\d+", a)) <= set(w(r"\d+", b)) or not set(w(r"'([^']*)'", a)) <= set(w(r"['\"`‘“]?([^'\"`’”]*)['\"`’”]?", b)) | {x for x in w(r"'([^']*)'", a) if x in b}: return False
    if kind in ("sql", "pandas"): cols = [x for x in L(a) if x in {c for n, G, M in SHOP + SHOP2 for c in [n] + G + M}]; return set(cols) <= set(L(b))
    if kind in ("lastletters", "wordsort"): q = [x for x in L(a) if x in P1 + P2]; return [x for x in L(b) if x in P1 + P2] == q
    if kind == "swaps": n = lambda t: w(r"Ada|Ben|Cleo|Dan", t); i = a.index("Then") if "Then" in a else 0; return n(b)[-len(n(a[i:])):] == n(a[i:]) and set(x for x in L(a) if x in P1 + P2) <= set(L(b))
    return True
def tidy(t): return re.sub(r"^\s*(Here(?:'s| is)[^\n:]*:)\s*", "", t.strip().strip('"')).strip()
def fits(a, b, kind):
    """a new wording b of the task a is used only if everything is still there, nothing foreign came in, and the answer is not given away"""
    if len(b) < 15 or len(b) > 3.2 * len(a) + 120 or re.search(r"answer\s*:", b, re.I) or not keeps(a, b, kind): return False
    if kind not in ("sql", "pandas") and re.search(r"\b(table|column|spreadsheet|row)s?\b", b, re.I) and not re.search(r"\b(table|column|row)s?\b", a, re.I): return False
    return not (kind == "cron" and re.search(r"\d+ \d+ \* \*|\* \* \*", b))
if __name__ == "__main__":
    out, names, KS = sys.argv[1], sys.argv[2].split("+"), sys.argv[3].split(","); S = Small().slim(); A = {}
    for n in names:
        for r in json.load(open(f"out/{n}.json")):
            if r["kind"] in KS and (r.get("way") in ("c", "code") or "good" in r): A.setdefault((r["kind"], r["ask"]), None)
    I = list(A); t0 = time.time(); O = S.gen([S.prompt(ASK_R.format(q, h)) for k, q in I for h in HOW], most=170, temp=0.7, seed=3, batch=160, info=True); R, c = {}, {k: [0, 0] for k in KS}
    for j, (k, q) in enumerate(I):
        g = []
        for o, d in O[3 * j:3 * j + 3]:
            t = tidy(S.text(o)); ok = d and fits(q, t, k); c[k][0] += ok; c[k][1] += 1
            if ok: g.append(t)
        R[f"{k}|{q}"] = g
    json.dump(R, open(f"out/{out}.json", "w"), ensure_ascii=False, indent=0); print({k: f"{a}/{b}" for k, (a, b) in c.items()}, f"{time.time()-t0:.0f}s"); [print(k, "|", q[:120].replace("\n", "/"), "|", R[f"{k}|{q}"][0][:200].replace("\n", "/") if R[f"{k}|{q}"] else None) for k, q in I[::25]]; print("DONE")
