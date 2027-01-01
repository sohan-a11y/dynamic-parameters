"""Practice in everyday words. The small model with its part solves each task in the standard form; a program checks the answer; the right solution becomes the lesson for the same task in everyday words. The part learns to say the task in short first and then to solve it.
For letters the way of solving is ours (spell the word, go step by step, join with hyphens): the small model follows one example, a program checks. Code is solved directly in everyday words, several tries, and kept without any frame.
usage: teach.py OUT part n seed [kinds]"""
from rounds import *; from varied import *
SHOWN = {"countletter": ("How many times does the letter 'r' occur in 'raspberry'?", "Letter by letter: r (1), a, s, p, b, e, r (2), r (3), y.\n\nAnswer: 3", "Write the word letter by letter. After each letter that is asked for, write in brackets how many of them there are so far. Use exactly the form of the example."),
         "lastletters": ("Take the last letter of each word in 'lamp corner music' and join them.", "lamp: l, a, m, p -> p\ncorner: c, o, r, n, e, r -> r\nmusic: m, u, s, i, c -> c\nTogether: p-r-c\n\nAnswer: prc", "Spell every word in its own line and write its last letter behind an arrow. Use exactly the form of the example."),
         "shift": ("Move every letter of 'cozy' forward by 3 places in the alphabet (z is followed by a).", "c: d 1, e 2, f 3 -> f\no: p 1, q 2, r 3 -> r\nz: a 1, b 2, c 3 -> c\ny: z 1, a 2, b 3 -> b\nTogether: f-r-c-b\n\nAnswer: frcb", "Give every letter its own line. Count forward letter by letter and write the last one behind an arrow. Use exactly the form of the example.")}
def process(k, p, t):
    """is the way right, and not only the answer?"""
    if k == "countletter": w, c = re.search(r"'(.)' occur in '(\w+)'", p["std"]).group(2, 1); m = re.search(r"Letter by letter: (.*?)\.?\n", t); z = [x.strip() for x in m[1].split(",")] if m else []; n = 0; g = [f"{x} ({(n := n + 1)})" if x == c else x for x in w]; return z == g
    if k == "lastletters": w = re.search(r"'([^']*)'", p["std"])[1].split(); L = [l for l in t.split("\n") if "->" in l]; return L == [f"{x}: {', '.join(x)} -> {x[-1]}" for x in w] and f"Together: {'-'.join(x[-1] for x in w)}\n" in t
    if k == "shift": w, n = re.search(r"'(\w+)' forward by (\d)", p["std"]).group(1, 2); n = int(n); u = lambda c, i: chr((ord(c) - 97 + i) % 26 + 97); L = [l for l in t.split("\n") if "->" in l]; return L == [f"{x}: {', '.join(f'{u(x, i)} {i}' for i in range(1, n + 1))} -> {u(x, n)}" for x in w] and f"Together: {'-'.join(u(x, n) for x in w)}\n" in t
    return True
def bare(k, x):
    """only the code, without frame, quotes or call"""
    c = codeof(x).strip()
    if k == "sql": return c.rstrip(";").split(";")[0].strip() + ";"
    if k == "regex": c = c.split("\n")[-1].strip(); m = re.findall(r"""r?(['"])(.*)\1""", c); return m[0][1] if m else c.strip("`/ ")
    if k == "cron": return " ".join([y for y in c.replace("`", "").split("\n") if y.strip() and not y.strip().startswith("#")][0].split()[:5])
    if k == "strftime": m = re.findall(r"""(['"])(.*?%.*?)\1(?!\w)""", c); return max((y[1] for y in m), key=len) if m else c.strip("`'\" ")
    return KN.last(c).strip()
def short(p): return p["std"].replace(" Give a whole number or a fraction in lowest terms.", "").replace(" Give the number of degrees.", "")
if __name__ == "__main__":
    out, name, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); KS = sys.argv[5].split(",") if len(sys.argv) > 5 else SKILLS; S = Small(); part, D = getpart(S, name); S.slim(); t0 = time.time(); R = []; say = lambda w: S.enc(w); C = {k: [0, 0] for k in KS}
    A = [dict(p) for k in KS if k in STEP for p in varied(k, n, seed)]; A += [dict(p, ask=p["std"], q=p["first"] + p["std"], a=own(p)) for k in KS if k in STEP and k != "swaps" for p in varied(k, max(4, n // 5), seed + 1)]      # a few tasks already come in the standard form
    todo = list(range(len(A)))
    for z in range(4):
        G = [i for i in todo if A[i]["kind"] not in SHOWN]; H = [i for i in todo if A[i]["kind"] in SHOWN]; left = []
        o1 = S.gen([S.prompt(A[i]["first"] + A[i]["std"]) for i in G], part, [D["kinds"].index(A[i]["kind"]) for i in G], most=220, temp=0.7 if z else 0, seed=z, batch=128, calc=True) if G else []
        o2 = S.gen([S.enc(PRE + SHOWN[A[i]["kind"]][2] + "\n\n" + SHOWN[A[i]["kind"]][0] + POST + SHOWN[A[i]["kind"]][1] + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + A[i]["std"] + POST) for i in H], most=220, temp=0.7 if z else 0, seed=z, batch=128) if H else []
        for i, (w, d) in list(zip(G, o1)) + list(zip(H, o2)):
            p = A[i]; k = p["kind"]; t = S.text(w).strip(); C[k][0] += z == 0
            if not d or not right(k, own(p), t, p["std"]) or not process(k, p, t + "\n"): left.append(i); continue
            C[k][1] += z == 0
            if k == "swaps" and p["a"].get("who"): t = re.sub(r"Answer:.*$", "Answer: " + p["a"]["who"], t, flags=re.S)
            if k == "roman": m = re.findall(r"= ([IVXLCDM]+)\.?", t); t = re.sub(r"\n+Answer:", f"\nTogether: {'-'.join(m)}\n\nAnswer:", t) if "".join(m) == p["a"]["text"] else t
            if k != "swaps": t = f"In short: {short(p)}\n\n{t}"
            if right(k, p["a"], t, p["ask"]): R.append(dict(kind=k, ask=p["ask"], share=1, good=[say(t)], text=t))
        todo = left; print(f"  steps, try {z + 1}: {len(R)} solutions, {len(todo)} tasks left, {time.time()-t0:.0f}s", flush=True)
    B = [dict(p) for k in KS if k in CODE_ for p in varied(k, round(n * 1.4), seed) + [dict(x, std=None) for x in problems(k, max(6, n // 3), False, seed)]]; best = {}
    for z in range(4):
        J = [i for i in range(len(B)) if i not in best]; 
        if not J: break
        for i, (w, d) in zip(J, S.gen([S.prompt(B[i]["q"]) for i in J], part, [D["kinds"].index(B[i]["kind"]) for i in J], most=110, temp=0.7 if z else 0, seed=z, batch=128)):
            p = B[i]; k = p["kind"]; C[k][0] += z == 0
            try: c = bare(k, S.text(w))
            except Exception: continue
            if d and c and right(k, p["a"], c, p["ask"]): best[i] = c; C[k][1] += z == 0
        print(f"  code, try {z + 1}: {len(best)} of {len(B)} solved, {time.time()-t0:.0f}s", flush=True)
    R += [dict(kind=B[i]["kind"], ask=B[i]["ask"], share=1, good=[say(c)], text=c) for i, c in best.items()]; json.dump(R, open(f"out/{out}.json", "w"), ensure_ascii=False, indent=0)
    for k in KS: r = [x for x in R if x["kind"] == k]; print(f"{k:13s} right at the first try {C[k][1]} of {C[k][0]}; lessons {len(r)}, words {sum(len(x['good'][0]) for x in r) / max(1, len(r)):.0f} | {r[0]['ask'][:100] if r else ''} => {r[0]['text'][:260] if r else ''!r}".replace("\n", " / "))
    print(f"DONE {time.time()-t0:.0f}s")
