"""A question in everyday words is first put into the short standard form of its kind by the small model itself; then the called part answers that.
usage: plainly.py OUT.json SET.json [SET.json ...] [BANK=folder]"""
import random
from ask import *
from kinds import problems
def examples(k, n=4):
    """n practice tasks of this kind without the instruction: this is the short standard form"""
    P = problems(k, 12, False); o = []
    for p in P:
        if all(abs(len(p["ask"]) - len(x)) > 0 and p["ask"][:14] != x[:14] for x in o): o.append(p["ask"].strip())
        if len(o) == n: break
    for p in P:
        if len(o) < n and p["ask"].strip() not in o: o.append(p["ask"].strip())
    return o[:n]
def order(k, q):
    e = "\n".join(f"{i}. {x}" for i, x in enumerate(examples(k), 1))
    return f"These tasks are all written in a short standard form:\n\n{e}\n\nWrite the following task in the same short standard form. Keep its own numbers, names and words, change nothing in its meaning, and do not solve it. Reply with only the rewritten task.\n\nTask: {q}"
def plainly(S, K, Q, most=130): return [clean(S.text(o), q) for (o, _), q in zip(S.gen([S.prompt(order(k, q)) for k, q in zip(K, Q)], most=most), Q)]
def clean(t, q):
    t = t.strip(); t = re.sub(r"^\s*(?:\d+\.\s+|Task:\s*|Rewritten task:\s*)", "", t).strip().strip('"'); return t if len(t) > 8 else q
def kept(q, t):
    """all numbers of the question are still there"""
    f = lambda x: set(re.findall(r"\d+", x)); return f(q) <= f(t)
if __name__ == "__main__":
    import free_exam as F; out, files, bank = sys.argv[1], [a for a in sys.argv[2:] if a.endswith(".json")], ([a[5:] for a in sys.argv[2:] if a.startswith("BANK=")] + ["bank"])[0]
    I = F.sets(files); Q = [q for _, _, q, _ in I]; S = Small().slim(); B = Bank(S, bank); C = B.call(Q); t0 = time.time(); W = [i for i, c in enumerate(C) if c and c[0] == "skill"]; T = list(Q)
    for i, t in zip(W, plainly(S, [C[i][1] for i in W], [Q[i] for i in W])): T[i] = t
    print(f"{len(W)} questions rewritten, {time.time()-t0:.0f}s"); F1 = [FIRST[KINDS[c[1] if c and c[0] == "skill" else k][1]] + "\n\n" for (_, k, _, _), c in zip(I, C)]; A = B.say(T, C, F1); O = [dict(set=n, kind=k, q=q, called=c, plain=t, answer=a, right=bool(F.good(s, a, t))) for (n, k, q, s), c, t, a in zip(I, C, T, A)]; json.dump(O, open(out, "w"), ensure_ascii=False, indent=0)
    for o in O: print("right" if o["right"] else "     ", o["kind"], "|", o["q"][:90], "->", o["plain"][:150].replace("\n", "/"), "->", (F.K.codeof(o["answer"]) if KINDS[o["kind"]][1] == "code" else F.K.final(o["answer"]))[:80].replace("\n", "/"))
    for n in dict.fromkeys(i[0] for i in I): r = [o for o in O if o["set"] == n]; print(f"{n}: {sum(o['right'] for o in r)} of {len(r)}", {k: sum(o["right"] for o in r if o["kind"] == k) for k in dict.fromkeys(o["kind"] for o in r)})
    print("DONE")
