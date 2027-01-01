"""Lessons for the three letter skills, written by a program: spell the word, go step by step, join with hyphens. Both models stumble over letters, so here neither of them is the teacher.
usage: letters.py LESSONS n seed [kinds]    replaces the letter lessons in out/LESSONS.json, or makes the file"""
from rounds import *; from varied import *; from teach import process, short
def solution(k, p):
    a = re.findall(r"'([^']*)'", p["std"])
    if k == "countletter": c, w = a; n = 0; return f"Letter by letter: {', '.join(f'{x} ({(n := n + 1)})' if x == c else x for x in w)}.\n\nAnswer: {n}"
    if k == "lastletters": w = a[0].split(); return "\n".join(f"{x}: {', '.join(x)} -> {x[-1]}" for x in w) + f"\nTogether: {'-'.join(x[-1] for x in w)}\n\nAnswer: {''.join(x[-1] for x in w)}"
    n = int(re.search(r"forward by (\d)", p["std"])[1]); u = lambda c, i: chr((ord(c) - 97 + i) % 26 + 97); return "\n".join(f"{x}: {', '.join(f'{u(x, i)} {i}' for i in range(1, n + 1))} -> {u(x, n)}" for x in a[0]) + f"\nTogether: {'-'.join(u(x, n) for x in a[0])}\n\nAnswer: {''.join(u(x, n) for x in a[0])}"
if __name__ == "__main__":
    name, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = Small().slim(); K = sys.argv[4].split(",") if len(sys.argv) > 4 else ["lastletters", "countletter", "shift"]; R = [r for r in json.load(open(f"out/{name}.json")) if r["kind"] not in K] if os.path.exists(f"out/{name}.json") else []
    for k in K:
        for p in varied(k, n, seed) + [dict(p, ask=p["std"]) for p in varied(k, n // 5, seed + 1)]: t = f"In short: {short(p)}\n\n{solution(k, p)}"; assert right(k, p["a"], t, p["ask"]) and process(k, p, t + "\n"), t; R.append(dict(kind=k, ask=p["ask"], share=1, good=[S.enc(t)], text=t, by="program"))
    json.dump(R, open(f"out/{name}.json", "w"), ensure_ascii=False, indent=0); print({k: sum(r["kind"] == k for r in R) for k in dict.fromkeys(r["kind"] for r in R)}); print(R[-1]["ask"], "=>", R[-1]["text"]); print("DONE")
