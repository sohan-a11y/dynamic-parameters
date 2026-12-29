"""Replays the recorded answers of 40 open models through the site's own agreement rule. Needs only Python.

    python bench/score.py            the tables in the README
    python bench/score.py --models   how many of the 39 facts each model knew
"""
import collections, json, sys, unicodedata
from pathlib import Path
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent / "app"))
from agree import agreed, family, unknown

Q = json.load(open(HERE / "questions.json", encoding="utf-8")); M = json.load(open(HERE / "answers.json", encoding="utf-8"))
plain = lambda t: "".join(c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c))
right = lambda text, q: any(plain(k) in plain(text) for k in q["accept"])
for m in M: m["family"], m["knows"] = family(m), sum(right(a, q) for a, q in zip(m["answers"], Q))
BASE = next(m for m in M if m["id"] == "base"); LARGE = {"openai-gpt-oss-20b", "zai-org-glm-4-7-flash", "qwen-qwen3-6-35b-a3b"}       # tried later, one by one
FIRST = sorted((m for m in M if m is not BASE and m["id"] not in LARGE), key=lambda m: -m["knows"])

def team(size, per_family=2):
    """the models that know most; the first six are asked smallest file first, as on the site"""
    n, t = collections.Counter(), []
    for m in FIRST:
        if n[m["family"]] < per_family and len(t) < size: t.append(m); n[m["family"]] += 1
    return sorted(t[:6], key=lambda m: m["gb"]) + t[6:]
def replay(models):
    c, asked = collections.Counter(), 0
    for i, q in enumerate(Q):
        votes, win = [], None
        for m in models:
            votes.append({"text": m["answers"][i], "family": m["family"]})
            if len(votes) >= 3 and (win := agreed(votes, q["question"])): break
        asked += len(votes); c["open" if not win else "right" if any(right(v["text"], q) for v in win) else "wrong"] += 1
    return c, asked / len(Q)

if "--models" in sys.argv:
    for m in sorted(M, key=lambda m: -m["knows"]): print(f"{m['knows']:2d} of {len(Q)}  {m['gb']:5.1f} GB  {m['name']}")
else:
    print(f"{len(M) - 1} models, {len(Q)} questions. The fixed 4B model alone: {BASE['knows']} right.\n")
    print("models it may ask                right  wrong  no agreement  asked on average")
    for label, t in (("6", team(6)), ("10", team(10)), ("17", team(17)), ("20, no limit per family", team(20, 99)), ("all 37, no limit per family", team(37, 99)), ("6 without files over 6 GB", None)):
        if t is None:
            keep = FIRST; FIRST = [m for m in keep if m["gb"] <= 6]; t = team(6); FIRST = keep
        c, asked = replay(t); print(f"{label:32s} {c['right']:5d} {c['wrong']:6d} {c['open']:13d} {asked:17.1f}")
    known = [sum(right(m["answers"][i], q) for m in M if m is not BASE) for i, q in enumerate(Q)]
    print(f"\nFacts that at most one of the {len(M) - 1} models knew: {sum(k <= 1 for k in known)} of {len(Q)}")
