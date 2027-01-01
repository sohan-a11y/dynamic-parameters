"""Adds the giant's solutions of the tasks that practice could not solve to the lessons. usage: addgiant.py LESSONS EVENING"""
import sys, json, ast; from kinds import *; from teach import bare; from net import *
L, E = sys.argv[1:3]; R = json.load(open(f"out/{L}.json")); have = {r["ask"] for r in R}; G = json.load(open(f"out/{E}.json")); tok = Small.__new__(Small); from tokenizers import Tokenizer; T = Tokenizer.from_file(os.path.join(os.environ["SMALL"], "tokenizer.json")); n = {}
for r in G:
    a = r["a"] if isinstance(r["a"], dict) else ast.literal_eval(r["a"]); k = r["kind"]; n.setdefault(k, [0, 0, 0]); n[k][0] += 1; n[k][1] += r["over"]
    if not r["over"] or r["ask"] in have: continue
    try: c = bare(k, r["text"])
    except Exception: continue
    if right(k, a, c, r["ask"]): n[k][2] += 1; R.append(dict(kind=k, ask=r["ask"], share=1, good=[T.encode(c, add_special_tokens=False).ids], text=c, by="giant"))
json.dump(R, open(f"out/{L}.json", "w"), ensure_ascii=False, indent=0); print("tasks, finished, right:", n, "| lessons now", {k: sum(r["kind"] == k for r in R) for k in n})
