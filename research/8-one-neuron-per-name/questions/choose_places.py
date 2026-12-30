"""Places whose country the small model does not know (asked in the standard wording), for the two-step test. The big model plays no part in this choice."""
import sys, json, collections, random; sys.path.insert(0, "/home/claude/press")
from small import *; from exam_items import *
t0 = time.time(); by = table(); cap = {s: x for (s, p), x in by.items() if p == "capital"}; used = {x["sub"] for x in items(300, 30, 0)}
A = [(x, cap[x["obj_id"]]) for (s, p), x in by.items() if p == "country" and x["obj_id"] in cap and x["subj"] not in used and x["question"].count(x["subj"]) == 1 and x["obj"] not in x["subj"]]; random.Random(7).shuffle(A); per = collections.Counter(); C = []
for x, c in A:
    if per[x["obj"]] < 6 and x["subj"] not in {y["subj"] for y, _ in C}: per[x["obj"]] += 1; C.append((x, c))
C = C[:200]; S = Net("/home/claude/hf/L3"); T = talk(S, [(S.enc(PRE + x["question"] + POST), []) for x, _ in C], most=8); print("asked", len(C), f"{time.time()-t0:.0f}s"); k2 = collections.Counter(); out = []
print("small model right:", sum(hit(t, x["ans"]) for t, (x, _) in zip(T, C)))
for t, (x, c) in zip(T, C):
    if hit(t, x["ans"]) or k2[x["obj"]] >= 2 or len(out) >= 50: continue
    k2[x["obj"]] += 1; out.append(dict(subj=x["subj"], question=x["question"], obj=x["obj"], ans=x["ans"], pop=int(x["s_pop"]), capital=c["ans"], cap=c["obj"], small=t))
json.dump(out, open("/home/claude/press/land.json", "w"), ensure_ascii=False, indent=0); print("kept", len(out), f"{time.time()-t0:.0f}s"); print([(o["subj"], o["obj"], o["small"]) for o in out[:12]])
