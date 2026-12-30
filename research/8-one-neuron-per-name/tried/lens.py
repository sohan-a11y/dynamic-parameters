"""Does the big model's state at the name already point at the answer's word? Read the state with the model's own word table."""
import sys, json; sys.path.insert(0, "/home/claude/recall")
from quest import *; from graft import L, O
tag = "M8"; J = json.load(open("/home/claude/recall/items.json")); test = J["test"]; M = Src("unsloth/Meta-Llama-3.1-8B-Instruct", threads=32); fn = M.get(["model.norm.weight"])["model.norm.weight"]; head = M.get(["lm_head.weight"])["lm_head.weight"]; tok = Tokenizer.from_file("/tmp/tok_unsloth_Meta-Llama-3.1-8B-Instruct.json"); enc = lambda t: tok.encode(t, add_special_tokens=False).ids
g = L(f"{tag}_grade"); mr = g["g"]["right"]; sr = L("S3_test_grade")["g0"]["right"]; only = [i for i in range(1000) if mr[i] and not sr[i]]; both = [i for i in range(1000) if mr[i] and sr[i]]; neither = [i for i in range(1000) if not mr[i] and not sr[i]][:200]; pos = {tuple(x): r for r, x in enumerate(g["order"])}
def firsts(it):
    s = set()
    for a in [it["obj"]] + it["ans"]:
        for b in (a, a[:1].upper() + a[1:], a.lower()):
            for c in (b, " " + b): 
                x = enc(c)
                if x and len(tok.decode([x[0]]).strip()) > 1: s.add(x[0])
    return list(s)
FT = {i: firsts(test[i]) or [enc(test[i]["obj"])[0]] for i in only + both + neither}
for k in (12, 16, 18, 20, 22, 24, 28, 32):
    H = L(f"{tag}_test_{k}"); out = []
    for nm, K in (("big only", only), ("both", both), ("neither", neither)):
        h = H[torch.tensor([pos[(i, -1)] for i in K])].float(); lg = F.linear(norm(h, fn, 1e-5), head).float(); lg = lg - (lg.mean(0) if True else 0); R = []
        for r, i in enumerate(K): f = FT[i]; best = lg[r, f].max(); R.append(int((lg[r] > best).sum()) + 1)
        R = torch.tensor(R); out.append(f"{nm}: top1 {(R<=1).float().mean():.0%} top10 {(R<=10).float().mean():.0%} top50 {(R<=50).float().mean():.0%} top200 {(R<=200).float().mean():.0%}")
    print(k, " | ".join(out), flush=True)
    if k in (20, 24):
        for i in only[:4]: h = H[pos[(i, -1)]][None].float(); lg = F.linear(norm(h, fn, 1e-5), head).float()[0]; print("    ", test[i]["q"], test[i]["obj"], "->", [tok.decode([t]) for t in lg.topk(25).indices.tolist()])
