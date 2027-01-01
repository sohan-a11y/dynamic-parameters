"""Shows drafts with the giant's corrections: word{giant's word chance}"""
import torch, json, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.path.join(os.environ["SMALL"], "tokenizer.json")); D = torch.load(f"out/{sys.argv[1]}.pt", weights_only=False)["T"]; R = json.load(open(f"out/{sys.argv[1]}.json")); K = sys.argv[2].split(","); n = int(sys.argv[3]); c = {}
for t, r in zip(D, R):
    if r["kind"] not in K: continue
    c[r["kind"]] = c.get(r["kind"], 0) + 1
    if c[r["kind"]] > n: continue
    i, p = t["top"]; s = ""
    for j, w in enumerate(t["words"]):
        s += tok.decode([w], skip_special_tokens=False)
        if int(i[j, 0]) != w and float(t["own"][j]) < -1: s += "{" + tok.decode([int(i[j, 0])], skip_special_tokens=False) + f" {float(p[j, 0].exp()):.1f}" + "}"
    print(f"## {r['kind']} | {r['q'][len(r['first']):][:230]} | right: {r['ok']}\n{s[:700]}\n")
