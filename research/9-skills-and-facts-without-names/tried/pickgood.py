"""Which of the small model's drafts does the giant like best? Are those right? (chosen without looking at the right answers)"""
import torch, json, re, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.path.join(os.environ["SMALL"], "tokenizer.json")); D = torch.load("out/s1.pt", weights_only=False)["T"]; R = json.load(open("out/s1.json")); KS = list(dict.fromkeys(r["kind"] for r in R))
def score(t, how):
    s = [tok.decode([z], skip_special_tokens=False) for z in t["words"]]; o = t["own"].tolist(); code = "```" in "".join(s); j = max([i for i, z in enumerate(s) if "Answer" in z] or [0]); body = [x for z, x in zip(s, o) if re.search(r"[0-9]", z)]
    if how == "end": return sum(o[j:])
    if how == "mean": return sum(o) / len(o)
    if how == "low": return min(o[1:])
    if how == "mix": return sum(o[j:]) + (sum(max(x, -5) for x in body) if body else sum(o) / len(o))
if __name__ == "__main__":
  for how in ("end", "mean", "low", "mix"):
      good = {}
      for k in KS: L = sorted([(score(t, how), r["ok"]) for t, r in zip(D, R) if r["kind"] == k and t["words"][-1] == 128009], key=lambda x: -x[0]); good[k] = [ok for _, ok in L[:2]]
      print(how, "best two right:", sum(sum(v) for v in good.values()), "of", sum(len(v) for v in good.values()), {k: sum(v) for k, v in good.items()})
if __name__ == "__main__": print("all drafts right", sum(r["ok"] for r in R), "of", len(R), {k: sum(r["ok"] for r in R if r["kind"] == k) for k in KS})
