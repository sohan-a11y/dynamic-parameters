"""The second look before a neuron is called: do the words that matter also agree? 'What is a female gerbil called?' must not call the neuron of 'What is a female skunk called?'.
Every word of the stored question looks for its most alike word in the new question (by the small model's own word table); rare words count more. The weights of the two likenesses are learned on questions that are not in the bank."""
import torch, torch.nn.functional as F, json, sys, math, re, glob, collections
sys.argv = ["x"] + sys.argv[1:]
from facts2 import trivia, sciq
from safetensors import safe_open
from tokenizers import Tokenizer
H = "/home/claude/hf/L3"; tok = Tokenizer.from_file(f"{H}/tokenizer.json"); M = json.load(open("out/facts_trivia.json")); W = [json.loads(l) for l in open("data/trivia_ways.jsonl")]; n = len(M); have = {x["q"] for x in M}; more = [x["q"] for x in trivia(5000) + sciq(600) if x["q"] not in have]; Q = [x["q"] for x in M] + more
f = [p for p in glob.glob(f"{H}/*.safetensors") if "model.embed_tokens.weight" in safe_open(p, "pt").keys()][0]; EMB = safe_open(f, "pt").get_slice("model.embed_tokens.weight")
def ids(q): return tok.encode(" " + q.strip().rstrip("?").strip().lower(), add_special_tokens=False).ids
T = [ids(q) for q in Q]; WT = [[ids(x) for x in w] for w in W]; V = sorted({t for z in T for t in z} | {t for w in WT for z in w for t in z}); E = {t: F.normalize(EMB[t:t + 1].float()[0], dim=0) for t in V}; df = collections.Counter(t for z in T for t in set(z)); idf = {t: math.log(len(T) / (1 + df.get(t, 0))) for t in V}
def words_agree(stored, new):
    a = torch.stack([E[t] for t in stored]); b = torch.stack([E[t] for t in new]); s = (a @ b.T).max(1)[0]; w = torch.tensor([max(.05, idf[t]) ** 2 for t in stored]); u = (a @ b.T).max(0)[0]; w2 = torch.tensor([max(.05, idf[t]) ** 2 for t in new]); return float((s * w).sum() / w.sum()), float((u * w2).sum() / w2.sum()), float((s * (w / w.max())).add(1 - w / w.max()).min())
if __name__ == "__main__":
    from keytest import white, key, A, B, L, C, bank, new, gen
    off = [k for k in range(n) if k not in bank]; KA = key(A); KB = [key(b) for b in B]
    def feats(k, qk, ids_): a, b, c = words_agree(T[k], ids_); return [float(KA[k] @ qk), a, b, c]
    X, y = [], []                                                              # learning: the questions that are not in the bank
    for k in off:
        for j in range(3): X.append(feats(k, KB[j][k], WT[k][j])); y.append(1)
        s = KA[off + gen] @ KA[k]; z = s.argsort(descending=True)[1:5].tolist()
        for i in z: g = (off + gen)[i]; X.append(feats(k, KA[g], T[g])); y.append(0)
    X, y = torch.tensor(X), torch.tensor(y).float(); mu, sd = X.mean(0), X.std(0); w = torch.zeros(5, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=200)
    with torch.enable_grad():
        def cl(): opt.zero_grad(); l = F.binary_cross_entropy_with_logits(((X - mu) / sd) @ w[:4] + w[4], y) + 1e-3 * (w ** 2).sum(); l.backward(); return l
        opt.step(cl)
    w = w.detach(); sc = lambda x: torch.sigmoid(((torch.tensor(x) - mu) / sd) @ w[:4] + w[4]); print("weights: meaning, words of the stored question, words of the new one, the worst missing word:", [round(float(v), 2) for v in w])
    def call(qk, ids_, top=5): s = KA[bank] @ qk; c = s.topk(top)[1].tolist(); p = [float(sc(feats(bank[j], qk, ids_))) for j in c]; j = max(range(top), key=lambda i: p[i]); return bank[c[j]], p[j]
    P = [(k, j) for k in bank for i, j in ((0, 0), (1, 2)) if k in C and C[k][i]]; r = [call(KB[j][k], WT[k][j]) for k, j in P]; ev = [(k, call(KB[1][k], WT[k][1])) for k in bank]; neg = [(i, call(KA[i], T[i])) for i in new + off]
    for th in (.3, .4, .5, .6, .7, .8): print(f"from {th}: checked new wordings called right {sum(a == k and p >= th for (k, _), (a, p) in zip(P, r))/len(P):.1%}, wrong {sum(a != k and p >= th for (k, _), (a, p) in zip(P, r))/len(P):.1%} | everyday wordings right {sum(a == k and p >= th for k, (a, p) in ev)/len(ev):.1%} | other questions that call something {sum(p >= th for _, (_, p) in neg)/len(neg):.1%} of {len(neg)}")
    for i, (a, p) in sorted(neg, key=lambda z: -z[1][1])[:10]: print(f"  {p:.2f} | {Q[i][:90]} | calls: {Q[a][:90]}")
