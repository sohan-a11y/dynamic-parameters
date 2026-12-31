"""The small model at home: it stays in memory, frozen. It answers with or without called neurons, and it can be prepared for pressing (everything below layer l is computed once)."""
import re, sys, unicodedata
from quest import *; from tokenizers import Tokenizer
SMALL = os.environ.get("SMALL", "unsloth/Llama-3.2-3B-Instruct")

class Net:
    def __init__(s, repo=SMALL, threads=32):
        s.S = Src(repo, threads=threads); c = s.c = s.S.cfg; s.d = c["hidden_size"]; s.nh = c["num_attention_heads"]; s.hd = c.get("head_dim") or s.d // s.nh; s.eps = c.get("rms_norm_eps", 1e-5); s.nl = c["num_hidden_layers"]; s.tok = Tokenizer.from_str(s.S.file("tokenizer.json").decode()); A = s.S.names(); s.emb = s.S.rows("model.embed_tokens.weight"); s.fn = s.S.rows("model.norm.weight")
        s.head = s.S.rows("lm_head.weight") if "lm_head.weight" in A and not c.get("tie_word_embeddings") else s.emb; s.W = [{n[len(f"model.layers.{i}."):-7]: s.S.rows(n) for n in A if n.startswith(f"model.layers.{i}.") and n.endswith("weight")} for i in range(s.nl)]
    def enc(s, t): return s.tok.encode(t, add_special_tokens=False).ids
    def cs(s, T): return rope(s.c, torch.arange(T))
    def block(s, i, x, cs, past=None, mask=None):
        W = s.W[i]; a, kv = attention(s, W, norm(x, W["input_layernorm"], s.eps), cs, past, mask); x = x + a.float(); h = norm(x, W["post_attention_layernorm"], s.eps); return x + F.linear(F.silu(F.linear(h, W["mlp.gate_proj"])) * F.linear(h, W["mlp.up_proj"]), W["mlp.down_proj"]).float(), kv
    def logits(s, x): return F.linear(norm(x, s.fn, s.eps), s.head).float()

class Desk:
    """a set of questions prepared for pressing: the stream after layer l is computed once, then only the layers above are run"""
    def __init__(s, S, items, l, most=1300):
        s.S, s.l = S, l; Q = s.Q = Quest(S, items, most=most, answers=1); X = [(S.emb[g["pre"]].float(), [S.emb[b["ids"]].to(BF) for b in g["B"]]) for g in Q.G]; s.kv = []
        for i in range(S.nl):
            Y, K = [], []
            for (xp, xs), g in zip(X, Q.G):
                xp, kv = S.block(i, xp, [c[:g["P"]] for c in Q.cs]); K.append(kv)
                if i < l: xs = [S.block(i, x.float(), Q.rope(b), past=tuple(z.expand(x.shape[0], -1, -1, -1) for z in kv), mask=b["m"])[0].to(BF) for x, b in zip(xs, g["B"])]
                Y.append((xp, xs))
            X = Y; s.kv.append(K)
        s.X = X; s.J = [(gi, bi) for gi, g in enumerate(Q.G) for bi in range(len(g["B"]))]; s.own = Q.at(X)
    def fwd(s, gi, bi, new):
        """new: the stream at the words of the names after layer l"""
        b = s.Q.G[gi]["B"][bi]; x = s.X[gi][1][bi].float().index_put((b["r"], b["c"]), new); ro = s.Q.rope(b)
        for i in range(s.l, s.S.nl): x, _ = s.S.block(i, x, ro, past=tuple(z.expand(x.shape[0], -1, -1, -1) for z in s.kv[i][gi]), mask=b["m"])
        return x
def distance(lg, ids_, lps, w):
    """how far the small model's next word is from what the big model said (its best words; all others as one bucket)"""
    lp = F.log_softmax(lg, -1).gather(1, ids_.long()); p = lps.float().exp(); rest = (1 - p.sum(1)).clamp(0, 1); q = (1 - lp.exp().sum(1)).clamp_min(1e-6); ent = -(p * lps.float()).sum(1) - torch.where(rest > 0, rest * rest.clamp_min(1e-9).log(), torch.zeros_like(rest)); return ((-(p * lp).sum(1) - rest * q.log() - ent) * w).sum()

def no_signs(S, i, p):
    """the first word of the big model may be only a sign, such as a quotation mark or a backtick; those are left out, because we want the word that comes after them. i, p: its best words and their chances at every place"""
    k = [j for j, t in enumerate(i[0].tolist()) if any(c.isalnum() for c in S.tok.decode([t]))]; lost = [j for j in range(i.shape[1]) if j not in k]; i, p = i.clone(), p.float().clone()
    if lost: q = p[0].exp(); s = 1 - q[lost].sum(); i[0] = i[0][k + lost]; p[0] = torch.cat([(q[k] / s).log(), torch.full((len(lost),), -30.0)])
    return i, p.half()
def load_said(tag, S):
    """what the big model said"""
    if os.path.exists(f"out/said_{tag}.pt"): O = torch.load(f"out/said_{tag}.pt")["out"]
    else:                                                                      # our own notes of the two big models are kept in this folder, so nobody has to read them again
        import numpy as np; z = np.load(f"notes/{tag}.npz"); e = z["places"].cumsum(); O = [dict(words=z["words"][b - n:b].tolist(), top=(torch.from_numpy(z["best"][b - n:b].copy()), torch.from_numpy(z["chance"][b - n:b].copy()))) for n, b in zip(z["places"], e)]
    for y in O:
        i, p = y["top"] = no_signs(S, *y["top"]); y["first"] = int(i[0, 0]); y["sure"] = float(p[0, 0].float().exp()); y["right"] = all(int(i[j, 0]) == w for j, w in enumerate(y["words"]))
    return O
def plain(t): return re.sub(r"[^\w ]+", " ", "".join(c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c))).replace("_", " ")
def hit(text, answers): t = " " + " ".join(plain(text).split()) + " "; return any(len(plain(a).strip()) > 1 and " " + " ".join(plain(a).split()) + " " in t for a in answers)
def places(S, text, names):
    """word numbers of a prompt that is cut at its names, and the place of the last word of each name (its last mention)"""
    o, at, pl = [], 0, {}
    for a, n in sorted((text.rfind(n), n) for n in set(names)):
        left, m = text[at:a], n
        if left.endswith(" "): left, m = left[:-1], " " + m
        o += S.enc(left) + S.enc(m); pl[n] = len(o) - 1; at = a + len(n)
    return o + S.enc(text[at:]), [pl[n] for n in names]
def talk(S, jobs, l=8, most=12, batch=64, raw=False):
    """jobs: [(word numbers, [(place, neuron) ...], [(name, neuron) ...])]. Free answers, always the most likely word; a neuron is added to the stream after layer l at its place.
    The third part is optional: when the small model itself has just written one of these names, the name calls its neuron again. raw: give back (word numbers, finished?) instead of text"""
    stop = set(S.enc("<|eot_id|>") + S.enc("<|end_of_text|>")); out = [None] * len(jobs); cs = S.cs(4096); O = sorted(range(len(jobs)), key=lambda k: len(jobs[k][0]))
    for a in range(0, len(O), batch):
        K = O[a:a + batch]; T = len(jobs[K[-1]][0]); B = len(K); pad = torch.tensor([T - len(jobs[k][0]) for k in K]); x = S.emb[torch.tensor([[0] * int(p) + jobs[k][0] for k, p in zip(K, pad)])].float(); pos = (torch.arange(T)[None] - pad[:, None]).clamp_min(0); see = torch.arange(T)[None] >= pad[:, None]; m = (torch.ones(T, T, dtype=torch.bool).tril()[None] & see[:, None, :]) | torch.eye(T, dtype=torch.bool)[None]; ro = [c[pos][:, None] for c in cs]; kv = []
        for i in range(S.nl):
            x, q = S.block(i, x, ro, mask=m[:, None]); kv.append(q)
            if i + 1 == l:
                for r, k in enumerate(K):
                    for p, v in jobs[k][1]: x[r, int(pad[r]) + p] += v
        nx = S.logits(x[:, -1:])[:, 0].argmax(-1); done = [int(t) in stop for t in nx]; txt = [[] if d else [int(t)] for t, d in zip(nx, done)]; act = list(range(B))
        for s in range(most - 1):
            keep = [j for j, r in enumerate(act) if not done[r]]
            if not keep: break
            if len(keep) < 0.6 * len(act): z = torch.tensor(keep); act = [act[j] for j in keep]; nx = nx[z]; kv = [(q[0][z], q[1][z]) for q in kv]
            R = torch.tensor(act); x = S.emb[nx[:, None]].float(); ro = [c[(T - pad[R] + s)[:, None]][:, None] for c in cs]; mk = torch.cat([see[R], torch.ones(len(act), s + 1, dtype=torch.bool)], 1)[:, None, None]
            again = [(j, v) for j, r in enumerate(act) if len(jobs[K[r]]) > 2 and jobs[K[r]][2] for m, v in jobs[K[r]][2] if S.tok.decode(txt[r]).endswith(m)]
            for i in range(S.nl):
                x, kv[i] = S.block(i, x, ro, past=kv[i], mask=mk)
                if i + 1 == l:
                    for j, v in again: x[j, 0] += v
            nx = S.logits(x)[:, 0].argmax(-1)
            for r, t in zip(act, nx.tolist()):
                if not done[r]: done[r] = t in stop; txt[r] += [] if done[r] else [t]
        for r, k in enumerate(K): out[k] = (txt[r], done[r]) if raw else S.tok.decode(txt[r]).strip()
    return out
