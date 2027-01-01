"""The small model with sockets for called parts. Every row of a batch can carry its own part, so many skills are pressed or tested at once.
Forms of a part: vec (a vector after each layer), post (low-rank map of the stream after a layer), lora (low-rank change of the model's own matrices), neur (new neurons beside its own)."""
import sys, os, json; HERE = os.path.dirname(os.path.abspath(__file__)); ONE = os.path.join(HERE, "..", "8-one-neuron-per-name"); sys.path.append(ONE); os.makedirs("out", exist_ok=True)
def scratch(name): """a place for big files that are deleted afterwards"""; return os.path.join(os.environ.get("SCRATCH", "out"), name)
from small import *; from calc import Pocket
PRE = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"; POST = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
class Part:
    """K parts of one form, each for the same layers. p: name -> table with K rows"""
    def __init__(s, form, K, S, layers, r=4, on=("q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"), seed=0):
        g = torch.Generator().manual_seed(seed); s.form, s.layers, s.r, s.on, s.K = form, list(layers), r, on, K; L = len(s.layers); d = S.d; s.p = {}; s.scale = [S.rms(i) for i in s.layers]; s.at = None
        if form in ("vec", "spot"): s.p["v"] = torch.zeros(K, L, d)
        if form == "post": s.p["a"] = torch.randn(K, L, r, d, generator=g) / d ** 0.5; s.p["b"] = torch.zeros(K, L, r, d)
        if form == "neur": s.p["g"] = torch.randn(K, L, r, d, generator=g) * 0.02; s.p["u"] = torch.randn(K, L, r, d, generator=g) * 0.02; s.p["n"] = torch.zeros(K, L, r, d)
        if form == "lora":
            for n in on: o, i = S.W[0][full(n)].shape; s.p[n + ".a"] = torch.randn(K, L, r, i, generator=g) / i ** 0.5; s.p[n + ".b"] = torch.zeros(K, L, r, o)
    def size(s): return sum(v[0].numel() for v in s.p.values())
    def rows(s, k):
        """the parts for a batch: k = number of the part for each row (-1: none)"""
        m = (k >= 0).float(); return {n: v[k.clamp_min(0)] * m.view(-1, *[1] * (v.dim() - 1)) for n, v in s.p.items()}
def full(n): return ("self_attn." if n in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp.") + n
class Small(Net):
    packed = None; sizes = None; on = None; light = False
    def rms(s, i):
        """the usual size of a number in the stream after layer i, measured once on a few lines of text"""
        if s.sizes is None:
            f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sizes.json")
            if not os.path.exists(f):
                t = s.enc(PRE + "A farmer has 17 sheep and buys 5 more. How many sheep are there now, and how many legs do they have together?" + POST + "There are 17 + 5 = 22 sheep. They have 22 × 4 = 88 legs."); x = s.emb[torch.tensor([t])].float(); T = len(t); o = []
                for k in range(s.nl): x = s.layer(k, x, s.cs(T), torch.ones(T, T, dtype=torch.bool).tril()[None, None]); o.append(float(x[0, 8:].pow(2).mean(-1).sqrt().median()))
                json.dump(o, open(f, "w"))
            s.sizes = json.load(open(f))
        return s.sizes[i]
    def pack(s):
        """the same weights in the order that the processor likes: writing gets twice as fast; needs 6 GB of memory"""
        f = torch.ops.mkldnn._reorder_linear_weight; s.packed = [{full(n): f(w[full(n)], 128) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")} for w in s.W]; s.phead = f(s.head, 128); return s
    def slim(s):
        """keep only the packed weights: enough for reading and writing, not for pressing; halves the memory"""
        s.packed or s.pack(); [w.pop(full(n), None) for w in s.W for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")]; s.head = None; s.light = True; return s
    def rest(s):
        """put the small model away while the giant reads a lot; wake() brings it back from the disk, one layer after the other"""
        s.packed = s.phead = None; return s
    def wake(s):
        f = torch.ops.mkldnn._reorder_linear_weight; s.packed = [{full(n): f(s.S.rows(f"model.layers.{i}.{full(n)}.weight"), 128) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")} for i in range(s.nl)]; s.phead = f(s.emb, 128); return s
    def mul(s, i, n, x):
        if s.packed is None or torch.is_grad_enabled(): return F.linear(x, s.W[i][full(n)])
        return torch.ops.mkldnn._linear_pointwise(x, s.packed[i][full(n)], None, "none", [], "")
    def logits(s, x):
        h = norm(x, s.fn, s.eps); return (F.linear(h, s.head) if s.packed is None or torch.is_grad_enabled() else torch.ops.mkldnn._linear_pointwise(h, s.phead, None, "none", [], "")).float()
    def rot(s, x, cs): c = [y.to(x.dtype) for y in cs]; h = x.shape[-1] // 2; return x * c[0] + torch.cat([-x[..., h:], x[..., :h]], -1) * c[1]
    def lin(s, i, n, x, P, j):
        y = s.mul(i, n, x)
        if P is not None and n + ".a" in P: z = torch.bmm(torch.bmm(x.float(), P[n + ".a"][:, j].transpose(1, 2)), P[n + ".b"][:, j]); y = y + (z if s.on is None else z * s.on[..., None]).to(BF)
        return y
    def layer(s, i, x, cs, mask, P=None, part=None, kv=None, at=0, past=None, give=None, on=None):
        """kv: (keys, values) buffers that already hold `at` places. Returns the stream after layer i"""
        s.on = on; W = s.W[i]; j = part.layers.index(i) if P is not None and i in part.layers else -1; Q = P if j >= 0 else None; B, T, _ = x.shape; h = norm(x, W["input_layernorm"], s.eps); f = lambda n: s.lin(i, n, h, Q, j).view(B, T, -1, s.hd).transpose(1, 2); q, k, v = s.rot(f("q_proj"), cs), s.rot(f("k_proj"), cs), f("v_proj")
        if kv is not None: kv[0][:, :, at:at + T] = k; kv[1][:, :, at:at + T] = v; k, v = kv[0][:, :, :at + T], kv[1][:, :, :at + T]
        if give is not None: give.append((k, v))
        if past is not None: k = torch.cat([past[0], k], 2); v = torch.cat([past[1], v], 2)
        r = s.nh // k.shape[1]; g = q.shape[1] // r; q = q.reshape(B, g, r * T, s.hd); m = mask.repeat(1, 1, r, 1) if r > 1 else mask; y = F.scaled_dot_product_attention(q, k, v, attn_mask=m).reshape(B, s.nh, T, s.hd).transpose(1, 2).reshape(B, T, -1); x = x + s.lin(i, "o_proj", y, Q, j).float(); h = norm(x, W["post_attention_layernorm"], s.eps)
        z = s.lin(i, "down_proj", F.silu(s.lin(i, "gate_proj", h, Q, j)) * s.lin(i, "up_proj", h, Q, j), Q, j).float()
        if Q is not None and part.form == "neur": e = h.float(); z = z + part.scale[j] * (1.0 if on is None else on[..., None]) * torch.bmm(F.silu(torch.bmm(e, Q["g"][:, j].transpose(1, 2))) * torch.bmm(e, Q["u"][:, j].transpose(1, 2)), Q["n"][:, j])
        x = x + z
        if Q is not None and part.form == "spot" and part.at is not None: e = torch.zeros(x.shape[:2]); e[torch.arange(B), part.at] = 1.0; x = x + part.scale[j] * Q["v"][:, j][:, None] * e[..., None]
        if Q is not None and part.form == "vec": x = x + part.scale[j] * Q["v"][:, j][:, None] * (1.0 if on is None else on[..., None])
        if Q is not None and part.form == "post": x = x + part.scale[j] * (1.0 if on is None else on[..., None]) * torch.bmm(torch.bmm(norm(x, torch.ones(1), s.eps).float(), Q["a"][:, j].transpose(1, 2)), Q["b"][:, j])
        return x
    def prompt(s, q, shots=()): return s.enc(PRE + "".join(a + POST + b + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" for a, b in shots) + q + POST)
    def gen(s, prompts, part=None, which=None, most=200, batch=96, room=22000, stop=None, info=None, keep_in=None, whole=False, start=None, temp=0, seed=0, adds=None, calc=False):
        """the most likely words, for many prompts at once (temp > 0: words drawn by chance). which: number of the part for each prompt.
        adds: for each prompt a list of (layer, place, vector): called neurons, added to the stream after that layer at that place"""
        dice = torch.Generator().manual_seed(seed); pick = (lambda l: l.argmax(-1)) if not temp else (lambda l: torch.multinomial(F.softmax(l / temp, -1), 1, generator=dice)[:, 0])
        END_ = set(s.enc("<|eot_id|>") + s.enc("<|end_of_text|>")); out = [None] * len(prompts); O = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))
        if keep_in and os.path.exists(keep_in):                                # what an earlier, broken-off run has already written
            for l in open(keep_in): k, t, d = json.loads(l); out[k] = (t, d)
            O = [k for k in O if out[k] is None]
        CS = s.cs(8192); t0 = time.time(); n = 0
        a = 0
        while a < len(O):
            b = 1                                                              # long prompts go in smaller batches, so that memory stays small
            while a + b < len(O) and b < batch and (b + 1) * (len(prompts[O[a + b]]) + most) <= room: b += 1
            K = O[a:a + b]; a += b; B = len(K); T = len(prompts[K[-1]]); pad = torch.tensor([T - len(prompts[k]) for k in K]); x = s.emb[torch.tensor([[0] * int(p) + prompts[k] for k, p in zip(K, pad)])].float(); pos = (torch.arange(T)[None] - pad[:, None]).clamp_min(0); see = torch.zeros(B, T + most, dtype=torch.bool); see[:, :T] = torch.arange(T)[None] >= pad[:, None]; m = ((torch.ones(T, T, dtype=torch.bool).tril()[None] & see[:, None, :T]) | torch.eye(T, dtype=torch.bool)[None])[:, None]; ro = [c[pos][:, None] for c in CS]; P = part.rows(torch.tensor([which[k] for k in K])) if part is not None else None; nk = s.c.get("num_key_value_heads", s.nh); kv = [[torch.empty(B, nk, T + most, s.hd, dtype=BF) for _ in range(2)] for _ in range(s.nl)]
            def put(i, x):
                for j, k in enumerate(K):
                    for l, p, v in (adds[k] if adds else ()):
                        if l == i: x[j, int(pad[j]) + p] += v
                return x
            if part is not None and not whole:                                 # the question is read by the frozen model alone; the part acts from the last word of the prompt on
                st_ = [start[k] if start else len(prompts[k]) - 1 for k in K]; on = torch.arange(T)[None] >= (pad + torch.tensor(st_))[:, None]      # words on which the part acts
                part.at = pad + torch.tensor(st_)
                for i in range(s.nl): x = put(i, s.layer(i, x, ro, m, P, part, kv[i], 0, on=on))
                part.at = None
            
            else:
                if part is not None: part.at = torch.full((B,), T - 1)
                for i in range(s.nl): x = put(i, s.layer(i, x, ro, m, P, part, kv[i], 0))
                if part is not None: part.at = None
            nx = pick(s.logits(x[:, -1:])[:, 0]); act = list(range(B)); pk = Pocket(s.tok, B) if calc else None; txt = [[int(t)] for t in nx]; done = [int(t) in END_ for t in nx]; at = T
            for st in range(most - 1):
                keep = [j for j, r in enumerate(act) if not done[r]]
                if not keep: break
                if len(keep) < 0.7 * len(act):
                    z = torch.tensor(keep); act = [act[j] for j in keep]; nx = nx[z]; see = see[z]
                    for q in kv: q[0] = q[0][z]; q[1] = q[1][z]
                    P = {n_: v[z] for n_, v in P.items()} if P is not None else None
                R = torch.tensor(act); see[:, at] = True; x = s.emb[nx[:, None]].float(); ro = [c[(at - pad[R])[:, None]][:, None] for c in CS]; mk = see[:, None, None, :at + 1]
                for i in range(s.nl): x = s.layer(i, x, ro, mk, P, part, kv[i], at)
                nx = pick(s.logits(x)[:, 0]); at += 1; n += len(act)
                if pk: nx = torch.tensor([t if done[r] else pk(r, t, txt[r]) for r, t in zip(act, nx.tolist())])
                for r, t in zip(act, nx.tolist()):
                    if not done[r]: txt[r].append(t); done[r] = t in END_
            for r, k in enumerate(K): out[k] = (txt[r][:-1] if done[r] else txt[r], done[r])
            if keep_in: open(keep_in, "a").write("".join(json.dumps([k, *out[k]]) + "\n" for k in K))
            if info: print(f"   {a}/{len(O)} {time.time()-t0:.0f}s, {n/(time.time()-t0):.0f} words a second", flush=True)
        return out
    def gen_after(s, head, tails, most=200, batch=128, room=22000):
        """writes on, for many texts with the same beginning; the beginning is read only once"""
        END_ = set(s.enc("<|eot_id|>") + s.enc("<|end_of_text|>")); CS = s.cs(8192); h = len(head); nk = s.c.get("num_key_value_heads", s.nh); KH = []; out = [None] * len(tails); O = sorted(range(len(tails)), key=lambda k: len(tails[k])); a = 0
        if h:
            x = s.emb[torch.tensor([head])].float(); m = torch.ones(h, h, dtype=torch.bool).tril()[None, None]
            for i in range(s.nl): g = []; x = s.layer(i, x, [c[:h][None, None] for c in CS], m, give=g); KH.append(g[0])
        while a < len(O):
            b = 1
            while a + b < len(O) and b < batch and (b + 1) * (h + len(tails[O[a + b]]) + most) <= room: b += 1
            K = O[a:a + b]; a += b; B = len(K); T = len(tails[K[-1]]); pad = torch.tensor([T - len(tails[k]) for k in K]); see = torch.zeros(B, h + T + most, dtype=torch.bool); see[:, :h] = True; see[:, h:h + T] = torch.arange(T)[None] >= pad[:, None]; kv = [[torch.empty(B, nk, h + T + most, s.hd, dtype=BF) for _ in range(2)] for _ in range(s.nl)]
            for i in range(s.nl if h else 0): kv[i][0][:, :, :h] = KH[i][0]; kv[i][1][:, :, :h] = KH[i][1]
            x = s.emb[torch.tensor([[0] * int(p) + tails[k] for k, p in zip(K, pad)])].float(); ro = [c[(h + torch.arange(T)[None] - pad[:, None]).clamp_min(0)][:, None] for c in CS]; m = torch.cat([see[:, None, :h].expand(B, T, h), (torch.ones(T, T, dtype=torch.bool).tril()[None] & see[:, None, h:h + T]) | torch.eye(T, dtype=torch.bool)[None]], 2)[:, None]
            for i in range(s.nl): x = s.layer(i, x, ro, m, None, None, kv[i], h)
            nx = s.logits(x[:, -1:])[:, 0].argmax(-1); act = list(range(B)); txt = [[int(t)] for t in nx]; done = [int(t) in END_ for t in nx]; at = h + T
            for st in range(most - 1):
                keep = [j for j, r in enumerate(act) if not done[r]]
                if not keep: break
                if len(keep) < 0.7 * len(act):
                    z = torch.tensor(keep); act = [act[j] for j in keep]; nx = nx[z]; see = see[z]
                    for q in kv: q[0] = q[0][z]; q[1] = q[1][z]
                R = torch.tensor(act); see[:, at] = True; x = s.emb[nx[:, None]].float(); ro = [c[(at - pad[R])[:, None]][:, None] for c in CS]; mk = see[:, None, None, :at + 1]
                for i in range(s.nl): x = s.layer(i, x, ro, mk, None, None, kv[i], at)
                nx = s.logits(x)[:, 0].argmax(-1); at += 1
                for r, t in zip(act, nx.tolist()):
                    if not done[r]: txt[r].append(t); done[r] = t in END_
            for r, k in enumerate(K): out[k] = (txt[r][:-1] if done[r] else txt[r], done[r])
        return out
    def text(s, ids_): return s.tok.decode(ids_).strip()
