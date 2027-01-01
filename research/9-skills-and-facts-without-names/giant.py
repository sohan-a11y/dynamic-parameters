"""A normal giant that writes while it streams past. Its 4-bit version (40 GB for 70 billion parameters) is read from Hugging Face piece by piece; a piece is used for all texts at once and then dropped.
What it has already read of a text (its keys and values) is kept in a scratch file, so a further reading only works on the new words."""
import sys, os, ctypes, json; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "8-one-neuron-per-name"))
import numpy as np
from weights import *; from tokenizers import Tokenizer
SO_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dec4.so")
try:                                                                           # the fast unpacker of 4-bit weights is built once. Only the giant needs it, not ask.py
    if not os.path.exists(SO_): import subprocess; subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", SO_, SO_[:-3] + ".cpp"], check=True, capture_output=True)
    D4 = ctypes.CDLL(SO_)
except Exception: D4 = None
PK = np.array([0, 2, 4, 6, 1, 3, 5, 7], np.uint8); ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
MATS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
class Giant:
    def __init__(s, repo="casperhansen/llama-3.3-70b-instruct-awq", cap=30000, store="out/kv.bin", look=3, threads=64, go_on=False):
        s.S = Src(repo, threads=threads); c = s.c = s.S.cfg; s.d = c["hidden_size"]; s.nh = c["num_attention_heads"]; s.nk = c["num_key_value_heads"]; s.hd = c.get("head_dim") or s.d // s.nh; s.eps = c["rms_norm_eps"]; s.nl = c["num_hidden_layers"]; s.ff = c["intermediate_size"]; s.look = look; s.tok = Tokenizer.from_str(s.S.file("tokenizer.json").decode()); s.names = set(s.S.names()); s.cap = cap; s.used = 0
        s.kv = np.memmap(store, np.int16, "r+" if go_on else "w+", shape=(s.nl, cap, 2, s.nk * s.hd)) if store else [np.zeros((cap, 2, s.nk * s.hd), np.int16)] * s.nl; s.buf = {}      # store=None: everything is read only once, so nothing has to be kept
    def raw(s, L):
        """the bytes of several tables at once"""
        J, out = [], {}
        for n in L:
            f, m, o = s.S.at(n); a, b = m["data_offsets"]; z = out[n] = np.empty(b - a, np.uint8); J += [(f, o + x, o + min(x + (4 << 20), b), z, x - a) for x in range(a, b, 4 << 20)]
        def job(j): f, a, b, z, x = j; z[x:x + b - a] = np.frombuffer(s.S.rng(f, a, b), np.uint8)
        list(s.S.pool.map(job, J)); s.S.bytes += sum(len(z) for z in out.values()); return out
    def layer(s, i): p = f"model.layers.{i}."; return s.raw([p + m + t for m in MATS for t in (".qweight", ".qzeros", ".scales")] + [p + "input_layernorm.weight", p + "post_attention_layernorm.weight"])
    def mat(s, R, i, m):
        """one table of weights, unpacked: [in, out]"""
        n = f"model.layers.{i}.{m}"; I, O = s.S.shape(n + ".qweight"); O *= 8
        if m not in s.buf: s.buf[m] = torch.empty(I, O, dtype=torch.int16)
        g = I // s.S.shape(n + ".scales")[0]; D4.dec4(ptr(R[n + ".qweight"]), ptr(R[n + ".qzeros"]), ptr(R[n + ".scales"]), I, O, g, ptr(PK), ctypes.c_void_p(s.buf[m].data_ptr())); return s.buf[m].view(BF)
    def vecw(s, R, n): t = s.S.at(n)[1]["dtype"]; return torch.from_numpy(R[n].copy()).view(DT[t][0]).to(BF)
    def room(s, n):
        """a place in the scratch file for a text of at most n words"""
        a = s.used; s.used += n; assert s.used <= s.cap, "scratch file too small"; return a
    def read(s, J, top=48, info=True, chunk=6000, copies=()):
        """J: [(place in the scratch file, words already read, numbers of the new words[, place of a shared beginning, its length])]. copies: (from, to, words): a beginning that many texts share is read once and copied.
        With a shared beginning of h words, word n >= h of the text lies at place + n and the words below h are looked up in the beginning. Returns for every new word the giant's best next words and their chances"""
        H_ = [(j[3], j[4]) if len(j) > 3 else (0, 0) for j in J]; J = [tuple(j[:3]) for j in J]
        t0 = time.time(); ids_ = torch.tensor([t for _, _, w in J for t in w]); N = len(ids_); big = N > 14000; chunk = 1500 if big else chunk; look = 1 if big else s.look; u_, inv = ids_.unique(return_inverse=True)
        with ThreadPoolExecutor(32) as p: X = torch.cat(list(p.map(lambda k: s.S.row("model.embed_tokens.weight", k), u_.tolist())))[inv].float()
        pos = torch.cat([torch.arange(n, n + len(w)) for _, n, w in J]); cs = rope(s.c, pos); cs = [c[:, None].to(BF) for c in cs]; rot_ = lambda x: x * cs[0] + torch.cat([-x[..., s.hd // 2:], x[..., :s.hd // 2]], -1) * cs[1]; st = [0]
        for _, _, w in J: st.append(st[-1] + len(w))
        G, O = [[]], sorted(range(len(J)), key=lambda k: J[k][1] + len(J[k][2]))
        for k in O:
            if G[-1] and (len(G[-1]) + 1) * (J[k][1] + len(J[k][2])) > 5000: G.append([])
            G[-1].append(k)
        r = s.nh // s.nk; MK = []
        for g in G:
            T = max(J[k][1] + len(J[k][2]) for k in g); M = max(len(J[k][2]) for k in g); m = torch.zeros(len(g), 1, M, T, dtype=torch.bool)
            for b, k in enumerate(g): _, n, w = J[k]; m[b, 0, :len(w), :n + len(w)] = torch.ones(len(w), n + len(w), dtype=torch.bool).tril(n); m[b, 0, len(w):, 0] = True
            MK.append((T, M, m.repeat(1, 1, r, 1)))
        fut = {}; pre = ThreadPoolExecutor(look); s.wait = 0; tm = dict(dec=0, att=0, ffn=0)
        for i in range(s.nl):
            for z in range(i, min(s.nl, i + look + 1)):
                if z not in fut: fut[z] = pre.submit(s.layer, z)
            t = time.time(); R = fut.pop(i).result(); s.wait += time.time() - t; p = f"model.layers.{i}."; t = time.time(); h = norm(X, s.vecw(R, p + "input_layernorm.weight"), s.eps)
            q = torch.empty(N, s.nh, s.hd, dtype=BF); w_ = s.mat(R, i, MATS[0])
            for a in range(0, N, 4000): e = slice(a, a + 4000); z = (h[e] @ w_).view(-1, s.nh, s.hd); q[e] = z * cs[0][e] + torch.cat([-z[..., s.hd // 2:], z[..., :s.hd // 2]], -1) * cs[1][e]
            k_ = rot_((h @ s.mat(R, i, MATS[1])).view(N, s.nk, s.hd)).reshape(N, -1); v_ = h @ s.mat(R, i, MATS[2]); KV = torch.from_numpy(s.kv[i]).view(BF)
            for (a, n, w), x in zip(J, st): KV[a + n:a + n + len(w), 0] = k_[x:x + len(w)]; KV[a + n:a + n + len(w), 1] = v_[x:x + len(w)]
            for a, b, n in copies: KV[b:b + n] = KV[a:a + n]
            Y = torch.empty(N, s.nh * s.hd, dtype=BF)
            for g, (T, M, m) in zip(G, MK):
                K = torch.zeros(len(g), T, 2, s.nk * s.hd, dtype=BF); Q = torch.zeros(len(g), M, s.nh, s.hd, dtype=BF)
                for b, k in enumerate(g): (a, n, w), (pa, h) = J[k], H_[k]; K[b, :h] = KV[pa:pa + h]; K[b, h:n + len(w)] = KV[a + h:a + n + len(w)]; Q[b, :len(w)] = q[st[k]:st[k + 1]]
                K = K.view(len(g), T, 2, s.nk, s.hd).permute(2, 0, 3, 1, 4); Q = Q.transpose(1, 2).reshape(len(g), s.nk, r * M, s.hd); y = F.scaled_dot_product_attention(Q, K[0], K[1], attn_mask=m).reshape(len(g), s.nh, M, s.hd).transpose(1, 2).reshape(len(g), M, -1)
                for b, k in enumerate(g): Y[st[k]:st[k + 1]] = y[b, :len(J[k][2])]
            if isinstance(s.kv, np.memmap):                                    # write this layer's notes to the disk now and let go of the memory
                m_ = s.kv._mmap; z = s.kv[i].nbytes; lo = s.kv.offset + i * z; pg = 4096; m_.flush(); m_.madvise(4, lo // pg * pg, min(len(m_) - lo // pg * pg, z + pg))
            w_ = s.mat(R, i, MATS[3]); del h, q
            for a in range(0, N, 4000): X[a:a + 4000] += (Y[a:a + 4000] @ w_).float()
            del Y; tm["att"] += time.time() - t; t = time.time(); h = norm(X, s.vecw(R, p + "post_attention_layernorm.weight"), s.eps); g_, u__, d_ = [s.mat(R, i, m) for m in MATS[4:]]; del R; tm["dec"] += time.time() - t; t = time.time()
            for a in range(0, N, chunk): X[a:a + chunk] += ((F.silu(h[a:a + chunk] @ g_) * (h[a:a + chunk] @ u__)) @ d_).float()
            tm["ffn"] += time.time() - t
            if info and (i + 1) % 20 == 0: print(f"  layer {i+1}/{s.nl} {time.time()-t0:.0f}s, read {s.S.bytes/1e9:.0f} GB, waited {s.wait:.0f}s, " + ", ".join(f"{k} {v:.0f}s" for k, v in tm.items()), flush=True)
        fn = s.S.rows("model.norm.weight"); n = "lm_head.weight" if "lm_head.weight" in s.names else "model.embed_tokens.weight"; V = s.S.shape(n)[0]; nxt = torch.cat([ids_[1:], ids_[:1]]); bv = torch.full((N, top), -1e9); bi = torch.zeros(N, top, dtype=torch.long); tot = torch.full((N,), -1e9); own = torch.full((N,), -1e9)
        for a in range(0, V, 16384):                                           # the best words, found slice by slice so that memory stays small
            w_ = s.S.rows(n, a, min(V, a + 16384))
            for c in range(0, N, 4000):
                e = slice(c, c + 4000); l = F.linear(norm(X[e], fn, s.eps), w_).float(); tot[e] = torch.logaddexp(tot[e], l.logsumexp(-1)); v, i_ = l.topk(top, -1); vv, ii = torch.cat([bv[e], v], 1), torch.cat([bi[e], i_ + a], 1); bv[e], z = vv.topk(top, -1); bi[e] = ii.gather(1, z); t_ = nxt[e] - a; ok = (t_ >= 0) & (t_ < l.shape[1]); own[e] = torch.where(ok, l.gather(1, t_.clamp(0, l.shape[1] - 1)[:, None])[:, 0], own[e])
        lp = bv - tot[:, None]; own = own - tot
        if info: print(f"  {N} words, {time.time()-t0:.0f}s, {s.S.bytes/1e9:.0f} GB passed so far", flush=True)
        return [dict(i=bi[st[k]:st[k + 1]].int(), p=lp[st[k]:st[k + 1]], own=own[st[k]:st[k + 1]]) for k in range(len(J))]
