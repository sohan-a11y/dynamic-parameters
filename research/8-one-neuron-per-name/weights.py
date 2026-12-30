"""Weights straight from Hugging Face: only the asked bytes travel, nothing is written to disk. Works for normal Llama-type and Qwen3 models (safetensors)."""
import json, math, mmap, os, struct, threading, time, urllib.error, urllib.request as u
from concurrent.futures import ThreadPoolExecutor
import torch, torch.nn.functional as F
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))
BF = torch.bfloat16; DT = {"BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2), "F32": (torch.float32, 4)}

class Src:
    """a model folder on this computer, or a model name on Hugging Face"""
    def __init__(s, repo, threads=24):
        s.repo, s.local = repo, os.path.isdir(repo); s.pool = ThreadPoolExecutor(threads); s.h = {}; s.url = {}; s.mm = {}; s.bytes = 0; s.lock = threading.Lock(); s.cfg = json.loads(s.file("config.json"))
        try: s.map = json.loads(s.file("model.safetensors.index.json"))["weight_map"]
        except Exception: s.map = None; s.one = "model.safetensors"
    def file(s, n): return open(f"{s.repo}/{n}", "rb").read() if s.local else s.open(f"https://huggingface.co/{s.repo}/resolve/main/{n}")
    def open(s, url):
        for k in range(12):
            try: return u.urlopen(url, timeout=60).read()
            except urllib.error.HTTPError as e:
                if e.code == 404: raise
                err = e; time.sleep(35 if e.code == 429 else 2 + k)          # 429: too many calls in a minute, so wait and ask again
            except Exception as e: err = e; time.sleep(1 + k)
        raise err
    def signed(s, f):
        with s.lock:
            v = s.url.get(f)
            if v and time.time() - v[1] < 1500: return v[0]
            for k in range(8):
                try: r = u.urlopen(u.Request(f"https://huggingface.co/{s.repo}/resolve/main/{f}", headers={"Range": "bytes=0-0"}), timeout=60); s.url[f] = (r.geturl(), time.time()); return r.geturl()
                except Exception as e: err = e; time.sleep(35 if getattr(e, "code", 0) == 429 else 3)
            raise err
    def rng(s, f, a, b):
        """bytes a to b of a file"""
        if s.local:
            with open(f"{s.repo}/{f}", "rb") as h: h.seek(a); return h.read(b - a)
        for k in range(6):
            try:
                d = u.urlopen(u.Request(s.signed(f), headers={"Range": f"bytes={a}-{b - 1}"}), timeout=60).read()
                if len(d) == b - a: return d
            except Exception: s.url.pop(f, None); time.sleep(1 + k)
        raise IOError(f"{f} {a}")
    def head(s, f):
        if f not in s.h: n = struct.unpack("<Q", s.rng(f, 0, 8))[0]; s.h[f] = (json.loads(s.rng(f, 8, 8 + n)), 8 + n)
        return s.h[f]
    def names(s): return list(s.map) if s.map else [k for k in s.head(s.one)[0] if k != "__metadata__"]
    def at(s, n): f = s.map[n] if s.map else s.one; h, o = s.head(f); return f, h[n], o
    def shape(s, n): return s.at(n)[1]["shape"]
    def rows(s, n, a=0, b=None, piece=4 << 20):
        """rows a to b of a table of weights"""
        f, m, o = s.at(n); ty, w = DT[m["dtype"]]; b = b or m["shape"][0]; w *= m["shape"][1] if len(m["shape"]) > 1 else 1; x0 = o + m["data_offsets"][0] + a * w
        if s.local:                                                            # a file on this computer is mapped, so the system can drop and reload it when memory gets short
            if f not in s.mm: s.mm[f] = mmap.mmap(os.open(f"{s.repo}/{f}", os.O_RDONLY), 0, access=mmap.ACCESS_COPY)
            return torch.frombuffer(s.mm[f], dtype=ty, count=(b - a) * w // DT[m["dtype"]][1], offset=x0).view(b - a, *m["shape"][1:]).to(BF)
        buf = bytearray((b - a) * w)
        def job(p): q = s.rng(f, x0 + p, x0 + min(p + piece, len(buf))); buf[p:p + len(q)] = q; s.bytes += len(q)
        list(s.pool.map(job, range(0, len(buf), piece))); return torch.frombuffer(buf, dtype=ty).view(b - a, *m["shape"][1:]).to(BF)
    def row(s, n, i):
        f, m, o = s.at(n); ty, w = DT[m["dtype"]]; w *= m["shape"][1]; x0 = o + m["data_offsets"][0] + i * w; q = bytearray(s.rng(f, x0, x0 + w)); s.bytes += w; return torch.frombuffer(q, dtype=ty).view(1, -1).to(BF)

def rope(c, pos):
    d = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]; r = c.get("rope_scaling") or c.get("rope_parameters") or {}; f = 1 / ((r.get("rope_theta") or c.get("rope_theta", 1e4)) ** (torch.arange(0, d, 2).float() / d))
    if (r.get("rope_type") or r.get("type")) == "llama3":
        w = 2 * math.pi / f; o = r["original_max_position_embeddings"]; lo, hi = o / r["low_freq_factor"], o / r["high_freq_factor"]; sm = (o / w - r["low_freq_factor"]) / (r["high_freq_factor"] - r["low_freq_factor"]); f = torch.where(w > lo, f / r["factor"], torch.where(w < hi, f, (1 - sm) * f / r["factor"] + sm * f))
    a = pos.float()[:, None] * f[None]; a = torch.cat([a, a], -1); return a.cos(), a.sin()
def rot(x, cs): h = x.shape[-1] // 2; return x * cs[0] + torch.cat([-x[..., h:], x[..., :h]], -1) * cs[1]
def norm(x, w, eps): y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(BF)
def attention(m, W, h, cs, past=None, mask=None):
    """m: a model with nh heads of size hd. Returns the output and the keys and values"""
    B, T, _ = h.shape; f = lambda n: F.linear(h, W[f"self_attn.{n}"]).view(B, T, -1, m.hd).transpose(1, 2); q, k, v = f("q_proj"), f("k_proj"), f("v_proj")
    if "self_attn.q_norm" in W: q = norm(q, W["self_attn.q_norm"], m.eps); k = norm(k, W["self_attn.k_norm"], m.eps)
    c = [y.to(BF) for y in cs]; q = rot(q, c); k = rot(k, c)
    if past is not None: k = torch.cat([past[0], k], 2); v = torch.cat([past[1], v], 2)
    kv = (k, v); r = m.nh // k.shape[1]
    if r > 1: k = k.repeat_interleave(r, 1); v = v.repeat_interleave(r, 1)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and past is None); return F.linear(y.transpose(1, 2).reshape(B, T, -1), W["self_attn.o_proj"]), kv
