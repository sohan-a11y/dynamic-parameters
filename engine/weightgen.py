"""Turns text into parameters for Qwen3-4B-Instruct-2507, on CPU, with NumPy only.

The trained generator is Sakana AI's Doc-to-LoRA (https://github.com/SakanaAI/doc-to-lora, MIT code).
This file is an independent CPU re-implementation of its forward pass, so no GPU, CUDA or PyTorch is needed.
"""
import io, json, math, os, pickle, struct, subprocess, sys, tempfile, time, zipfile
import numpy as np

LAYERS, WIDTH, FFN, RANK, ALPHA = 36, 2560, 9728, 8, 45.254833995939045
PREFIX = [151644, 8948, 198, 151645, 198, 151644, 872, 198]      # <|im_start|>system\n<|im_end|>\n<|im_start|>user\n
SUFFIX = [151645, 198, 151644, 77091, 198]                        # <|im_end|>\n<|im_start|>assistant\n
CHUNK = 512 - len(PREFIX) - len(SUFFIX)

# ---------- reading the published checkpoint without running anything inside it ----------
class _Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, d): self.__dict__.update(d if isinstance(d, dict) else {"state": d})

class _Dict(dict): pass

class _Reader(pickle.Unpickler):
    ALLOWED = {("collections", "OrderedDict"): _Dict, ("builtins", "set"): set, ("__builtin__", "set"): set}
    def __init__(self, f, z, root): super().__init__(f); self.z, self.root = z, root
    def find_class(self, mod, name):
        if (mod, name) in self.ALLOWED: return self.ALLOWED[(mod, name)]
        if (mod, name) == ("torch._utils", "_rebuild_tensor_v2"): return self._tensor
        if mod == "torch" and name in ("FloatStorage", "LongStorage"): return name
        if mod.split(".")[0] in ("ctx_to_lora", "peft"): return _Stub          # settings objects: kept as inert data
        raise pickle.UnpicklingError(f"refused: {mod}.{name}")
    def persistent_load(self, pid): return (pid[1], pid[2])
    def _tensor(self, storage, offset, size, stride, *_):
        dt = {"FloatStorage": np.float32, "LongStorage": np.int64}[storage[0]]
        a = np.frombuffer(self.z.read(f"{self.root}/data/{storage[1]}"), dt)
        n = int(np.prod(size)) if size else 1
        want, acc = [], 1
        for s in reversed(size): want.insert(0, acc); acc *= s
        if [st for s, st in zip(size, stride) if s > 1] != [st for s, st in zip(size, want) if s > 1]: raise ValueError("unexpected tensor layout")
        return a[offset:offset + n].reshape(size)

def convert(checkpoint, folder):
    """pytorch_model.bin -> a folder of plain .npy files that can be memory-mapped."""
    os.makedirs(folder, exist_ok=True)
    with zipfile.ZipFile(checkpoint) as z:
        pkl = [n for n in z.namelist() if n.endswith("/data.pkl")][0]
        sd = _Reader(io.BytesIO(z.read(pkl)), z, pkl[: -len("/data.pkl")]).load()
        n = 0
        for k, v in sd.items():
            if isinstance(v, np.ndarray): np.save(os.path.join(folder, k + ".npy"), v); n += v.size
    json.dump({"parameters": n}, open(os.path.join(folder, "ok.json"), "w"))
    return n

# ---------- the network ----------
def silu(x): return x / (1 + np.exp(-np.clip(x, -60, 60)))

class Generator:
    def __init__(self, folder, output_norm):
        self.w = {f[:-4]: np.load(os.path.join(folder, f), mmap_mode="r") for f in os.listdir(folder) if f.endswith(".npy")}
        self.out_norm = np.asarray(output_norm, np.float32)

    def rms(self, x, name): return self.w[name + ".weight"] * (x / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-6))
    def mlp(self, x, p):
        w = self.w; return (silu(x @ w[p + ".gate_proj.weight"].T) * (x @ w[p + ".up_proj.weight"].T)) @ w[p + ".down_proj.weight"].T
    def cross(self, q, c, p):
        w, (b, nq, _), nc = self.w, q.shape, c.shape[1]
        Q = (q @ w[p + ".q_proj.weight"].T).reshape(b, nq, 16, 128).transpose(0, 2, 1, 3)
        K = (c @ w[p + ".k_proj.weight"].T).reshape(b, nc, 4, 128).transpose(0, 2, 1, 3).repeat(4, 1)
        V = (c @ w[p + ".v_proj.weight"].T).reshape(b, nc, 4, 128).transpose(0, 2, 1, 3).repeat(4, 1)
        s = Q @ K.transpose(0, 1, 3, 2) / math.sqrt(128); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        return (s @ V).transpose(0, 2, 1, 3).reshape(b, nq, 2048) @ w[p + ".o_proj.weight"].T
    def block(self, lat, ctx, p):
        a = self.cross(self.rms(lat, p + ".input_latents_layernorm"), self.rms(ctx, p + ".input_context_layernorm"), p + ".self_attn")
        lat = lat + self.rms(a, p + ".post_attention_layernorm")
        return lat + self.rms(self.mlp(self.rms(lat, p + ".pre_ff_layernorm"), p + ".mlp"), p + ".post_ff_layernorm")

    def layer_norm(self, x, name):
        m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + 1e-5) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def chunk(self, feats):
        """feats: [36, tokens, 2560] -> A [36, 8, 9728], B [36, 8, 2560] for one piece of text"""
        P = "aggregator.perceiver."; w = self.w
        ctx = np.empty((LAYERS, feats.shape[1], 512), np.float32)
        for i in range(LAYERS):
            x = np.asarray(feats[i], np.float32)
            if i == LAYERS - 1: x = self.out_norm * (x / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-6))
            ctx[i] = self.mlp(x, P + "modality_projection")
        lat = np.broadcast_to(w[P + "encoder.latents_q"], (LAYERS, 8, 512))
        for k in range(9): lat = self.block(lat, ctx, f"{P}encoder.layers.{k}")
        lat = self.rms(lat, P + "encoder.layernorm")
        out = self.block(np.broadcast_to(w[P + "decoder.latents_q"], (LAYERS, 8, 512)), lat, P + "decoder.layers.0")
        out = self.rms(out, P + "decoder.layernorm")
        h = self.layer_norm(out, "layers.0.layers.0")
        h = silu(np.einsum("lrd,ldh->lrh", h, w["layers.0.layers.1.weight"]) + w["layers.0.layers.1.bias"].reshape(LAYERS, 1, -1))
        h = np.einsum("lrh,lho->lro", h, w["layers.0.layers.3.weight"]) + w["layers.0.layers.3.bias"].reshape(LAYERS, 1, -1)
        out = out + self.layer_norm(h, "layers.0.layers.4")
        out = out / np.linalg.norm(out, axis=-1, keepdims=True)
        A = np.empty((LAYERS, RANK, FFN), np.float32); B = np.empty((LAYERS, RANK, WIDTH), np.float32)
        for i in range(LAYERS): f = out[i] @ w["head.weight"][i]; A[i], B[i] = f[:, :FFN], f[:, FFN:]
        return A * w["scaler_A.down_proj"][0], B * w["scaler_B.down_proj"][0]

    def own(self, parts):
        """the parameters that belong to one text (all of its pieces)"""
        s = math.sqrt(ALPHA)
        return np.concatenate([p[0] for p in parts], 1) * s, np.concatenate([p[1] for p in parts], 1) * s

    def shared(self):
        """the generator's learned constant part: the same for every memory, loaded once"""
        s = math.sqrt(ALPHA)
        return self.w["bias_A.down_proj"] * s, self.w["bias_B.down_proj"] * s

def split_tokens(ids):
    n = max(1, math.ceil(len(ids) / CHUNK)); size = math.ceil(len(ids) / n)
    return [PREFIX + ids[i:i + size] + SUFFIX for i in range(0, len(ids), size)]

def read_layers(tool, model, chunks, threads):
    """asks the 4-bit base model for the state entering each of its layers"""
    d = tempfile.mkdtemp(prefix="dp_"); t, o = os.path.join(d, "t"), os.path.join(d, "o")
    try:
        with open(t, "wb") as f:
            f.write(struct.pack("<i", len(chunks)))
            for c in chunks: f.write(struct.pack(f"<i{len(c)}i", len(c), *c))
        r = subprocess.run([tool, model, t, o, str(threads)], capture_output=True, text=True)
        if r.returncode: raise RuntimeError("reading failed: " + r.stderr[-300:])
        pos = 0
        for c in chunks:
            yield np.memmap(o, np.float32, "r", pos, (LAYERS, len(c), WIDTH)); pos += 4 * LAYERS * len(c) * WIDTH
    finally:
        for p in (t, o):
            if os.path.exists(p): os.remove(p)
        os.rmdir(d)

def output_norm(model, folder=None):
    """one vector of the base model; kept next to the generator, because finding it in the model file takes seconds"""
    f = folder and os.path.join(folder, "base_output_norm.npy")
    if f and os.path.exists(f): return np.load(f)
    from gguf import GGUFReader
    x = np.array([t for t in GGUFReader(model).tensors if t.name == "output_norm.weight"][0].data, np.float32)
    if f: np.save(f, x)
    return x

def write_adapter(path, A, B, name):
    from gguf import GGUFWriter
    g = GGUFWriter(path, "qwen3"); g.add_type("adapter"); g.add_string("adapter.type", "lora"); g.add_float32("adapter.lora.alpha", float(A.shape[1])); g.add_name(name)
    for i in range(LAYERS):
        g.add_tensor(f"blk.{i}.ffn_down.weight.lora_a", A[i].astype(np.float16)); g.add_tensor(f"blk.{i}.ffn_down.weight.lora_b", np.ascontiguousarray(B[i].T).astype(np.float16))
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()

def make(ids, gen, tool, model, out, name, threads=2, progress=lambda *a: None):
    chunks = split_tokens(ids); t0 = time.time(); parts = []; progress("reading", 0, len(chunks)); t_read = None
    for k, f in enumerate(read_layers(tool, model, chunks, threads)):
        if t_read is None: t_read = time.time() - t0
        progress("writing", k, len(chunks)); parts.append(gen.chunk(f))
    # strength of the change in each layer (Frobenius norm of B'A), from the text-specific part only
    a, b = np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1] for p in parts], 1)
    layers = [round(float(ALPHA * math.sqrt(max(0.0, np.sum((a[i] @ a[i].T) * (b[i] @ b[i].T))))), 4) for i in range(LAYERS)]
    A, B = gen.own(parts); write_adapter(out + ".tmp", A, B, name); os.replace(out + ".tmp", out)
    return {"tokens": len(ids), "pieces": len(chunks), "rank": A.shape[1], "parameters": int(A.size + B.size), "bytes": os.path.getsize(out), "read_s": round(t_read, 1), "total_s": round(time.time() - t0, 1), "layers": layers}

if __name__ == "__main__":
    if sys.argv[1:2] == ["convert"] and len(sys.argv) == 4:
        print("generator parameters:", convert(sys.argv[2], sys.argv[3]))
    elif sys.argv[1:2] == ["make"] and len(sys.argv) == 3:          # job.json -> adapter; progress as JSON lines
        j = json.load(open(sys.argv[2])); say = lambda **k: print(json.dumps(k), flush=True)
        g = Generator(j["generator"], output_norm(j["model"], j["generator"]))
        say(done=make(j["ids"], g, j["tool"], j["model"], j["out"], j["name"], j["threads"], lambda s, k, n: say(stage=s, piece=k, of=n)))
    elif sys.argv[1:2] == ["shared"] and len(sys.argv) == 4:         # generator folder -> shared adapter file
        write_adapter(sys.argv[3], *Generator(sys.argv[2], np.zeros(1)).shared(), "shared")
    else: sys.exit("usage: weightgen.py convert <checkpoint> <folder> | shared <folder> <file> | make <job.json>")
