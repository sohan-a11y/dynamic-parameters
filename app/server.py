"""Dynamic Parameters demo server. One worker does one job at a time, so memory use stays small and the line is fair."""
import asyncio, collections, concurrent.futures, json, math, os, queue, re, secrets, shutil, socket, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
sys.path.insert(0, str(Path(__file__).parent))
from agree import agreed, family, same, unknown

ROOT = Path(__file__).resolve().parent.parent
def env(k, d): return os.environ.get(k) or d
MODELS, DATA = Path(env("MODELS_DIR", ROOT / "models")), Path(env("DATA_DIR", ROOT / "data"))
BASE, GENERATOR, SHARED = MODELS / "Qwen3-4B-Instruct-2507-Q4_0.gguf", MODELS / "generator", MODELS / "shared.gguf"
LLAMA, READER = env("LLAMA_SERVER", str(ROOT / "bin/llama-server")), env("READ_LAYERS", str(ROOT / "bin/read_layers"))
THREADS = int(env("THREADS", os.cpu_count() or 2))
SITE, ADMIN = env("SITE_NAME", "Dynamic Parameters"), env("ADMIN_TOKEN", "")
TRUST_PROXY = env("TRUST_PROXY", "0") == "1"                    # set to 1 only behind Caddy or a tunnel
MAX_QUEUE, CHATS_HOUR, TEACH_HOUR = int(env("MAX_QUEUE", 20)), int(env("CHATS_PER_HOUR", 40)), int(env("TEACH_PER_HOUR", 5))
KEEP_HOURS, MAX_PRIVATE = float(env("KEEP_HOURS", 24)), int(env("MAX_PRIVATE", 60))
API_BASE, API_KEY, API_DAY = env("API_BASE", "").rstrip("/"), env("API_KEY", ""), int(env("API_PER_DAY", 40))
API_FREE_ONLY = env("API_FREE_ONLY", "1") == "1"                # on OpenRouter: use only models that cost nothing
ANSWER_TOKENS, NOTE_CHARS, QUESTION_CHARS, TEXT_CHARS = 120, 1500, 400, 2400
NOTE = ("Write factual notes about {t}. Use 8 to 10 short, plain sentences. Put one specific fact in each: names of people, places, dates, "
        "numbers, causes. No headings, no lists, no introduction. Leave out anything you are not sure about.")
RAM_GB = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 1e6
WARM_GB = float(env("WARM_GB", max(1.0, RAM_GB - 3)))                                  # memory for models that stay running between questions
FILE_LIMIT = float(env("MODEL_FILE_LIMIT_GB", round(max(1.0, RAM_GB - 4), 1)))     # the largest model file this machine can hold in memory
DISK_LIMIT = float(env("DISK_MODEL_LIMIT_GB", round(FILE_LIMIT * 1.5, 1)))          # models that use few experts per word can be larger: the rest stays on disk
VISITOR_FETCH_GB, SPARE_GB = float(env("VISITOR_FETCH_GB", 8)), float(env("SPARE_DISK_GB", 5))
HF, HF_TOKEN = env("HF_ENDPOINT", "https://huggingface.co").rstrip("/"), env("HF_TOKEN", "")
OWNER = {"name": env("OWNER_NAME", ""), "company": env("COMPANY", ""), "url": env("COMPANY_URL", ""), "email": env("CONTACT_EMAIL", "")}
def now(): return time.time()
def write(f, d): t = f.with_suffix(".tmp"); t.write_text(json.dumps(d, ensure_ascii=False, indent=1)); t.replace(f)

# ---------- Hugging Face: the account token goes to huggingface.co only, never to the servers it redirects to ----------
class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None
_STAY = urllib.request.build_opener(_Stay)
def hf_open(url, headers=None, timeout=60, stop_at_file=False):
    for _ in range(5):
        h = {"User-Agent": "dynamic-parameters", **(headers or {})}
        if HF_TOKEN and url.startswith(HF + "/"): h["Authorization"] = "Bearer " + HF_TOKEN
        try: return _STAY.open(urllib.request.Request(url, headers=h), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308): raise
            url = urllib.parse.urljoin(url, e.headers["Location"])
            if stop_at_file and not url.startswith(HF + "/"): return url
    raise OSError("too many redirects")
def hf_json(path):
    with hf_open(HF + path, timeout=30) as f: return json.load(f)

# ---------- memories: each is one adapter file plus its description ----------
class Library:
    def __init__(self):
        (DATA / "adapters").mkdir(parents=True, exist_ok=True); self.f, self.lock = DATA / "library.json", threading.RLock()
        self.items = {i: d for i, d in (json.load(open(self.f)) if self.f.exists() else {}).items() if d.get("format") == 2 and self.path(i).exists()}
    def save(self): write(self.f, self.items)
    def path(self, i): return DATA / "adapters" / f"{i}.gguf"
    def add(self, i, d):
        with self.lock: self.items[i] = d; self.save()
    def remove(self, i):
        with self.lock:
            if self.items.pop(i, None) is not None: self.save()
        self.path(i).unlink(missing_ok=True)
    def visible(self, sid): return {i: d for i, d in list(self.items.items()) if d["public"] or d["owner"] == sid}
    def tidy(self):
        old = [i for i, d in list(self.items.items()) if not d["public"] and now() - d["made"] > KEEP_HOURS * 3600]
        mine = sorted((d["made"], i) for i, d in list(self.items.items()) if not d["public"] and i not in old)
        for i in old + [i for _, i in mine[: max(0, len(mine) - MAX_PRIVATE)]]: self.remove(i)
LIB = Library()

STOP = set("a an the of in on at to for from by with and or is are was were be been do does did has have had it its this that these those what which who whom whose when where why how much many long far old tell me about please can you your i my we us our as into than then there their they he she his her not no any some one answer short sentence name named called made make first".split())
def words(t): return [w for w in re.findall(r"[^\W_]+", t.lower()) if w not in STOP and (len(w) > 2 or w.isdigit())]
def stem(w): return w[:-1] if len(w) > 4 and w.endswith("s") else w
def pick(question, items, most=8):
    """Chooses memories by word overlap. Names in the question (capital letters or digits) must mostly belong to the memory.
    A question that names several known topics gets several memories."""
    q = {stem(w) for w in words(question)}
    if not q or not items: return []
    names = {stem(w) for t in question.split()[1:] if t[:1].isupper() or any(c.isdigit() for c in t) for w in words(t)}
    title = {i: {stem(w) for w in words(d["title"])} for i, d in items.items()}
    docs = {i: {stem(w) for w in words(d["title"] + " " + d["notes"])} for i, d in items.items()}
    seen = lambda w: sum(w in s for s in docs.values())
    idf = {w: math.log((1 + len(docs)) / (1 + seen(w))) + 0.3 for w in q}
    # words that point at exactly one memory's title: "Velmora" and "Zildjian" in one question mean two memories
    owners = {}
    for w in q:
        o = [i for i in docs if w in title[i]]
        if len(o) == 1 and seen(w) <= 2: owners.setdefault(o[0], set()).add(w)
    if len(owners) > 1 and re.search(r"\b(and|or|both|vs|versus|than|between|with)\b|,", question, re.I):
        return sorted(owners, key=lambda i: -sum(idf[w] for w in owners[i]))[:most]
    total = sum(idf.values()); score = {}
    for i, s in docs.items():
        hit = (q & title[i]) or any(w in s and seen(w) == 1 for w in names)
        fits = not names or len(names & s) * 2 >= len(names)
        score[i] = sum(idf[w] * (1.5 if w in title[i] else 1) for w in q & s) / total if hit and fits else 0.0
    best = max(score, key=lambda i: (score[i], items[i]["made"]))
    return [best] if score[best] >= 0.3 else []

# ---------- open models: the catalogue, downloads, and models reached through an API ----------
MAKERS = ("unsloth", "bartowski", "ggml-org", "lmstudio-community", "mradermacher")           # well-known uploaders of ready-made files
NO_TEXT = re.compile(r"flux|^sd|wan|whisper|bert|t5|clip|embed|rerank|vae|tts|parler|hunyuan-?video|ltx|cosmos|lumina|qwen_image|z_image", re.I)
def is_moe(design, name): return bool(re.search(r"moe|gpt-oss|granitehybrid|deepseek2|kimi|minimax|llama4|exaone-moe", design or "", re.I) or re.search(r"\bA\d+(\.\d+)?B\b", name.replace("-", " ").replace("_", " ")))
class Shelf:
    def __init__(self):
        self.f = DATA / "models.json"; d = json.load(open(self.f)) if self.f.exists() else {}
        self.own, self.checks, self.lock = d.get("own", []), d.get("checks", {}), threading.RLock()
        self.cat = json.load(open(ROOT / "catalogue.json")); self.busy, self.jobs = {}, queue.Queue(); self.api, self.used = {}, collections.deque()
        self.quiet = set(); self.last, self.found = d.get("last", {}), d.get("found", {}); self.pinned = d.get("pinned") or [m["id"] for m in self.cat if self.here(m)]     # pinned: the owner added them, so they stay
    def save(self):
        with self.lock: write(self.f, {"own": self.own, "checks": self.checks, "last": self.last, "pinned": self.pinned, "found": {i: m for i, m in self.found.items() if self.here(m)}})
    def all(self): return self.cat + self.own
    def get(self, i): return next((m for m in self.all() if m["id"] == i), None) or self.found.get(i)
    def path(self, m): return MODELS / m["file"].split("/")[-1] if m.get("file") else None
    def here(self, m): return bool(self.path(m)) and self.path(m).exists()
    def limit(self, m): return DISK_LIMIT if m.get("moe") else FILE_LIMIT
    def state(self, m):
        i = m["id"]; c = self.checks.get(i)
        if i in self.busy: return "adding"
        if self.here(m): return "installed" if not c or c["ok"] else "failed"
        if i in self.api: return "api"
        if m.get("file") and m["gb"] <= self.limit(m): return "failed" if c and not c["ok"] else "fits"
        if not m.get("file") and (m.get("gb") or (m.get("params") or 0) * 0.6) <= 20: return "nofile"
        return "large" if (m.get("gb") or 9e9) > 20 else "memory"
    def offered(self, admin):
        """models a person can pick: ready now, or fetched from Hugging Face when used"""
        return [(m, s) for m in self.all() if (s := self.state(m)) in ("installed", "api", "adding") or (s == "fits" and (admin or m["gb"] <= VISITOR_FETCH_GB))]
    def add(self, m):
        if self.here(m) or m["id"] in self.busy:
            if m["id"] not in self.pinned: self.pinned.append(m["id"]); self.save(); return None if self.here(m) else "That model is on its way."
            return "That model is already here or on its way."
        if (m.get("gb") or (m.get("params") or 0) * 0.55) > max(self.limit(m), 20): return f"This model is too large for this server: about {m.get('gb') or m['params'] * 0.55:,.0f} GB at 4-bit. It can only be used through an API."
        if not m.get("file"): return "No ready-made file for a CPU server was found for this model. If you know one, add it by its Hugging Face address."
        if m["gb"] > self.limit(m): return f"This model needs a {m['gb']:.0f} GB file in memory. This server can run files up to {self.limit(m):.0f} GB of this kind."
        self.busy[m["id"]] = 0; self.checks.pop(m["id"], None)
        if m["id"] not in self.pinned: self.pinned.append(m["id"])
        self.save(); self.jobs.put((m, None)); return None
    def room(self, m):
        """deletes the models that were not used for the longest time, never the ones the owner added"""
        keep = set(self.pinned) | {j.args.get("llm") for j in LINE + HELD}
        while shutil.disk_usage(MODELS).free < (m["gb"] + SPARE_GB) * 1e9:
            old = [x for x in self.all() + list(self.found.values()) if self.here(x) and x["id"] not in keep and self.path(x) != BASE]
            if not old: raise ValueError("There is not enough free disk space for this model.")
            f = self.path(min(old, key=lambda x: ((x.get("knows") or 0) >= 10, self.last.get(x["id"], 0)))); ENGINE.gone(f); f.unlink(missing_ok=True)
    def loader(self):
        while True:
            m, j = self.jobs.get()                                          # j: a visitor's request that waits for this model, or None when the owner adds it
            try:
                if j and now() - j.seen > 120: raise ValueError("The page was closed.")
                if not self.here(m):
                    self.busy.setdefault(m["id"], 0); part = self.path(m).with_name(self.path(m).name + ".part")
                    if not part.exists(): self.room(m)
                    self.fetch(m, part, j); self.last[m["id"]] = now()
                if j: self.busy.pop(m["id"], None); self.save(); enqueue(j)
                elif m["id"] in self.quiet: self.quiet.discard(m["id"]); self.busy.pop(m["id"], None); self.save()
                else: self.busy[m["id"]] = 100; submit("check", "owner", {"llm": m["id"]})
            except Exception as e:
                why = str(e) if isinstance(e, ValueError) else "The download failed. Try again later."
                if not isinstance(e, ValueError): print("download failed:", repr(e), file=sys.stderr, flush=True)
                self.busy.pop(m["id"], None)
                if j and j.kind == "search" and now() - j.seen <= 120: j.args["s"]["asked"].append(m["id"]); enqueue(j)      # go on with the next model
                elif j: j.say(type="error", text=why); j.done = True; j in HELD and HELD.remove(j)
                else: self.checks[m["id"]] = dict(ok=False, why=why, at=now()); self.save()
    def fetch(self, m, part, j=None):
        """several pieces at a time; a stopped download goes on where it was"""
        url, C, lock = f"{HF}/{m['repo']}/resolve/main/{urllib.parse.quote(m['file'])}", 32 << 20, threading.Lock(); spot = {}
        def address(new=False):
            with lock:
                if new or now() - spot.get("t", 0) > 1500:
                    for n in range(6):
                        try: a = hf_open(url, {"Range": "bytes=0-0"}, stop_at_file=True); break
                        except urllib.error.HTTPError as e:
                            if e.code in (401, 403, 404): raise ValueError("Hugging Face does not allow this download." + (" The model may need you to accept its terms on its page." if e.code != 404 else ""))
                            if n == 5: raise ValueError("Hugging Face is limiting downloads right now. Try again in a few minutes.")
                            time.sleep(min(90, int(e.headers.get("Retry-After") or 0) or 20 * (n + 1)))
                        except OSError:
                            if n == 5: raise
                            time.sleep(5 * (n + 1))
                    spot.update(t=now(), url=a if isinstance(a, str) else url)
                return spot["url"]
        with hf_open(address(), {"Range": "bytes=0-0"}) as f: size = int(f.headers["Content-Range"].split("/")[1])
        if size > (self.limit(m) + 1) * 1e9: raise ValueError("The file is larger than this server can run.")
        log = part.with_name(part.name + ".map"); done = set()
        if log.exists() and part.exists():
            d = json.load(open(log)); done = set(d["done"]) if d["size"] == size else set()
        fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644); os.ftruncate(fd, size); total = math.ceil(size / C); told = [0]
        def piece(i):
            a, b = i * C, min(size, (i + 1) * C)
            for n in range(7):
                if j and now() - j.seen > 120: raise ValueError("The page was closed.")
                try:
                    with hf_open(address(n > 1), {"Range": f"bytes={a}-{b - 1}"}, 90) as f: x = f.read()
                    if len(x) == b - a: break
                except OSError: pass
                time.sleep(2 * (n + 1))
            else: raise ValueError("The download kept stopping. Try again later.")
            os.pwrite(fd, x, a)
            with lock:
                done.add(i); write(log, {"size": size, "done": sorted(done)}); p = min(99, int(100 * len(done) / total)); self.busy[m["id"]] = p
                if j and p // 4 != told[0]: told[0] = p // 4; j.say(type="fetch", percent=p, gb=m["gb"], llm=m["name"])
        try:
            with concurrent.futures.ThreadPoolExecutor(8) as ex:
                fs = [ex.submit(piece, i) for i in range(total) if i not in done]
                try: [f.result() for f in concurrent.futures.as_completed(fs)]
                except BaseException: ex.shutdown(cancel_futures=True); raise
        finally: os.close(fd)
        part.replace(self.path(m)); log.unlink(missing_ok=True)
    def look_up(self, repo):
        """turns any Hugging Face address into a file this server can run. When the page has none, looks for ready-made copies of the same model"""
        def best(d, r):
            files = [(x["rfilename"], x.get("size") or 0) for x in d.get("siblings", []) if x["rfilename"].endswith(".gguf") and not re.search(r"mmproj|imatrix|draft|mtp|dflash|-of-\d", x["rfilename"], re.I)]
            for q in ("Q4_0", "Q4_K_M", "Q4_K_S", "IQ4_XS", "Q4_K_XL", "Q5_K_M", "Q3_K_M", "Q8_0"):
                for n, z in files:
                    if re.search(rf"{q}(?![A-Z0-9_])", n, re.I) and z: return r, n, z, d.get("gguf") or {}
        d = hf_json(f"/api/models/{repo}?blobs=true"); hit, card = best(d, repo), d.get("cardData") or {}; name = repo
        if not hit:
            base = card.get("base_model"); base = [base] if isinstance(base, str) else list(base or [])
            for x in ([repo] + base)[:3]:
                found = hf_json("/api/models?" + urllib.parse.urlencode([("filter", f"base_model:quantized:{x}"), ("filter", "gguf"), ("sort", "downloads"), ("direction", -1), ("limit", 12)]))
                ids = sorted((f["id"] for f in found if not re.search(r"abliterat|uncensor|heretic", f["id"], re.I)), key=lambda i: (i.split("/")[0] not in MAKERS and i.split("/")[0] != x.split("/")[0]))
                for i in ids[:4]:
                    if hit := best(hf_json(f"/api/models/{i}?blobs=true"), i): break
                if hit: break
        if not hit: return None
        r, n, z, t = hit; design = t.get("architecture") or ""; short = re.sub(r"[-_.]?gguf$", "", name.split("/")[1], flags=re.I)
        if NO_TEXT.search(design) or d.get("pipeline_tag") in ("text-to-image", "text-to-video", "feature-extraction", "sentence-similarity", "automatic-speech-recognition", "text-to-speech", "text-ranking"): raise ValueError("That model does not write text, so it cannot write down what it knows.")
        return dict(id=re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60], hf=name, name=short.replace("-", " "), maker=name.split("/")[0], params=round((t.get("total") or 0) / 1e9, 1), design=design or None, licence=card.get("license") or "not stated", repo=r, file=n, gb=round(z / 1e9, 2), moe=is_moe(design, name), own=True)
    def find_api(self):
        """asks the API which models it offers and matches them to the catalogue"""
        if not (API_BASE and API_KEY): return
        flat = lambda s: re.sub(r"(instruct|chat|preview|-it$|[^a-z0-9.])", "", s.lower())
        try:
            r = urllib.request.Request(API_BASE + "/models", headers={"Authorization": "Bearer " + API_KEY, "User-Agent": "dynamic-parameters"})
            ids = [m["id"] for m in json.load(urllib.request.urlopen(r, timeout=30))["data"]]
        except Exception as e: return print("The API did not answer:", repr(e), file=sys.stderr, flush=True)
        if API_FREE_ONLY and "openrouter" in API_BASE: ids = [i for i in ids if i.endswith(":free")]
        tail = {}
        for i in sorted(ids, key=lambda i: not i.endswith(":free")): tail.setdefault(flat(i.split("/")[-1].split(":")[0]), i)
        self.api = {m["id"]: tail[flat(m["hf"].split("/")[-1])] for m in self.cat if flat(m["hf"].split("/")[-1]) in tail}
        print(f"API: {len(self.api)} catalogue models reachable", flush=True)
    def api_left(self):
        while self.used and now() - self.used[0] > 86400: self.used.popleft()
        return API_DAY - len(self.used)
SHELF = Shelf()

# ---------- the engine: at most one model process at a time ----------
class Engine:
    """runs the models. As many as fit in memory stay running, so that using one again costs no loading time"""
    def __init__(self): self.pool, self.cur, self.lock = {}, None, threading.RLock()
    @property
    def kind(self): return self.cur and self.cur["kind"]
    def drop(self, key):
        """ends one model and frees its memory"""
        with self.lock:
            e = self.pool.pop(key, None)
            if not e: return
            if self.cur is e: self.cur = None
            if e["p"].poll() is None:
                e["p"].terminate()
                try: e["p"].wait(15)
                except subprocess.TimeoutExpired: e["p"].kill(); e["p"].wait()
    def stop(self): [self.drop(k) for k in list(self.pool)]
    def gone(self, path):
        """the file is about to be deleted: end the model unless it is answering right now"""
        e = self.pool.get(str(path)); e and e is not self.cur and self.drop(str(path))
    def room(self, need):
        """ends the models that were not used for the longest time until `need` GB are free"""
        while self.pool and sum(e["ram"] for e in self.pool.values()) + need > WARM_GB: self.drop(min(self.pool, key=lambda k: self.pool[k]["last"]))
    def start(self, model, kind, adapters=(), from_disk=False):
        key = "chat" if kind == "chat" else str(model); e = self.pool.get(key)
        if e and e["p"].poll() is None and kind == "llm": self.cur = e; e["last"] = now(); return
        self.drop(key); self.cur = None; ram = Path(model).stat().st_size / 1e9 * 1.05 + 0.8 + 0.01 * len(adapters); self.room(ram)
        with socket.socket() as x: x.bind(("127.0.0.1", 0)); port = x.getsockname()[1]
        args = [LLAMA, "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-t", str(THREADS), "-c", "3072", "-np", "1", "--jinja", "--no-webui"]
        if from_disk: args += ["--no-repack", "--no-warmup"]                # larger than memory: read the parts it needs from disk
        if kind == "chat":
            for f in [SHARED] + [LIB.path(i) for i in adapters]: args += ["--lora", str(f)]
        clean = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR", "LD_LIBRARY_PATH")}          # model files come from strangers, so their process gets no keys
        with open(DATA / f"engine-{kind}.log", "w") as log: p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=clean)
        t = now(); e = self.pool[key] = dict(p=p, port=port, kind=kind, loaded=list(adapters), ram=ram, last=t)
        while now() - t < 900:
            if p.poll() is not None: self.drop(key); raise RuntimeError("The model could not start on this server.")
            self.cur = e
            try: self.call("/health", timeout=3); return
            except OSError: time.sleep(0.15)
        self.drop(key); raise RuntimeError("The model took too long to start.")
    def chat(self, need=()):
        """makes sure the 4B model is running with the wanted memories loaded"""
        have, e = [i for i in list(LIB.items) if LIB.path(i).exists()], self.pool.get("chat")
        if e and e["p"].poll() is None and all(i in e["loaded"] for i in need): self.cur = e; e["last"] = now(); return
        self.start(BASE, "chat", sorted(have, key=lambda i: (i in need, LIB.items[i]["public"], LIB.items[i]["made"]))[-80:])
    def lora(self, memory):
        """the shared part plus one memory; stacking several memories mixes up their facts"""
        return [{"id": 0, "scale": 1.0 if memory else 0.0}] + [{"id": k + 1, "scale": 1.0 if i == memory else 0.0} for k, i in enumerate(self.cur["loaded"])]
    def call(self, path, body=None, timeout=900):
        r = urllib.request.Request(f"http://127.0.0.1:{self.cur['port']}{path}", data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=timeout))
    def stream(self, body, on_text, url=None, key=None, limit=None, on_think=None):
        h = {"Content-Type": "application/json", "User-Agent": "dynamic-parameters", **({"Authorization": "Bearer " + key} if key else {})}
        r = urllib.request.Request((url or f"http://127.0.0.1:{self.cur['port']}/v1") + "/chat/completions", data=json.dumps({**body, "stream": True}).encode(), headers=h)
        out, tim = "", {}
        with urllib.request.urlopen(r, timeout=900) as f:
            for line in f:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"): continue
                d = json.loads(line[6:]); tim = {**tim, **(d.get("timings") or {})}
                ch = (d.get("choices") or [{}])[0]; delta = ch.get("delta") or {}; c = delta.get("content")
                if ch.get("finish_reason") == "length": tim["cut"] = True
                if on_think and not out and (delta.get("reasoning_content") or delta.get("reasoning")): on_think(); on_think = None
                if c: out += c; on_text(c)
                if limit and len(out) > limit: break
        return out.strip(), tim
ENGINE = Engine()

STATS_F = DATA / "totals.json"; STATS = {"questions": 0, "memories": 0, **(json.load(open(STATS_F)) if STATS_F.exists() else {})}
def count(k): STATS[k] += 1; write(STATS_F, STATS)
class Job:
    def __init__(self, kind, sid, args): self.id, self.kind, self.sid, self.args, self.events, self.done, self.made, self.seen, self.held = secrets.token_urlsafe(12), kind, sid, args, [], False, now(), now(), 0
    def say(self, **k): self.events.append(k)
JOBS, WAIT, LINE, HELD, TOOK = collections.OrderedDict(), queue.Queue(), [], [], {"chat": 25.0, "teach": 90.0, "check": 120.0, "search": 120.0}   # LINE: running job first, then those waiting

def enqueue(j):
    if j in HELD: HELD.remove(j); j.held = len(j.events)
    LINE.append(j); WAIT.put(j)
def submit(kind, sid, args):
    j = Job(kind, sid, args); JOBS[j.id] = j; m = SHELF.get(args.get("llm")) if kind == "teach" else None
    if m and SHELF.state(m) in ("fits", "adding"): HELD.append(j); j.say(type="fetch", percent=0, gb=m["gb"], llm=m["name"]); SHELF.jobs.put((m, j))   # others go on while it downloads
    else: enqueue(j)
    while len(JOBS) > 300 and next(iter(JOBS.values())).done: JOBS.popitem(last=False)
    return j

def answer(j, side, messages, memory, most=ANSWER_TOKENS, quiet=False):
    t, tim = ENGINE.stream({"messages": messages, "max_tokens": most, "temperature": 0, "lora": ENGINE.lora(memory), "cache_prompt": False}, (lambda c: None) if quiet else (lambda c: j.say(type="text", side=side, text=c)))
    return t, tim
def run_chat(j):
    q, want, items, hist = j.args["question"], j.args["memory"], LIB.visible(j.sid), j.args["history"]
    if want == "auto":
        mem = pick(q, items) or ([i for i in j.args["last"] if i in items] if hist else [])
    else: mem = [want] if want in items else []
    j.say(type="memory", ids=mem, titles=[items[i]["title"] for i in mem], items=[public(i, items[i], j.sid) for i in mem], auto=want == "auto"); ENGINE.chat(mem)
    past = [x for h in hist for x in ({"role": "user", "content": h["q"]}, {"role": "assistant", "content": h["a"]})]
    def finish(side, t, extra=0): j.say(type="end", side=side, speed=round(t.get("predicted_per_second", 0), 1), prompt_tokens=t.get("prompt_n"), cut=bool(t.get("cut")), earlier=len(hist), joined=extra)
    if len(mem) > 1:                                                        # several memories: ask each one, then join what they said
        j.say(type="start", side="dynamic"); facts = []
        own = {i: {stem(w) for w in words(items[i]["title"])} for i in mem}
        for i in mem:                                                       # the fixed model cuts the question down to this memory's subject, because a memory answers for names it does not know too
            part, _ = answer(j, "dynamic", [{"role": "user", "content": f"Question: {q}\n\nWrite only the part of this question that is about {items[i]['title']}, as one short question that names it. Leave out every other name."}], None, 40, quiet=True)
            said = {stem(w) for w in words(part)}
            if not said & own[i] or any(said & (own[k] - own[i]) for k in mem if k != i): part = f"{q}\n\nAnswer only for {items[i]['title']}, in one or two short sentences."
            t, _ = answer(j, "dynamic", [{"role": "user", "content": part}], i, 60, quiet=True)
            facts.append(t); j.say(type="part", title=items[i]["title"], text=t)
        t = answer(j, "dynamic", past + [{"role": "user", "content": "Facts:\n" + "\n".join("- " + f for f in facts) + f"\n\nUse only these facts to answer briefly: {q}"}], None, max(ANSWER_TOKENS, 40 * len(mem)))[1]; finish("dynamic", t, len(mem))
    elif mem or hist or not j.args["compare"]:
        side = "dynamic" if mem else "fixed"; j.say(type="start", side=side); finish(side, answer(j, side, past + [{"role": "user", "content": q}], mem[0] if mem else None)[1])
    count("questions")
    if (j.args["compare"] and not hist) and (mem or not any(e["type"] == "start" for e in j.events)):
        j.say(type="start", side="fixed"); finish("fixed", answer(j, "fixed", [{"role": "user", "content": q}], None)[1])
    if not mem and want == "auto" and not hist: j.say(type="missing", unsure=unknown(ask_short(q, True)))

# ---------- search: when the model does not know, other open models are asked one after another until two of them agree ----------
SEARCH_MODELS, SEARCH_FETCH, HUB_LIKES = int(env("SEARCH_MODELS", 6)), int(env("SEARCH_FETCH", 2)), int(env("SEARCH_MIN_LIKES", 3))
SHORT = "{q} Reply with only the name, place, year or word. If you do not know, reply: unknown"
class Need(Exception):
    """the search wants a model that is not on this server yet"""
def names(q):
    """the names in a question, longest first: 'Who wrote the Telugu novel Veyi Padagalu?' -> 'Telugu', 'Veyi Padagalu'"""
    out = re.findall(r"[^\W\d_a-z][\w'’-]*(?:\s+(?:of|the|de|al|ibn|van|von|to|and)\s+(?=[A-Z])|\s+(?=[A-Z])|)(?:[^\W\d_a-z][\w'’-]*(?:\s+(?=[A-Z]))?)*", " ".join(q.split()[1:]))
    return sorted({x.strip(" .,?!'") for x in out if len(x.strip()) > 2}, key=len, reverse=True)
def hub_search(q, topic, visitor):
    """models whose own description mentions the subject: the way to the few specialists among all models on Hugging Face"""
    found, seen = [], set()
    for w in (names(q) or sorted(set(re.findall(r"[^\W\d_]{7,}", q + " " + topic)), key=len, reverse=True))[:3]:
        try: x = hf_json("/api/search/full-text?" + urllib.parse.urlencode({"q": w, "type": "model", "limit": 40}))
        except Exception as e: print("text search failed:", repr(e), file=sys.stderr, flush=True); continue
        if x.get("estimatedTotalHits"): found.append((x["estimatedTotalHits"], w, x.get("hits") or []))
    found.sort(key=lambda x: x[0])                                         # the rarest word says most about the subject; words on hundreds of pages say nothing
    for total, w, hits in found:
        out = []
        if total > 500: break
        for h in hits:
            i, tags = h.get("name") or "", h.get("tags") or ""
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", i) or i in seen or h.get("isPrivate"): continue
            seen.add(i)
            if re.search(r"text-to-|automatic-speech|sentence-sim|feature-extraction|fill-mask|image|audio|diffus|reward|text-classification|token-classification|translation", tags) or not re.search(r"gguf|text-generation", tags): continue
            if visitor and (h.get("likes") or 0) < HUB_LIKES: continue
            try: m = SHELF.look_up(i)
            except Exception: continue
            if m and m["gb"] <= (min(VISITOR_FETCH_GB, SHELF.limit(m)) if visitor else SHELF.limit(m)): m["special"] = True; out.append(m)
            if len(out) >= 4 or len(seen) > 40: break
        if out: return out, total, w
    return ([], *found[0][:2]) if found else ([], 0, (names(q) or [topic])[0])
def ask_short(q, fixed):
    b = {"messages": [{"role": "user", "content": SHORT.format(q=q)}], "max_tokens": 24, "temperature": 0, "cache_prompt": False}
    t, _ = ENGINE.stream({**b, "lora": ENGINE.lora(None)} if fixed else {**b, "max_tokens": 400, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"}, lambda c: None, limit=200)
    t = re.sub(r"\s+", " ", re.sub(r"<think>.*?(</think>|$)", "", t, flags=re.S)).replace("**", "").strip()[:120]
    return "" if t.lower().startswith(q.lower()[:30]) or "reply with only" in t.lower() else t                 # some models only repeat the question
def run_search(j):
    a, q, visitor = j.args, j.args["question"], not j.args["admin"]; s = a.setdefault("s", {"asked": [], "votes": [], "fetched": 0})
    if "topic" not in s:
        ENGINE.chat(); own = ask_short(q, True); j.say(type="self", text="" if unknown(own) else own)
        t, _ = ENGINE.stream({"messages": [{"role": "user", "content": f"Name the subject of this question in at most six words. Do not answer it.\n\nQuestion: {q}\nSubject:"}], "max_tokens": 16, "temperature": 0, "lora": ENGINE.lora(None), "cache_prompt": False}, lambda c: None)
        s["topic"] = re.sub(r"\s+", " ", t).strip(" .\"'*")[:80] or q[:80]
        s["full"], _ = ENGINE.stream({"messages": [{"role": "user", "content": q}], "max_tokens": 50, "temperature": 0, "lora": ENGINE.lora(None), "cache_prompt": False}, lambda c: None)      # what the page shows for the fixed model
    def ask(m, special=False):
        if not SHELF.here(m):
            if s["fetched"] >= SEARCH_FETCH: return False
            s["fetched"] += 1; a["llm"] = m["id"]; raise Need(m)
        j.say(type="ask", id=m["id"], llm=m["name"], maker=m["maker"], special=special); s["asked"].append(m["id"]); SHELF.last[m["id"]] = now()
        try: ENGINE.start(SHELF.path(m), "llm", from_disk=m["gb"] > FILE_LIMIT); t = ask_short(q, False)
        except (RuntimeError, OSError) as e: print("search:", m["id"], repr(e), file=sys.stderr, flush=True); t = ""
        s["votes"].append(dict(id=m["id"], name=m["name"], family=family(m), text=t)); j.say(type="vote", id=m["id"], text="" if unknown(t) else t); return True
    # 1. the general models that know most, at most two of one family; smallest file first, because a cloud disk needs a minute or more for a large one
    seen, team = collections.Counter(), []
    for m in sorted((m for m, x in SHELF.offered(True) if x in ("installed", "fits") and (m.get("knows") or 0) >= 10 and (x == "installed" or not visitor or m["gb"] <= VISITOR_FETCH_GB)), key=lambda m: -m["knows"]):
        if seen[family(m)] < 2 and len(team) < SEARCH_MODELS: team.append(m); seen[family(m)] += 1
    team.sort(key=lambda m: m["gb"])
    settled = lambda: agreed(s["votes"], q) if len(s["votes"]) >= 3 or len(s["asked"]) >= SEARCH_MODELS else None
    for m in team:
        if settled() or "hub" in s or len(s["asked"]) >= SEARCH_MODELS: break
        if m["id"] not in s["asked"]: ask(m)
    win = settled() or (agreed(s["votes"], q) if "hub" in s else None)
    # 2. still open: specialists, found by the text that people wrote about their models
    if not win:
        if "hub" not in s:
            found, total, word = hub_search(q, s["topic"], visitor); s["hub"], s["fetched"] = [m["id"] for m in found if m["id"] not in s["asked"]], 0
            for m in found: SHELF.found.setdefault(m["id"], m)
            j.say(type="hub", topic=word, total=total, usable=[SHELF.get(i)["name"] for i in s["hub"]])
        for i in s["hub"]:
            if i not in s["asked"] and not (win := agreed(s["votes"], q)): ask(SHELF.get(i), True)
        win = agreed(s["votes"], q)
    count("questions"); known = [v for v in s["votes"] if not unknown(v["text"])]
    if not win: return j.say(type="nofind", asked=len(s["asked"]), topic=s["topic"], answers=[dict(id=v["id"], llm=v["name"], text=v["text"]) for v in known])
    found = min((v["text"] for v in win), key=len).rstrip(" .")                                                 # the shortest wording is the one with the least added to it
    if same(s["full"], found, q): return j.say(type="knew", text=found, llms=[v["name"] for v in win])
    best = max(win, key=lambda v: SHELF.get(v["id"]).get("knows") or 0); m = SHELF.get(best["id"]); a["llm"] = m["id"]
    j.say(type="agree", text=found, ids=[v["id"] for v in win], teacher=m["name"], topic=s["topic"])
    fact = f"{q} {found}."; notes = f"{fact} {write_notes(j, m, s['topic'], q)}"[:NOTE_CHARS]
    for text in (notes, f"{fact} The answer to this question is {found}. {found} is the answer."):           # the parameters must give back the agreed answer; if they don't, learn that fact alone
        i, info = grow(j, s["topic"], text); j.say(type="stage", stage="checking")
        LIB.add(i, dict(format=2, ask=None, title=s["topic"], notes=text, source=f"{m['name']}, found by search: {len(win)} models agreed", owner=j.sid, public=False, seed=None, made=now(), **info)); ENGINE.chat([i])
        if text != notes or same(ENGINE.stream({"messages": [{"role": "user", "content": q}], "max_tokens": 60, "temperature": 0, "lora": ENGINE.lora(i), "cache_prompt": False}, lambda c: None)[0], found, q): break
        LIB.remove(i)
    count("memories"); LIB.tidy(); j.say(type="taught", id=i, title=s["topic"], parameters=info["parameters"], seconds=round(now() - j.made))
    a.update(memory=i, history=[], last=[], compare=True); STATS["questions"] -= 1; run_chat(j)

def tidy_notes(t):
    t = re.sub(r"<think>.*?(</think>|$)", "", t, flags=re.S)
    t = re.sub(r"(?m)^\s*(?:\d+[.)]|[-*•#]+)\s+", "", t).replace("**", ""); t = re.sub(r"\s*\n+\s*", " ", t).strip()
    if len(t) > NOTE_CHARS or (t and t[-1] not in ".!?"): t = t[:NOTE_CHARS]; t = t[: t.rfind(". ") + 1] or t
    return t
def write_notes(j, m, topic, question=None):
    body = {"messages": [{"role": "user", "content": NOTE.format(t=topic).replace("8 to 10", "4 or 5" if question else "8 to 10") + (f" One of the facts must answer this question: {question}" if question else "")}], "max_tokens": 2000, "temperature": 0.2}
    shown, think = lambda c: j.say(type="notes", text=c), lambda: j.say(type="stage", stage="thinking", llm=m["name"])
    if SHELF.state(m) == "api":
        if SHELF.api_left() <= 0: raise ValueError("Today's limit for models reached through the API is used up. Pick a model that runs on this server.")
        SHELF.used.append(now()); j.say(type="stage", stage="notes", llm=m["name"])
        try: t, _ = ENGINE.stream({**body, "model": SHELF.api[m["id"]], "max_tokens": 4000}, shown, API_BASE, API_KEY, NOTE_CHARS + 200, think)
        except urllib.error.HTTPError as e: print("API error", e.code, e.read()[:300], file=sys.stderr, flush=True); raise ValueError(f"{m['name']} did not answer through the API (code {e.code}). Try another model.")
    else:
        j.say(type="stage", stage="loading", llm=m["name"]); SHELF.last[m["id"]] = now(); ENGINE.start(SHELF.path(m), "llm", from_disk=m["gb"] > FILE_LIMIT); j.say(type="stage", stage="notes", llm=m["name"])
        t, _ = ENGINE.stream({**body, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"}, shown, limit=NOTE_CHARS + 200, on_think=think)
    t = tidy_notes(t)
    if len(t) < 60: raise ValueError(f"{m['name']} wrote too little about that topic. Try another topic or model.")
    return t
def grow(j, title, notes):
    """notes -> parameters; returns the new adapter's id and facts about it"""
    ENGINE.chat()
    ids = ENGINE.call("/tokenize", {"content": notes})["tokens"]
    if len(ids) > 990: raise ValueError("That text is too long for one memory. Shorten it and try again.")
    ENGINE.drop("chat"); ENGINE.room(4.5); i = secrets.token_hex(6); jf, info = DATA / f"job-{i}.json", None
    jf.write_text(json.dumps(dict(ids=ids, generator=str(GENERATOR), model=str(BASE), tool=READER, out=str(LIB.path(i)), name=title[:60], threads=THREADS)))
    try:
        p = subprocess.Popen([sys.executable, str(ROOT / "engine/weightgen.py"), "make", str(jf)], stdout=subprocess.PIPE, stderr=open(DATA / "generator.log", "w"), text=True, env={**os.environ, "OMP_NUM_THREADS": str(THREADS), "OPENBLAS_NUM_THREADS": str(THREADS)})
        for line in p.stdout:
            m = json.loads(line)
            if "done" in m: info = m["done"]
            else: j.say(type="stage", stage=m["stage"], piece=m["piece"], of=m["of"])
        if p.wait() or not info: raise RuntimeError("Writing the parameters failed.")
    finally: jf.unlink(missing_ok=True)
    return i, info
def run_teach(j):
    a = j.args; t0 = now(); m = SHELF.get(a["llm"]) if a.get("llm") else None
    notes = write_notes(j, m, a["title"]) if m else a["notes"]
    i, info = grow(j, a["title"], notes)
    LIB.add(i, dict(format=2, ask=a.get("ask"), title=a["title"], notes=notes, source=m["name"] if m else a.get("source", "Your text"), owner=j.sid, public=bool(a.get("public")), seed=a.get("seed"), made=now(), **info))
    if not a.get("seed"): count("memories")
    j.say(type="stage", stage="installing"); LIB.tidy(); ENGINE.chat([i])
    j.say(type="taught", id=i, title=a["title"], parameters=info["parameters"], seconds=round(now() - t0))
def run_check(j):
    """does this model work as a knowledge source? runs the whole chain once"""
    m, i = SHELF.get(j.args["llm"]), None; t0 = now(); r = dict(ok=False, at=now())
    try:
        notes = write_notes(j, m, "the discovery of the element hafnium"); i, info = grow(j, "check", notes)
        r.update(ok=True, seconds=round(now() - t0), notes=notes[:600])
    except (ValueError, RuntimeError) as e: r["why"] = str(e)
    except Exception as e: r["why"] = "It stopped while writing."; print("check failed:", repr(e), file=sys.stderr, flush=True)
    finally:
        if i: LIB.path(i).unlink(missing_ok=True)
        ENGINE.drop(str(SHELF.path(m))); SHELF.checks[m["id"]] = r; SHELF.save(); SHELF.busy.pop(m["id"], None)

def worker():
    while True:
        j = WAIT.get(); t = now(); held = None
        try:
            if j.sid != "owner" and t - j.seen > 120: continue               # the visitor closed the page while waiting
            if not j.args.get("s"): j.say(type="begin")
            {"chat": run_chat, "teach": run_teach, "check": run_check, "search": run_search}[j.kind](j)
            TOOK[j.kind] = 0.7 * TOOK[j.kind] + 0.3 * (now() - t)
        except Need as n: held = n.args[0]; j.say(type="fetch", percent=0, gb=held["gb"], llm=held["name"])
        except ValueError as e: j.say(type="error", text=str(e))
        except Exception as e:
            print("job failed:", repr(e), file=sys.stderr, flush=True); ENGINE.stop()
            j.say(type="error", text="Something went wrong on the server. Try again in a minute.")
        finally:
            if held: HELD.append(j); LINE.remove(j); SHELF.jobs.put((held, j))
            else: j.done = True; LINE.remove(j)

# ---------- web ----------
HITS = collections.defaultdict(collections.deque)
def allowed(ip, kind, limit):
    h, t = HITS[(ip, kind)], now()
    while h and t - h[0] > 3600: h.popleft()
    if len(h) >= limit: return False
    h.append(t)
    if len(HITS) > 5000: [HITS.pop(k) for k in [k for k, v in HITS.items() if not v or t - v[-1] > 3600]]
    return True
def client(req):
    if TRUST_PROXY:
        x = req.headers.get("cf-connecting-ip") or req.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        if x: return x[:60]
    return req.client.host if req.client else "?"
def err(text, code=400): return JSONResponse({"error": text}, code)
def is_admin(req): return bool(ADMIN) and secrets.compare_digest(req.headers.get("x-admin", "").encode(), ADMIN.encode())
async def body(req):
    raw = b""
    async for c in req.stream():
        raw += c
        if len(raw) > 16384: raise ValueError
    d = json.loads(raw)
    if not isinstance(d, dict): raise ValueError
    return d
def text(d, k, n):
    v = d.get(k); v = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", v).strip() if isinstance(v, str) else ""
    return v if len(v) <= n else None
def public(i, d, sid): return {**{k: d.get(k) for k in ("title", "notes", "source", "parameters", "bytes", "total_s", "layers", "made", "ask")}, "id": i, "mine": d["owner"] == sid and not d["public"]}
def shown(m):
    s = SHELF.state(m); c = SHELF.checks.get(m["id"]) or {}
    return {**{k: m.get(k) for k in ("id", "name", "maker", "params", "design", "licence", "gb", "tested", "hf", "own", "moe")}, "state": s, "kept": m["id"] in SHELF.pinned, "progress": SHELF.busy.get(m["id"]), "check": {k: c[k] for k in ("ok", "why", "seconds") if k in c} or None}

async def state(req):
    LIB.tidy(); sid = req.state.sid
    return JSONResponse({"site": SITE, "fixed": FIXED, "queue": len(LINE) + len(HELD), "queue_limit": MAX_QUEUE, "keep_hours": KEEP_HOURS, "owner": is_admin(req), "search": {"models": SEARCH_MODELS, "fetch": SEARCH_FETCH},
        "llms": [{k: m.get(k) for k in ("id", "name", "maker", "design", "params", "gb")} | {"api": x == "api", "here": x == "installed"} for m, x in SHELF.offered(is_admin(req))], "about": OWNER, "cores": THREADS, "totals": STATS,
        "memories": sorted((public(i, d, sid) for i, d in LIB.visible(sid).items()), key=lambda d: -d["made"])})
async def models(req):
    return JSONResponse({"limit_gb": FILE_LIMIT, "disk_limit_gb": DISK_LIMIT, "ram_gb": round(RAM_GB), "api": bool(SHELF.api), "models": [shown(m) for m in SHELF.all()]})
def gate(req, kind, limit):
    if is_admin(req): return None
    if len(LINE) + len(HELD) >= MAX_QUEUE: return err(f"The server is busy: {len(LINE) + len(HELD)} requests are already in line. Your message was not sent. Try again in a few minutes.", 503)
    if any(j.sid == req.state.sid for j in LINE + HELD): return err("Your last request is still running. Wait for it to finish.", 429)
    if not allowed(client(req), kind, limit): return err("You reached the hourly limit for this demo. Try again later.", 429)
async def chat(req):
    try: d = await body(req)
    except ValueError: return err("Unreadable request.")
    q = text(d, "question", QUESTION_CHARS)
    if not q: return err("Type a question first." if q == "" else f"Keep the question under {QUESTION_CHARS} characters.")
    hist = []
    if d.get("remember"):
        for h in (d.get("history") if isinstance(d.get("history"), list) else [])[-3:]:
            if isinstance(h, dict) and isinstance(h.get("q"), str) and isinstance(h.get("a"), str) and h["q"] and h["a"]: hist.append({"q": h["q"][:QUESTION_CHARS], "a": h["a"][:700]})
    last = [str(x)[:40] for x in d["last"][:8]] if isinstance(d.get("last"), list) else []
    if (e := gate(req, "chat", CHATS_HOUR)): return e
    return JSONResponse({"job": submit("chat", req.state.sid, dict(question=q, memory=str(d.get("memory", "auto"))[:40], compare=not d.get("remember"), history=hist, last=last)).id})
async def search(req):
    try: d = await body(req)
    except ValueError: return err("Unreadable request.")
    q = text(d, "question", QUESTION_CHARS)
    if not q: return err("Type a question first." if q == "" else f"Keep the question under {QUESTION_CHARS} characters.")
    if (e := gate(req, "teach", TEACH_HOUR)): return e
    return JSONResponse({"job": submit("search", req.state.sid, dict(question=q, admin=is_admin(req))).id})
async def teach(req):
    try: d = await body(req)
    except ValueError: return err("Unreadable request.")
    title = text(d, "title", 90)
    if not title: return err("Name the topic in under 90 characters.")
    a = dict(title=title, public=bool(d.get("public")) and is_admin(req))
    if d.get("llm"):
        if not any(m["id"] == d["llm"] for m, _ in SHELF.offered(is_admin(req))): return err("That model is not available here. Pick another one.")
        a["llm"] = d["llm"]
    else:
        n = text(d, "text", TEXT_CHARS)
        if n is None: return err(f"Keep the text under {TEXT_CHARS} characters.")
        if len(n) < 40: return err("Paste at least a sentence or two to teach.")
        a["notes"] = n
    if (e := gate(req, "teach", TEACH_HOUR)): return e
    return JSONResponse({"job": submit("teach", req.state.sid, a).id})
async def follow(req):
    """Returns what happened since step `from`; waits a few seconds for news so the page needs few calls."""
    j = JOBS.get(req.path_params["id"])
    if not j or j.sid != req.state.sid: return err("This request is no longer available. Reload the page.", 404)
    try: n, seen = max(0, int(req.query_params.get("from", 0))), int(req.query_params.get("ahead", -1))
    except ValueError: return err("Unreadable request.")
    ahead = lambda: LINE.index(j) if len(j.events) == j.held and j in LINE else 0
    j.seen = t = now()
    while len(j.events) <= n and not j.done and ahead() == seen and now() - t < 8: await asyncio.sleep(0.1)
    await asyncio.sleep(0.15)                                            # lets a few words gather
    done, a = j.done, ahead(); new = j.events[n:]; waiting = not done and j in LINE and len(j.events) == j.held
    return JSONResponse({"events": new, "next": n + len(new), "done": done, "waiting": waiting, "ahead": a, "wait": round(sum(TOOK[x.kind] for x in LINE[:a]))}, headers={"Cache-Control": "no-store"})
async def forget(req):
    i = req.path_params["id"]; d = LIB.items.get(i)
    if not d or not (is_admin(req) or (d["owner"] == req.state.sid and not d["public"])): return err("You can only delete memories you made.", 403)
    LIB.remove(i); return JSONResponse({"ok": True})
async def publish(req):
    if not is_admin(req): return err("Only the owner can do this.", 403)
    d = LIB.items.get(req.path_params["id"])
    if not d: return err("No such memory.", 404)
    d["public"] = True; LIB.save(); return JSONResponse({"ok": True})
async def add_model(req):
    if not is_admin(req): return err("Only the owner can add models.", 403)
    try: d = await body(req)
    except ValueError: return err("Unreadable request.")
    if d.get("repo"):
        repo = re.sub(r"^https?://huggingface\.co/", "", str(d["repo"]).strip()).strip("/").split("/tree/")[0].split("/blob/")[0]
        if not re.fullmatch(r"[\w.-]{1,96}/[\w.-]{1,96}", repo) or ".." in repo: return err("Paste the link of a model page, like https://huggingface.co/maker/model-name")
        m = next((x for x in SHELF.cat if x["hf"].lower() == repo.lower()), None)
        try: m = m or await asyncio.to_thread(SHELF.look_up, repo)
        except urllib.error.HTTPError as e: return err("Hugging Face has no public model at that address." if e.code in (401, 404) else "Hugging Face is limiting requests right now. Try again in a few minutes.")
        except ValueError as e: return err(str(e))
        except OSError: return err("Hugging Face did not answer. Try again in a minute.")
        if not m: return err("No ready-made file for a CPU server exists for this model yet, on its own page or from the usual uploaders.")
        same = next((x for x in SHELF.all() if x["id"] == m["id"] or (x.get("repo") and x["repo"] == m["repo"])), None)
        if not same:
            if m["gb"] <= SHELF.limit(m): SHELF.own.append(m); SHELF.save()
        m = same or m
    else: m = SHELF.get(str(d.get("id")))
    if not m: return err("No such model.", 404)
    e = SHELF.add(m); return err(e) if e else JSONResponse({"ok": True, "id": m["id"]})
async def drop_model(req):
    if not is_admin(req): return err("Only the owner can remove models.", 403)
    m = SHELF.get(req.path_params["id"])
    if not m or m["id"] in SHELF.busy or any(j.args.get("llm") == m["id"] for j in LINE + HELD): return err("That model is busy or not here.")
    if SHELF.path(m) and SHELF.path(m) != BASE: ENGINE.gone(SHELF.path(m)); SHELF.path(m).unlink(missing_ok=True)
    SHELF.checks.pop(m["id"], None); SHELF.pinned = [x for x in SHELF.pinned if x != m["id"]]; SHELF.own = [x for x in SHELF.own if x["id"] != m["id"]]; SHELF.save(); return JSONResponse({"ok": True})
async def everything(req):
    if not is_admin(req): return err("Only the owner can do this.", 403)
    return JSONResponse([{"id": i, **{k: d[k] for k in ("title", "source", "public", "parameters", "made")}} for i, d in LIB.items.items()])
async def home(req): return FileResponse(ROOT / "app/static/index.html")

class Guard:                                                              # session cookie and security headers
    def __init__(self, app): self.app = app
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http": return await self.app(scope, receive, send)
        r = Request(scope); sid = r.cookies.get("sid", ""); new = not re.fullmatch(r"[\w-]{22}", sid)
        if new: sid = secrets.token_urlsafe(16)
        scope.setdefault("state", {})["sid"] = sid
        if scope["method"] not in ("GET", "HEAD") and r.headers.get("sec-fetch-site") not in (None, "same-origin", "none"): return await err("Cross-site request refused.", 403)(scope, receive, send)
        async def out(m):
            if m["type"] == "http.response.start":
                h = m["headers"] = list(m.get("headers", []))
                h += [(b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"same-origin"), (b"content-security-policy", b"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")]
                if new: h.append((b"set-cookie", f"sid={sid}; Path=/; Max-Age=172800; HttpOnly; SameSite=Lax{'; Secure' if TRUST_PROXY else ''}".encode()))
            await send(m)
        await self.app(scope, receive, out)

def daily_backup():
    while env("BACKUP_HF", "") or env("BACKUP_RCLONE", ""):
        time.sleep(24 * 3600); subprocess.run([sys.executable, str(ROOT / "backup.py")])
def gather_team():
    """fetches the search team in the background, smallest first, as long as the disk has room"""
    if env("SEARCH_TEAM", "1") != "1": return
    seen, team = collections.Counter(), []
    for m in sorted((m for m in SHELF.cat if m.get("knows") and m.get("file") and m["gb"] <= SHELF.limit(m)), key=lambda m: -m["knows"]):
        if seen[family(m)] < 2 and len(team) < SEARCH_MODELS: team.append(m); seen[family(m)] += 1
    for m in sorted(team, key=lambda m: m["gb"]):
        if not SHELF.here(m) and shutil.disk_usage(MODELS).free > (m["gb"] + SPARE_GB + VISITOR_FETCH_GB) * 1e9:
            SHELF.quiet.add(m["id"]); SHELF.add(m)
            while m["id"] in SHELF.busy: time.sleep(5)                     # one at a time, so that visitors' downloads can go in between
def seeds():
    have = {d.get("seed") for d in LIB.items.values()}
    for f in sorted((ROOT / "seeds").glob("*.json")):
        if f.stem not in have: submit("teach", "owner", {**json.load(open(f)), "public": True, "seed": f.stem})
def count_fixed():
    from gguf import GGUFReader
    return int(sum(int(t.n_elements) for t in GGUFReader(BASE).tensors))
@asynccontextmanager
async def life(app):
    if not SHARED.exists(): subprocess.run([sys.executable, str(ROOT / "engine/weightgen.py"), "shared", str(GENERATOR), str(SHARED)], check=True)
    for f in (worker, SHELF.loader, SHELF.find_api, daily_backup, gather_team): threading.Thread(target=f, daemon=True).start()
    seeds(); yield; ENGINE.stop()
FIXED = count_fixed()
app = Guard(Starlette(lifespan=life, routes=[Route("/", home), Route("/api/state", state), Route("/api/models", models), Route("/api/chat", chat, methods=["POST"]), Route("/api/teach", teach, methods=["POST"]), Route("/api/search", search, methods=["POST"]),
    Route("/api/jobs/{id}", follow), Route("/api/memories/{id}", forget, methods=["DELETE"]), Route("/api/admin/memories", everything), Route("/api/admin/publish/{id}", publish, methods=["POST"]),
    Route("/api/admin/models", add_model, methods=["POST"]), Route("/api/admin/models/{id}", drop_model, methods=["DELETE"]), Mount("/static", StaticFiles(directory=ROOT / "app/static"))]))
