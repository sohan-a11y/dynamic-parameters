#!/usr/bin/env python3
"""Ask the small model a question. Every name in the question that has a neuron in the bank calls it: 3 KB each, fetched over the internet at that moment (or from a local copy of the bank).
  ./ask.py "Who wrote Chemmeen?"            one question        ./ask.py            a chat, one question per line
  --alone   the small model without any neuron        --bank PATH_OR_URL    --model FILE.gguf    --call ./call    --threads N"""
import argparse, array, json, os, re, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); URL = "https://raw.githubusercontent.com/sohan-a11y/dynamic-parameters/main/research/8-one-neuron-per-name/bank"
class Bank:
    """names.json says which row belongs to which name; rows.i8 holds the rows: one float32 (the scale) and d signed bytes each"""
    def __init__(s, where): s.w = where.rstrip("/"); s.web = s.w.startswith("http"); j = json.loads(s.get("names.json")); s.d, s.layer, s.rows, s.about = j["d"], j["layer"], j["rows"], j; s.size = s.d + 4; s.have = {}; s.bytes = 0
    def get(s, f, a=None, n=None):
        if not s.web:
            with open(os.path.join(s.w, f), "rb") as h: h.seek(a or 0); return h.read(n) if n else h.read()
        q = urllib.request.Request(f"{s.w}/{f}", headers={"Range": f"bytes={a}-{a + n - 1}"} if n else {})
        with urllib.request.urlopen(q, timeout=60) as r: b = r.read()
        return b if not n or len(b) == n else b[a:a + n]
    def find(s, text):
        """the names of the bank that stand in the text (longest first, never overlapping), in reading order"""
        got = []; low = text.lower()
        for exact in (True, False):
            for m in sorted(s.rows, key=len, reverse=True):
                if not exact and len(m) < 6: continue
                t, z = (text, m) if exact else (low, m.lower()); a = t.rfind(z)
                if a < 0 or (a and t[a - 1].isalnum()) or (a + len(z) < len(t) and t[a + len(z)].isalnum()) or any(a < e and b < a + len(z) for b, e, _ in got): continue
                got.append((a, a + len(z), m))
            if got: break
        return sorted(got)
    def row(s, m):
        if m not in s.have: i = s.rows[m][0]; b = s.get("rows.i8", i * s.size, s.size); s.bytes += len(b); k = array.array("f", b[:4])[0]; s.have[m] = array.array("f", (x * k for x in array.array("b", b[4:])))
        return s.have[m]
class Small:
    PRE, END = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    def __init__(s, call, model, layer, threads): s.p = subprocess.Popen([call, model, str(layer), str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE); assert s.p.stdout.readline().startswith(b"ready")
    def say(s, pieces, most=60):
        """pieces: [(text, row or None)]"""
        o = [f"{len(pieces)} {most}\n".encode()]
        for t, r in pieces: b = t.encode(); o += [f"{len(b)} {int(r is not None)}\n".encode(), b] + ([r.tobytes()] if r is not None else [])
        s.p.stdin.write(b"".join(o)); s.p.stdin.flush(); n, calls, new, t1, t2 = map(int, s.p.stdout.readline().split()); a = s.p.stdout.read(n).decode("utf8", "replace"); s.p.stdout.readline(); return a.strip(), dict(calls=calls, words=new, read_ms=t1, write_ms=t2)
def pieces(text, found, row, pre=Small.PRE, end=Small.END):
    """the text cut after every called name; a name carries the space before it"""
    text = pre + text + end; o = []; at = 0
    for a, b, m in found:
        a, b = a + len(pre), b + len(pre); a -= text[a - 1] == " "
        if a > at: o.append((text[at:a], None))
        o.append((text[a:b], row(m))); at = b
    return o + [(text[at:], None)]
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("question", nargs="*"); p.add_argument("--alone", action="store_true"); p.add_argument("--bank", default=URL); p.add_argument("--model", default=os.path.join(HERE, "small.gguf")); p.add_argument("--call", default=os.path.join(HERE, "call")); p.add_argument("--threads", type=int, default=os.cpu_count()); p.add_argument("--most", type=int, default=120); z = p.parse_args(); B = Bank(z.bank); S = Small(z.call, z.model, B.layer, z.threads)
    for q in ([" ".join(z.question)] if z.question else (l.strip() for l in sys.stdin)):
        if not q: continue
        t = time.time(); f = [] if z.alone else B.find(q); x = pieces(q, f, B.row); t1 = time.time(); a, i = S.say(x, z.most); print(a); print(f"  [called: {', '.join(m for _, _, m in f) or 'nothing'}; {B.bytes/1000:.1f} KB fetched so far, {t1-t:.2f}s to fetch, {(i['read_ms']+i['write_ms'])/1000:.1f}s to answer]", file=sys.stderr, flush=True)
