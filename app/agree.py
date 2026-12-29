"""When do short answers from different models agree? Used by the site and by bench/score.py."""
import re, unicodedata
from difflib import SequenceMatcher

COMMON = set("king queen city town year library university temple manuscript museum island company dynasty empire the and who which was his her language name place country state river lake bridge mineral element prof professor saint mount college national institute general emperor architect engineer north south east west new old great".split())
def unknown(t): return not t or bool(re.search(r"unknown|don.?t know|not sure|unclear|no information|cannot|n/a", t.lower()))
def flat(t): return "".join(c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c))
def core(t, q):
    t, q = flat(t), flat(q); w = {x for x in re.findall(r"[^\W\d_]{3,}", t) if x not in COMMON and x not in q}
    asks = re.search(r"\b(year|when|date|century|how (many|much|long|old|far|tall|high|big|large|fast)|number)\b", q)                # a year only counts when the question asks for one
    return (set(re.findall(r"\d+(?:[.,]\d+)?", t)) - set(re.findall(r"\d+(?:[.,]\d+)?", q)) if asks else set()), w
def shared_words(a, b):
    """words both answers have; long names may differ by a letter, as in Gurajada and Gurazada"""
    return sum(any(x == y or min(len(x), len(y)) >= 6 and SequenceMatcher(None, x, y).ratio() >= 0.85 for y in b) for x in a)
def same(a, b, q):
    """do two short answers name the same thing?"""
    (n1, w1), (n2, w2) = core(a, q), core(b, q); least = min(len(w1), len(w2))
    if n1 or n2: return bool(n1 & n2)
    return least > 0 and shared_words(*sorted((w1, w2), key=len)) >= 0.66 * least
FAMILIES = ("llama", "gemma", "granite", "phi", "ministral", "mistral", "qwen", "olmo", "smollm", "falcon", "minicpm", "deepseek", "gpt-oss", "glm", "nemotron")
def family(m):
    """models built from the same base share their mistakes, so they count as one voice"""
    n, d = m["name"].lower(), (m.get("design") or "").lower()
    f = next((x for x in FAMILIES if x in n), None) or next((x for x in FAMILIES if d.startswith(x)), None) or d or n.split()[0]
    return "mistral" if f == "ministral" else f
def agreed(votes, q):
    """the answer that at least two unrelated models gave, with more voices than any other answer"""
    v = [x for x in votes if not unknown(x["text"])]; voices = lambda g: len({x["family"] for x in g})
    groups = sorted((g for x in v if (g := [y for y in v if same(x["text"], y["text"], q)])), key=voices, reverse=True)
    if not groups or voices(groups[0]) < 2: return None
    rival = max((voices(g) for g in groups if not same(g[0]["text"], groups[0][0]["text"], q)), default=0)
    return groups[0] if voices(groups[0]) > rival else None
