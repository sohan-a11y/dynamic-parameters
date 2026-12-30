"""Coding knowledge that hangs on a name: in which module of Python's standard library does a function live? Candidates come from Python itself; kept are 50 that the small model gets wrong (the big model plays no part in the choice)."""
import sys, json, random, inspect, importlib, collections; sys.path[:0] = ["/home/claude/press", "/home/claude/recall"]
MODS = "itertools functools collections tempfile shutil textwrap heapq bisect statistics fractions contextlib operator inspect traceback difflib unicodedata colorsys struct binascii zlib hashlib hmac secrets random math calendar locale gettext string fnmatch glob linecache filecmp csv configparser plistlib html mimetypes base64 quopri selectors signal threading sched subprocess weakref copy copyreg pprint reprlib types dataclasses abc atexit gc ast symtable tokenize keyword compileall dis pickletools zipfile tarfile lzma bz2 gzip getpass platform ctypes warnings codecs stat errno marshal runpy pkgutil modulefinder trace tracemalloc timeit cProfile pstats faulthandler resource pty tty termios fcntl grp pwd mmap ipaddress uuid socket ssl socketserver shelve dbm sqlite3 graphlib zoneinfo zipapp optparse argparse cmd shlex rlcompleter readline".split()
FORM = (["Which module of the Python standard library contains {}?", "Name the standard Python module that has {}.", "{} is part of which standard Python module?"], ["I want to use {} in Python. Which module do I import it from?", "In Python, {} belongs to which module?"])
def candidates():
    own = collections.defaultdict(set); every = collections.defaultdict(set)
    for m in MODS:
        try: M = importlib.import_module(m)
        except Exception: continue
        pub = getattr(M, "__all__", None) or [n for n in dir(M) if not n.startswith("_")]
        for n in pub:
            o = getattr(M, n, None)
            if callable(o):
                every[n].add(m)
                if (getattr(o, "__module__", m) or m).lstrip("_").split(".")[0] in (m, "builtins"): own[n].add(m)
    return sorted((n, next(iter(v))) for n, v in own.items() if len(every[n]) == 1 and len(n) >= 5 and next(iter(v)).lower() not in n.lower() and n.lower() not in next(iter(v)).lower() and not n.isupper() and not hasattr(__builtins__, n))
if __name__ == "__main__":
    from small import *; from exam_items import PRE, POST
    t0 = time.time(); C = candidates(); random.Random(11).shuffle(C); print("functions and classes that live in exactly one of the listed modules:", len(C)); per = collections.Counter(); P = []
    for n, m in C:
        if per[m] < 4: per[m] += 1; P.append((n, m))
    P = P[:200]; S = Net("/home/claude/hf/L3"); T = talk(S, [(S.enc(PRE + FORM[0][0].replace("{}", n) + POST), []) for n, _ in P], most=8); ok = [hit(t, [m]) for t, (_, m) in zip(T, P)]; print("asked", len(P), "small model right", sum(ok), f"{time.time()-t0:.0f}s"); k2 = collections.Counter(); out = []
    for t, (n, m), z in zip(T, P, ok):
        if not z and k2[m] < 2 and len(out) < 50: k2[m] += 1; out.append(dict(name=n, module=m, small=t))
    json.dump(out, open("/home/claude/press/code.json", "w"), indent=0); print("kept", len(out)); print([(o["name"], o["module"], o["small"]) for o in out[:20]])
