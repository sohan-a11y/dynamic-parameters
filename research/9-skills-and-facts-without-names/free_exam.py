"""Questions written by hand in everyday words (data/free.json, data/free2.json), which follow no pattern of the practice tasks. Programs check the answers.
usage: free_exam.py check                                  the checks themselves, with right and wrong answers
       free_exam.py OUT.json SET.json|everyday ... [BANK=folder ...] [alone]      answers of the small model with a bank, and alone (both with the calculator and the same instruction)"""
import sys, json, random, re, sqlite3, datetime as dt
import kinds as K
N = lambda a: ("number", a); T = lambda a: ("letters", a); R = lambda a: ("roman", a); W = lambda a, *no: ("word", a, no)
def Q_(make, need, order=False, only=None): return ("sql", make, need, order, only)
TRIPS, SALES, ORDERS = ("trips", ["driver", "town"], ["distance"]), ("sales", ["seller", "region"], ["units"]), ("orders", ["customer", "city"], ["amount"])
SPEC = {
 "free": {
  "remainder": [N("1"), N("1"), N("9")], "worktogether": [N("15/2"), N("15/8"), N("15")], "series": [N("1455"), N("1975"), N("1160")], "clockangle": [N("100"), N("130"), N("105")],
  "sql": [Q_(TRIPS, "SELECT town FROM trips GROUP BY town ORDER BY AVG(distance) DESC LIMIT 3", True), Q_(SALES, "SELECT seller FROM sales GROUP BY seller HAVING COUNT(DISTINCT region) > 2"), Q_(ORDERS, "SELECT customer, MAX(amount) FROM orders GROUP BY customer")],
  "regex": [("regex", ["AB-1234", "ZQ-0007"], ["Ab-1234", "AB-123", "AB1234", "ABC-1234", "AB-12345", "A-1234"]), ("regex", ["ab12#", "zz00#"], ["ab1#", "AB12#", "ab12", "ab123#", "ab12#x", "12#"]), ("regex", [".123A", ".907Z"], ["123A", ".12A", ".123a", "x123A", ".123AB", ".1234A"])],
  "cron": [("cron", "10 3 * * *"), ("cron", "*/20 8-18 * * 1-5", "*/20 8-17 * * 1-5"), ("cron", "45 7 * * 2,5")],
  "strftime": [("fmt", "%a %d %b %Y"), ("fmt", "%H:%M on %d/%m/%y", "%H:%M on %m/%d/%y"), ("fmt", "%Y_%m_%d")],
  "expression": [("expr", "[w.upper() for w in words if w[0] in 'aeiou']"), ("expr", "max(d, key=d.get)"), ("expr", "sum(x for x in nums if x % 2 == 1)")],
  "pandas": [("df", ["school", "pupil"], ["score"], "df.groupby('school')['score'].mean()"), ("df", ["driver", "town"], ["fuel"], "df.groupby('driver')['fuel'].sum().idxmax()"), ("df", ["city", "kind"], ["price"], "df[df['price'] > df.groupby('city')['price'].transform('mean')]")],
  "lastletters": [T("rnto"), T("rnnp"), T("rekn")], "countletter": [N("4"), N("3"), N("2")], "swaps": [W("tom", "lea", "max"), W("key", "map", "lamp"), W("cup", "hat", "scarf")], "roman": [R("MMXXVII"), R("MCMXLVIII"), R("DCCXCIV")], "shift": [T("khoor"), T("rgpekn"), T("ipvtf")]},
 "free2": {
  "remainder": [N("10"), N("6"), N("20")], "worktogether": [N("12/5"), N("6"), N("6")], "series": [N("168"), N("1050"), N("196")], "clockangle": [N("145"), N("135"), N("100")],
  "sql": [Q_(TRIPS, "SELECT driver, COUNT(*) FROM trips GROUP BY driver"), Q_(SALES, "SELECT region FROM sales GROUP BY region HAVING SUM(units) > 500"), Q_(ORDERS, "SELECT city, AVG(amount) FROM orders GROUP BY city ORDER BY AVG(amount) DESC", True)],
  "regex": [("regex", ["12345", "00000"], ["1234", "123456", "12a45", "", " 12345"]), ("regex", ["AB-123", "ZZ-000"], ["Ab-123", "A-123", "AB123", "AB-12", "AB-1234", "ABC-123"]), ("regex", ["abca.", "xo.", "aa."], ["a.", "abc.", "abca", "ABa.", "ab1a."])],
  "cron": [("cron", "30 18 * * 1-5"), ("cron", "*/5 * * * *"), ("cron", "15 4 1 * *")], "strftime": [("fmt", "%d.%m.%Y"), ("fmt", "%A %H:%M"), ("fmt", "%Y%m%d_%H%M")],
  "expression": [("expr", "{w: len(w) for w in words}"), ("expr", "[x ** 2 for x in nums if x % 2 == 0]"), ("expr", "[k for k, v in d.items() if v > 10]")],
  "pandas": [("df", ["city", "kind"], ["price"], "df.groupby('city')['price'].max()"), ("df", ["city", "customer"], ["price"], "df.groupby('city')['customer'].nunique()"), ("df", ["city", "customer"], ["amount"], "df.nlargest(5, 'amount')")],
  "lastletters": [T("trul"), T("nedx"), T("nryd")], "countletter": [N("3"), N("4"), N("3")], "swaps": [W("green", "red", "blue"), W("coffee", "tea", "milk"), W("nia", "omar", "pia")], "roman": [R("MDCLXXII"), R("CDXLIX"), R("LXXXVIII")], "shift": [T("dbu"), T("oqqp"), T("fqi")]}}
def table(m, j, kind="INTEGER"):
    n, G, M = m; r = random.Random(7 + j); c = sqlite3.connect(":memory:"); c.execute(f"CREATE TABLE {n}(id INTEGER, {', '.join(g + ' TEXT' for g in G)}, {', '.join(x + ' ' + kind for x in M)})"); v = r.sample(range(20, 300), 40)
    for i in range(40): c.execute(f"INSERT INTO {n} VALUES ({', '.join('?' * (1 + len(G) + len(M)))})", [i + 1] + [f"{g[0]}{r.choice([1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 5, 6, 7])}" for g in G] + [v[i] for _ in M])
    return c
def sql_is(q, m, need, order): return any(sql_same(q, m, need, order, kind) for kind in ("INTEGER", "REAL"))      # with INTEGER, SQLite cuts 3/4 down to 0; other databases don't
def sql_same(q, m, need, order, kind):
    """the rows hold what was asked for, in this order where an order was asked for; further columns are allowed, further rows are not"""
    q = q.strip().rstrip(";").split(";")[0]; assert q.lower().lstrip().startswith(("select", "with"))
    for j in range(3):
        c = table(m, j, kind); t = [0]; c.set_progress_handler(lambda: t.__setitem__(0, t[0] + 1) or t[0] > 2000, 1000); f = lambda w: [round(v, 4) if isinstance(v, (int, float)) else v for v in w]; x, y = [f(w) for w in c.execute(q)], [f(w) for w in c.execute(need)]
        if len(x) != len(y): return False
        if order:
            if not all(all(v in a for v in b) for a, b in zip(x, y)): return False
            continue
        to = {}                                            # every row that is needed gets a row of the answer of its own which holds its values
        def place(b, seen):
            for i, a in enumerate(x):
                if i not in seen and all(v in a for v in y[b]):
                    seen.add(i)
                    if i not in to or place(to[i], seen): to[i] = b; return True
            return False
        if not all(place(b, set()) for b in range(len(y))): return False
    return True
def frame_is(c, G, M, need):
    import pandas as pd, numpy as np, warnings; warnings.simplefilter("ignore"); c = K.last(c)
    for j in range(3):
        r = random.Random(5 + j); v = r.sample(range(1, 200), 30); df = pd.DataFrame([[f"{g[0]}{r.choice([1, 1, 2, 2, 2, 3, 4, 4, 5])}" for g in G] + [v[i] for _ in M] for i in range(30)], columns=G + M); g = {"__builtins__": dict(K.SAFE), "pd": pd, "np": np}; x = K.timed(lambda: eval(c, dict(g, df=df.copy()))); y = eval(need, dict(g, df=df.copy()))
        if isinstance(y, pd.DataFrame):
            if not isinstance(x, pd.DataFrame) or len(x) != len(y) or sorted(x[M[0]]) != sorted(y[M[0]]): return False
        elif isinstance(y, pd.Series):
            if isinstance(x, pd.DataFrame): x = x.set_index(y.index.name).iloc[:, 0] if y.index.name in x.columns and x.shape[1] == 2 else x.iloc[:, 0] if x.shape[1] == 1 else None
            if not isinstance(x, pd.Series) or len(x) != len(y) or not np.allclose(x.sort_index().astype(float), y.sort_index().astype(float)): return False
        elif x != y: return False
    return True
def good(spec, x, q=""):
    """is the answer x right?"""
    try:
        w = spec[0]; z = K.final(x)
        if w == "number": return K.numberok(z, spec[1], q)
        if w == "letters": return spec[1] in re.findall(r"[a-z]+", z.lower()) or spec[1] == re.sub(r"[^a-z]", "", z.lower())
        if w == "roman": return spec[1] in re.findall(r"\b[A-Z]+\b", z)
        if w == "word": f = re.findall(r"[a-z]+", z.lower()); return spec[1] in f and not any(n in f for n in spec[2])
        c = K.codeof(x)
        if w == "sql": return sql_is(c, *spec[1:4])
        if w == "regex": c = c.strip().split("\n")[-1].strip(); m = re.findall(r"""r?(['"])(.*)\1""", c); p = m[0][1] if m else c.strip("`/ "); return all(re.fullmatch(p, s) for s in spec[1]) and not any(re.fullmatch(p, s) for s in spec[2])
        if w == "cron": l = [y for y in c.replace("`", "").split("\n") if y.strip() and not y.strip().startswith("#")][0]; return any(K.cronset(l) == K.cronset(a) for a in spec[1:])
        if w == "fmt": m = re.findall(r"""(['"])(.*?%.*?)\1(?!\w)""", c); p = max((y[1] for y in m), key=len) if m else c.strip("`'\" "); D = [dt.datetime(2026, 1, 5, 14, 5), dt.datetime(2015, 2, 7, 4, 9, 3), dt.datetime(2022, 11, 30, 17, 5, 41)]; return any(all(d.strftime(p) == d.strftime(a) for d in D) for a in spec[1:])
        if w == "expr": return all(K.exprok(c, dict(expr=spec[1], seed=s)) for s in (3, 4))
        if w == "df": return frame_is(c, *spec[1:])
    except Exception: return False
def sets(files):
    """the questions of these files; the file name "everyday" stands for the 150 questions in everyday.py"""
    o = []
    for f in files:
        if f == "everyday": from everyday import A; o += [("everyday", k, q, s) for k, v in A.items() for q, s in v]; continue
        if f == "everyday2": from everyday2 import A2; o += [("everyday2", k, q, s) for k, v in A2.items() for q, s in v]; continue
        n = f.split("/")[-1][:-5]
        for k, v in json.load(open(f)).items():
            if k in SPEC[n]: assert len(v) == len(SPEC[n][k]); o += [(n, k, x if isinstance(x, str) else x["q"], s) for x, s in zip(v, SPEC[n][k])]
    return o
def check():
    """every check takes the right answer and refuses the answers to the other questions of its kind"""
    f = lambda s: {"number": lambda: "Answer: " + s[1], "letters": lambda: "Answer: " + s[1].upper(), "roman": lambda: "Answer: " + s[1], "word": lambda: "Answer: " + s[1].capitalize(), "sql": lambda: "```sql\n" + s[2] + ";\n```", "cron": lambda: s[1], "fmt": lambda: f'd.strftime("{s[1]}")', "expr": lambda: s[1], "df": lambda: s[3] if s[0] == "df" else ""}[s[0]]()
    bad = 0; rx = {"AB-1234": r"^[A-Z]{2}-\d{4}$", "ab12#": r"[a-z]+\d{2}#", ".123A": r"\.\d{3}[A-Z]", "12345": r"^\d{5}$", "AB-123": r"[A-Z]{2}-\d{3}", "abca.": r"[a-z]+[aeiou]\.", "K2041": r"[A-Z]\d{4}", "09:45": r"\d{2}:\d{2}", "notes.txt": r"[a-z]+\.txt", "#a3f0c9": r"#[0-9a-f]{6}", "bob": r"^[a-z]{3,8}$", "12.50": r"\d+\.\d{2}", "yes": r"(yes|no)!?", "AB 1": r"[A-Z]{2,3} \d{1,4}", "Paris": r"[A-Z][a-z]+", "ORD-12345": r"ORD-\d{5,}", "110001": r"[1-9]\d{5}", "1999": r"(19|20)\d{2}", "Ada Lovelace": r"[A-Z][a-z]+ [A-Z][a-z]+", "$5": r"\$\d+", "gray": r"gr[ae]y", "+12": r"\+\d{2,4}", "(3,14)": r"\(\d+,\d+\)", "abc": r"[abc]+", "A01": r"[A-F]\d{2}", "photo_12.jpg": r"photo_\d+\.(jpg|png)"}
    total = 0; same = lambda s, u: s[0] in ("word", "number") and (s[1] == u[1] if s[0] == "word" else abs(float(K.fractions.Fraction(s[1])) - float(K.fractions.Fraction(u[1]))) < 1e-6)
    for n in (*SPEC, "everyday", "everyday2"):
        I = sets([n if n.startswith("everyday") else f"data/{n}.json"]); total += len(I)
        for _, k, q, s in I:
            t = rx[s[1][0]] if s[0] == "regex" else f(s); ok = good(s, t, q); no = [u for m, k2, _, u in I if k2 == k and u != s and not same(s, u) and good(s, rx[u[1][0]] if u[0] == "regex" else f(u), q)]
            if not ok or no: bad += 1; print("CHECK FAILS", n, k, q, t, ok, no)
    print(f"{total} checks, {bad} with a fault")
def remark(f):
    """marks saved answers again"""
    O = json.load(open(f)); SP = {(n, q): s for n, k, q, s in sets(["everyday", "everyday2", "data/free.json", "data/free2.json"])}
    for b, r in O.items():
        for o in r: o["right"] = bool(good(SP[o["set"], o["q"]], o["answer"], o["q"]))
        for n in dict.fromkeys(o["set"] for o in r): R_ = [o for o in r if o["set"] == n]; print(f"{b}, {n}: {sum(o['right'] for o in R_)} of {len(R_)} right; own skill called {sum(bool(o['called']) and o['called'][1] == o['kind'] for o in R_)}", {k: sum(o["right"] for o in R_ if o["kind"] == k) for k in dict.fromkeys(o["kind"] for o in R_)})
    json.dump(O, open(f, "w"), ensure_ascii=False, indent=0)
if __name__ == "__main__":
    if sys.argv[1] == "check": check(); sys.exit()
    if sys.argv[1] == "remark": remark(sys.argv[2]); sys.exit()
    import os; out, files, banks, alone = sys.argv[1], [a for a in sys.argv[2:] if a.endswith(".json") or a.startswith("everyday")], [a[5:] for a in sys.argv[2:] if a.startswith("BANK=")], "alone" in sys.argv
    from ask import *
    I = sets(files); Q = [q for _, _, q, _ in I]; S = Small().slim(); F1 = [FIRST[KINDS[k][1]] + "\n\n" for _, k, _, _ in I]; O = json.load(open(out)) if os.path.exists(out) else {}
    for b in banks + (["alone"] if alone else []):
        if b == "alone": C = [None] * len(Q); A = Bank.say(type("B", (), dict(S=S, J=dict(skills=dict(layers=[]), facts={})))(), Q, C, F1)
        else: B = Bank(S, b); C = B.call(Q); A = B.say(Q, C, F1)
        O[b] = [dict(set=n, kind=k, q=q, called=c, answer=a, right=bool(good(s, a, q))) for (n, k, q, s), c, a in zip(I, C, A)]; json.dump(O, open(out, "w"), ensure_ascii=False, indent=0)
        for n in dict.fromkeys(i[0] for i in I): r = [o for o in O[b] if o["set"] == n]; print(f"{b}, {n}: {sum(o['right'] for o in r)} of {len(r)} right; own skill called {sum(bool(o['called']) and o['called'][1] == o['kind'] for o in r)}, wrong one {sum(bool(o['called']) and o['called'][1] != o['kind'] for o in r)}", {k: sum(o["right"] for o in r if o["kind"] == k) for k in dict.fromkeys(o["kind"] for o in r)}, flush=True)
    print("DONE")
