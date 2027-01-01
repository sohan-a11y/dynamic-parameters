"""A pocket calculator beside the small model. When it has written a sum of numbers and '=', the calculator writes the result. The model decides what to work out; the calculator only does the sum.
It also closes up letters: after "Together: p-r-c" and "Answer:" it writes prc, because the small model likes to lose one of two equal letters."""
import re, math, ast, operator, fractions
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: lambda a, b: fractions.Fraction(a) / fractions.Fraction(b), ast.Pow: lambda a, b: fractions.Fraction(a) ** int(b) if abs(b) < 12 and abs(a) < 10 ** 6 else 1 / 0, ast.USub: operator.neg, ast.UAdd: operator.pos}
def value(e):
    """the exact value of a sum such as (42 - 6)/3 + 1, or None"""
    e = e.replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**").replace("\\\\times", "*"); e = re.sub(r"(?<=\d),(?=\d\d\d(?!\d))", "", e); e = re.sub(r"(\d+)!", lambda m: str(math.factorial(int(m[1]))) if int(m[1]) <= 15 else "1/0", e); e = re.sub(r"(?<=[\d)])\s*\(", "*(", e)
    def go(n):
        if isinstance(n, ast.Expression): return go(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return fractions.Fraction(str(n.value))
        if isinstance(n, ast.BinOp): return OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp): return OPS[type(n.op)](go(n.operand))
        raise ValueError
    try: return fractions.Fraction(go(ast.parse(e.strip(), mode="eval")))
    except Exception: return None
TAIL_ = re.compile(r"(?:^|[=:\n(\s]|[A-Za-z]\s)((?:[-−]?\(*\s*\d[\d.,]*!?\s*\)*\s*[-+*/×÷−^]\s*)+(?:\(*\s*[-−]?\d[\d.,]*!?\s*\)*\s*(?:[-+*/×÷−^]\s*)?)+)\s*=\s?$")
def after_equals(text):
    """text written so far. If it ends with a sum and '=': (what the calculator writes, is it exact?), else None"""
    t = text[-160:].split("\n")[-1]; i = t.rstrip().endswith("=")
    if not i: return None
    b = t.rstrip()[:-1]; m = re.search(r"([\d\s.,()+\-*/×÷−^!]+)$", b)
    if not m: return None
    e = m[1].strip(" .,+*/×÷"); p = e.count("(") - e.count(")")
    while p < 0 and e.endswith(")"): e = e[:-1].strip(); p += 1
    while p > 0 and e.startswith("("): e = e[1:].strip(); p = e.count("(") - e.count(")")
    if p != 0 or not re.search(r"\d!?\)*\s*[-+*/×÷−^]\s*\(*\d|\d!", e): return None
    if re.search(r"[A-Za-z]\s*[-+*/×÷−^]?\s*$", b[:len(b) - len(m[1])]) and re.match(r"\s*[-+*/×÷^]", m[1]): return None      # the sum begins with a letter: not only numbers
    v = value(e)
    if v is None or abs(v) > 10 ** 12: return None
    if v.denominator == 1: return str(int(v)), True
    if re.fullmatch(r"[\d.,]+\s*[/÷]\s*[\d.,]+", e) and v > 1: return str(int(v)), False                        # a division that does not come out even: the whole part
    f = float(v)
    if "." in e and abs(round(f, 4) - f) < 1e-12: return repr(round(f, 4)), True
    return None
JOIN_ = re.compile(r"Together: ((?:[A-Za-z]{1,4}-)+[A-Za-z]{1,4})\s*\n+Answer:$")
def after_together(text): m = JOIN_.search(text); return m[1].replace("-", "") if m else None
class Pocket:
    """watches what each text writes. When the model begins to write the result of a sum, the right digits are put there"""
    def __init__(s, tok, n): s.tok, s.wait, s.force = tok, [None] * n, [[] for _ in range(n)]; s.used = 0; s.sign = {}
    def __call__(s, r, t, words):
        """t: the word that the model wants to write in text r; words: what stands there already. Returns the word that is written"""
        if s.force[r]: return s.force[r].pop(0)
        w = s.sign.get(t); w = s.sign.setdefault(t, s.tok.decode([t])) if w is None else w
        if s.wait[r] is not None and w.strip():
            a = s.wait[r]
            if a[0].isalpha() and w.strip()[0].isalpha() or not a[0].isalpha() and (w.strip()[0].isdigit() or (w.strip() in "-−" and a[0] == "-")): f = s.tok.encode(" " + a if a[0].isalpha() and w[0] == " " else a, add_special_tokens=False).ids; s.used += f[0] != t; t = f[0]; s.force[r] = f[1:]
            s.wait[r] = None; w = s.sign.setdefault(t, s.tok.decode([t]))
        if "=" in w: a = after_equals(s.tok.decode(words[-90:] + [t])); s.wait[r] = a and a[0]
        if ":" in w: s.wait[r] = after_together(s.tok.decode(words[-90:] + [t])) or s.wait[r]
        return t
if __name__ == "__main__":
    for t in ["(42 - 6)/3 + 1 =", "S = 14/2 * (6 + 42) =", "5064 ÷ 18 =", "283 * 18 =", "5064 - 5058 =", "1/T = 1/9 + 1/18 =", "n = (an - a1)/d + 1 =", "6! =", "n! / (r1! * r2!) = 720 / (2 * 2) =", "11.5 * 156 =", "11*30 + 10*0.5 =", "x = 5", "Number of terms n = (an - a1)/d + 1 = (220 - 17)/7 + 1 =", "9 + 5 =", "2 - 2 =", "S = 27/2 * (18 + 200) ="]: print(repr(t), "->", after_equals(t))
