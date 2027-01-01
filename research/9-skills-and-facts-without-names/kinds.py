"""Problems without names: many kinds of maths, code and other skills. Every kind is a small generator; every answer can be checked by a program.
Two sets of wordings: one for practice (0) and one for the test (1). The numbers, words and tables of a test problem never occur in practice (other seeds)."""
import ast, contextlib, datetime as dt, fractions, io, itertools, math, random, re, sqlite3, string
KINDS = {}
def kind(area, tail="steps"):
    def f(g): KINDS[g.__name__] = (area, tail, g); return g
    return f
FIRST = dict(steps="Solve this step by step, briefly. End with a line 'Answer:' and only the result.", code="Reply with only the code, nothing else.", short="Reply with only the answer, nothing else.")      # the instruction, the same for all problems of a sort
W = "apple river stone cloud window garden pencil rocket basket silver monkey ladder orange castle button planet bridge candle dragon engine forest guitar hammer island jacket kettle lemon market needle ocean pepper quilt rabbit saddle ticket umbrella violin walnut yellow zebra anchor blanket copper dinner elbow feather goblet harbor insect jungle kitchen lantern magnet notebook oyster parrot quarry ribbon shadow tunnel valley wagon barrel carpet desert falcon glacier helmet icicle jewel".split()
P1, P2 = W[:34], W[34:]                                                    # practice words, test words
def pick(r, a, t): return r.choice(a[1] if t else a[0])
N = lambda x: str(x)
# ---------------------------------------------------------------- maths
@kind("maths")
def product(r, t): a, b = r.randint(112, 989), r.randint(13, 98); return pick(r, (["What is {} × {}?", "Multiply {} by {}."], ["Work out {} times {}.", "Find the product of {} and {}."]), t).format(a, b), N(a * b)
@kind("maths")
def remainder(r, t): a, b = r.randint(1200, 9899), r.choice([7, 11, 12, 13, 14, 16, 17, 18, 19, 23]); return pick(r, (["What is the remainder when {} is divided by {}?", "Divide {} by {}. What is left over?"], ["If {} sweets are packed into bags of {}, how many sweets are left over?", "Compute {} mod {}."]), t).format(a, b), N(a % b)
@kind("maths")
def fraction(r, t):
    b, d = r.sample([4, 5, 6, 7, 8, 9, 10, 12, 15], 2); a, c = r.randint(1, b - 1), r.randint(1, d - 1); s = fractions.Fraction(a, b) + fractions.Fraction(c, d); return pick(r, (["What is {}/{} + {}/{}? Give a fraction in lowest terms.", "Add {}/{} and {}/{} and simplify the fraction."], ["One tank gets {}/{} of a litre and then {}/{} of a litre more. How many litres is that, as a simplified fraction?", "Simplify {}/{} + {}/{} to one fraction in lowest terms."]), t).format(a, b, c, d), f"{s.numerator}/{s.denominator}" if s.denominator > 1 else N(s.numerator)
@kind("maths")
def twoequations(r, t):
    x, y = r.randint(-9, 12), r.randint(-9, 12)
    while True:
        a, b, c, d = [r.choice([-5, -4, -3, -2, 2, 3, 4, 5, 6, 7]) for _ in range(4)]
        if a * d != b * c: break
    f = lambda p, q, e: f"{p}x {'+' if q > 0 else '-'} {abs(q)}y = {e}"; return pick(r, (["Solve: {} and {}. What is x?", "Two equations: {}; {}. Find x."], ["Find the value of x if {} and also {}.", "Given {} together with {}, what number is x?"]), t).format(f(a, b, a * x + b * y), f(c, d, c * x + d * y)), N(x)
@kind("maths")
def weekday(r, t): D = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]; a, n = r.randrange(7), r.randint(20, 400); return pick(r, (["Today is {}. Which day of the week will it be in {} days?", "It is {}. What weekday comes {} days later?"], ["A shop opens on a {}. On which weekday is it open for exactly {} days?", "If a trip starts on {}, on what day of the week is it {} days after the start?"]), t).format(D[a], n), D[(a + n) % 7]
@kind("maths")
def binary(r, t): n = r.randint(70, 500); return pick(r, (["Write {} in binary.", "Convert the number {} to base 2."], ["What does {} look like as a binary number?", "Give the base-2 form of {}."]), t).format(n), bin(n)[2:]
@kind("maths")
def base(r, t): n, b = r.randint(100, 900), r.choice([3, 5, 6, 7, 8]); s = ""; m = n
@kind("maths")
def percent(r, t):
    p = r.choice([40, 60, 80, 120, 150, 160, 200, 240, 250, 300, 360, 400]); a, b = r.choice([10, 15, 20, 25, 30, 40, 50]), r.choice([5, 10, 15, 20, 25, 30, 40]); v = round(p * (100 + a) * (100 - b) / 1e4, 2); return pick(r, (["A price of {} dollars goes up by {}% and then down by {}%. What is the new price in dollars?", "A coat costs {} dollars. The price is raised by {}% and then cut by {}%. What does it cost now?"], ["The rent is {} dollars. It rises by {}% and afterwards falls by {}%. How many dollars is it at the end?", "Start with {}, increase it by {}%, then decrease the result by {}%. What number do you get?"]), t).format(p, a, b), f"{v:g}"
@kind("maths")
def worktogether(r, t):
    a, b = r.sample([2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 15, 18, 20, 24, 30], 2); s = fractions.Fraction(a * b, a + b); return pick(r, (["One pump fills a pool in {} hours, another in {} hours. How many hours do both together need? Give a whole number or a fraction in lowest terms.", "Ann paints a room in {} hours and Ben in {} hours. How many hours do they need together? Give a whole number or a fraction in lowest terms."], ["A machine finishes an order in {} days, a second machine in {} days. In how many days do both machines finish it when they run side by side? Give a whole number or a fraction in lowest terms.", "Two taps fill a tub in {} and {} minutes. How many minutes with both taps open? Give a whole number or a fraction in lowest terms."]), t).format(a, b), f"{s.numerator}/{s.denominator}" if s.denominator > 1 else N(s.numerator)
@kind("maths")
def compound(r, t):
    while True:
        p, i, n = r.choice([100, 200, 400, 500, 800, 1000, 1600, 2000, 4000, 5000, 8000]), r.choice([5, 10, 15, 20, 25, 30, 50]), r.choice([2, 3]); v = fractions.Fraction(p) * fractions.Fraction(100 + i, 100) ** n
        if v.denominator == 1: break
    return pick(r, (["{} dollars grow by {}% every year. How many dollars are there after {} years?", "You save {} dollars at {}% compound interest a year. How much money is it after {} years?"], ["A town has {} people and grows by {}% each year. How many people live there after {} years?", "A debt of {} dollars increases by {}% per year. How large is it after {} years?"]), t).format(p, i, n), N(v.numerator)
@kind("maths")
def arrangements(r, t):
    w = r.choice(["BANANA", "LETTER", "BALLOON", "PEPPER", "COFFEE", "APPLE", "TATTOO", "KEEPER", "MAMMAL", "ERROR", "COCOA", "SEEDS"] if not t else ["ORDERED", "PUPPY", "CANCEL", "ACCESS", "TOMATO", "LEVEL", "GIGGLE", "PAPAYA", "NOODLE", "STREETS", "RADAR", "BUBBLE"]); v = math.factorial(len(w))
    for c in set(w): v //= math.factorial(w.count(c))
    return pick(r, (["In how many different ways can the letters of the word {} be arranged?", "How many different arrangements do the letters of {} have?"], ["How many distinct strings can you make with all the letters of {}?", "You shuffle the letter tiles of {}. How many different rows are possible?"]), t).format(w), N(v)
@kind("maths")
def series(r, t): a, d, n = r.randint(2, 20), r.randint(2, 9), r.randint(12, 40); z = a + (n - 1) * d; return pick(r, (["What is the sum of the numbers {}, {}, {}, ..., {}?", "Add up {} + {} + {} + ... + {}."], ["The rows of a hall have {}, {}, {}, and so on up to {} seats. How many seats are there in all?", "Find the total of the list {}, {}, {}, ..., {}."]), t).format(a, a + d, a + 2 * d, z), N(n * (a + z) // 2)
@kind("maths")
def timespan(r, t):
    a = r.randint(6 * 60, 13 * 60); n = r.randint(95, 620); b = a + n; f = lambda m: f"{m // 60}:{m % 60:02d}"; return pick(r, (["How many minutes are there from {} to {} on the same day?", "A film starts at {} and ends at {}. How many minutes does it last?"], ["A train leaves at {} and arrives at {}. How long is the ride in minutes?", "Someone works from {} until {}. How many minutes is that?"]), t).format(f(a), f(b)), N(n)
@kind("maths")
def clockangle(r, t): h, m = r.randint(1, 12), r.choice(range(0, 60, 10)); x = abs(30 * (h % 12) + m / 2 - 6 * m); x = min(x, 360 - x); return pick(r, (["What is the smaller angle between the hands of a clock at {}? Give the number of degrees.", "It is {}. How many degrees is the smaller angle between the two clock hands?"], ["A clock shows {}. Find the size of the smaller angle that its hands make, in degrees.", "At {}, how far apart are the hour hand and the minute hand, in degrees (the smaller angle)?"]), t).format(f"{h}:{m:02d}"), f"{x:g}"
@kind("maths")
def determinant(r, t): a = [[r.randint(-5, 6) for _ in range(3)] for _ in range(3)]; v = sum(a[0][i] * (a[1][(i + 1) % 3] * a[2][(i + 2) % 3] - a[1][(i + 2) % 3] * a[2][(i + 1) % 3]) for i in range(3)); return pick(r, (["What is the determinant of the matrix {}?", "Compute the determinant of {}."], ["Find det(A) for A = {}.", "The rows of a matrix are {}. What is its determinant?"]), t).format(a), N(v)
@kind("maths")
def lcm(r, t): a, b, c = [r.choice([4, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 24, 25, 28, 30]) for _ in range(3)]; return pick(r, (["What is the least common multiple of {}, {} and {}?", "Find the LCM of {}, {} and {}."], ["Three lights blink every {}, {} and {} seconds. They blink together now. After how many seconds do they blink together again?", "What is the smallest positive number that {}, {} and {} all divide?"]), t).format(a, b, c), N(math.lcm(a, b, c))
@kind("maths")
def order(r, t):
    while True:
        a, b, c, d, e = [r.randint(2, 15) for _ in range(5)]; f = r.randint(2, 6); s = r.choice([f"{a} - {b} * ({c} - {d}) + {e * f} / {f}", f"({a} + {b}) * {c} - {d} * {e}", f"{a * f} / {f} - ({b} - {c}) * {d} + {e}", f"{a} - ({b} - ({c} - {d} * {f})) + {e}"]); v = eval(s)
        if v == int(v): break
    return pick(r, (["What is {}?", "Calculate {}."], ["Evaluate the expression {}.", "Work out the value of {}."]), t).format(s.replace("*", "×")), N(int(v))
@kind("maths")
def quadratic(r, t):
    a, b = r.randint(-15, 15), r.randint(1, 16)
    while a >= b or a + b == 0: a = r.randint(-15, 15)
    p, q = -(a + b), a * b; s = f"x^2 {'+' if p > 0 else '-'} {abs(p)}x {'+' if q >= 0 else '-'} {abs(q)} = 0"; return pick(r, (["Solve {}. What is the larger solution?", "What is the larger root of {}?"], ["The equation {} has two solutions. Give the greater one.", "Find the biggest x for which {}."]), t).format(s), N(b)
@kind("maths")
def dice(r, t): n = r.randint(3, 11); k = 6 - abs(7 - n); s = fractions.Fraction(k, 36); return pick(r, (["Two dice are thrown. What is the probability that the sum is {}? Give a fraction in lowest terms.", "You roll two dice. How likely is a total of {}? Give a fraction in lowest terms."], ["With a pair of fair dice, what is the chance to get {} in total? Give a fraction in lowest terms.", "Two fair dice are rolled once. Find the probability of the sum {} as a simplified fraction."]), t).format(n), f"{s.numerator}/{s.denominator}"
# ---------------------------------------------------------------- code
SHOP = [("orders", ["customer", "city", "product"], ["amount", "price"]), ("trips", ["driver", "town", "vehicle"], ["distance", "fuel"]), ("sales", ["seller", "region", "item"], ["units", "revenue"])]; SHOP2 = [("exams", ["student", "school", "subject"], ["score", "minutes"]), ("matches", ["player", "club", "stadium"], ["goals", "fouls"]), ("harvests", ["farmer", "village", "crop"], ["weight", "days"])]
@kind("code", "code")
def sql(r, t):
    n, G, M = r.choice(SHOP2 if t else SHOP); g, h = r.sample(G, 2); m = r.choice(M); k = r.randint(40, 130); z = r.randint(2, 4); head = f"SQLite table {n}(id INTEGER, {', '.join(c + ' TEXT' for c in G)}, {', '.join(c + ' INTEGER' for c in M)}). Write one SQL query. "
    F = [(f"For each {g}, show the {g} and its row with the largest {m}: columns {g}, id.", f"SELECT {g}, id FROM {n} a WHERE {m} = (SELECT MAX({m}) FROM {n} b WHERE b.{g} = a.{g})"), (f"Show the id of every row whose {m} is above the average {m} of its own {g}.", f"SELECT id FROM {n} a WHERE {m} > (SELECT AVG({m}) FROM {n} b WHERE b.{g} = a.{g})"), (f"Which values of {g} have a total {m} above {k}? Show {g} and the total.", f"SELECT {g}, SUM({m}) FROM {n} GROUP BY {g} HAVING SUM({m}) > {k}"), (f"Show every {g} that occurs together with at least {z} different values of {h}. Column {g} only.", f"SELECT {g} FROM {n} GROUP BY {g} HAVING COUNT(DISTINCT {h}) >= {z}"), (f"Show the {z} values of {g} with the highest average {m}. Column {g} only, highest first.", f"SELECT {g} FROM {n} GROUP BY {g} ORDER BY AVG({m}) DESC LIMIT {z}"), (f"Show the second largest different value of {m}.", f"SELECT DISTINCT {m} FROM {n} ORDER BY {m} DESC LIMIT 1 OFFSET 1"), (f"Show id and the running total of {m} in the order of id.", f"SELECT id, SUM({m}) OVER (ORDER BY id) FROM {n}"), (f"What share of all {m} belongs to each {g}? Show {g} and the share as a number between 0 and 1.", f"SELECT {g}, SUM({m}) * 1.0 / (SELECT SUM({m}) FROM {n}) FROM {n} GROUP BY {g}")]
    q, a = r.choice(F); return head + q, dict(sql=a, table=(n, G, M), seed=r.randint(0, 10 ** 6), order="highest first" in q)
@kind("code", "code")
def regex(r, t):
    P = [("one capital letter", "[A-Z]", lambda: r2.choice(string.ascii_uppercase)), ("exactly {} digits", "\\d{{{}}}", None), ("one or more small letters", "[a-z]+", lambda: "".join(r2.choice(string.ascii_lowercase) for _ in range(r2.randint(1, 5)))), ("a hyphen", "-", lambda: "-"), ("a dot", "\\.", lambda: "."), ("an optional plus sign", "\\+?", lambda: r2.choice(["", "+"])), ("two to four capital letters", "[A-Z]{2,4}", lambda: "".join(r2.choice(string.ascii_uppercase) for _ in range(r2.randint(2, 4)))), ("a hash sign", "#", lambda: "#"), ("either 'cat' or 'dog'", "(?:cat|dog)", lambda: r2.choice(["cat", "dog"])), ("one vowel (a, e, i, o or u)", "[aeiou]", lambda: r2.choice("aeiou"))]; r2 = random.Random(r.random()); k = r.randint(3, 5); L = []; last = None
    while len(L) < k:
        x = r.choice(P)
        if x[0] == last: continue
        last = x[0]; n = r.randint(2, 6); L.append((x[0].format(n), x[1].format(n) if "{}" in x[0] else x[1], x[2] or (lambda n=n: "".join(r2.choice(string.digits) for _ in range(n)))))
    pat = "".join(x[1] for x in L); good = ["".join(x[2]() for x in L) for _ in range(12)]; bad = [s[1:] for s in good] + [s + r2.choice("aA1-") for s in good] + [s[:-1] for s in good] + [s.swapcase() for s in good]; bad = [s for s in bad if not re.fullmatch(pat, s)]; d = ", then ".join(x[0] for x in L)
    return pick(r, (["Write a regular expression (Python) that matches a whole string made of: {}.", "Give a Python regex for strings that consist of {}."], ["Which regular expression accepts exactly the strings built from {}? Use Python syntax.", "I need a Python regex. The full text must be: {}."]), t).format(d), dict(good=good, bad=bad, pat=pat)
@kind("code", "code")
def cron(r, t):
    DN = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]; h, m = r.randint(0, 23), r.choice([0, 5, 10, 15, 20, 30, 45, 50]); a, b = r.randint(6, 10), r.randint(14, 20); n = r.choice([5, 10, 15, 20, 30]); d = r.randint(1, 28); w = sorted(r.sample(range(7), 2)); k = r.choice([2, 3, 4, 6])
    q, c = r.choice([(f"at {h}:{m:02d} every {DN[w[0]]} and {DN[w[1]]}", f"{m} {h} * * {w[0]},{w[1]}"), (f"every {n} minutes during the hours from {a} to {b} on weekdays (Monday to Friday)", f"*/{n} {a}-{b} * * 1-5"), (f"at {h}:{m:02d} on day {d} of every month", f"{m} {h} {d} * *"), (f"at {h}:{m:02d} on the first day of every {k}{'rd' if k == 3 else 'nd' if k == 2 else 'th'} month, starting in January", f"{m} {h} 1 */{k} *"), (f"at minute {m} of every {k}{'rd' if k == 3 else 'nd' if k == 2 else 'th'} hour, starting at midnight", f"{m} */{k} * * *"), (f"at {h}:{m:02d} on weekends (Saturday and Sunday)", f"{m} {h} * * 0,6")])
    return pick(r, (["Write a cron schedule (five fields) for a job that runs {}.", "Give the cron expression with five fields for: {}."], ["Which five-field crontab entry starts a script {}?", "I want a cron line, only the five time fields, for something that happens {}."]), t).format(q), dict(cron=c)
@kind("code", "code")
def strftime(r, t):
    A = [["%d", "%m"], ["%d", "%b"], ["%d", "%B"], ["%b", "%d"], ["%B", "%d"], ["%m", "%d"], ["%j"], ["%B"], ["%b"]]; Y = ["%Y", "%y"]; H = ["%H:%M", "%H:%M:%S", "%I:%M %p", "%H%M", "%I %p"]; x = r.choice(A) + ([r.choice(Y)] if r.random() < .75 else [])
    if r.random() < .3: x = x[::-1] if x[-1][-1] in "yY" else x
    f = r.choice(["-", "/", ".", " ", "_", ""] if not any(z in ("%B", "%b") for z in x) else [" ", "-", ".", "/"]).join(x)
    if r.random() < .35: f = r.choice([r.choice(["%A", "%a"]) + r.choice([", ", " "]) + f, f + r.choice([" (%A)", ", %a"])])
    if r.random() < .5: f = f + r.choice([" ", ", ", " at ", "_"]) + r.choice(H)
    d = dt.datetime(r.randint(2001, 2029), r.randint(1, 12), r.randint(13, 28), r.randint(13, 23), r.randint(31, 59), r.randint(31, 59))
    return pick(r, (["In Python, d = datetime({}). Which format string for d.strftime gives '{}'?", "Python: d is datetime({}). Write the strftime format string that turns d into '{}'."], ["For d = datetime({}) in Python I want the text '{}'. What format string must I pass to strftime?", "Give the strftime format (Python) that prints datetime({}) as '{}'."]), t).format(d.strftime("%Y, %-m, %-d, %-H, %-M, %-S"), d.strftime(f)), dict(fmt=f, day=d.isoformat())
@kind("code")
def output(r, t):
    a = [r.randint(1, 20) for _ in range(r.randint(5, 7))]; k = r.randint(2, 4); s = r.choice(P2 if t else P1); u = r.choice(P2 if t else P1); c = r.choice([f"xs = {a}\nprint(xs[1::{k - 1 if k > 2 else 2}])", f"xs = {a}\nprint(sorted(xs, reverse=True)[:{k}])", f"n = 0\nfor x in {a}:\n    if x % {k} == 0:\n        n += x\nprint(n)", f"s = '{s}'\nprint(s[::-1][{k - 2}:{k + 1}])", f"s = '{s}'\nprint(s[-{k}:] + s[:{k}])", f"x = {r.randint(20, 90)}\nc = 0\nwhile x > 1:\n    x = x // 2\n    c += 1\nprint(c, x)", f"d = {{}}\nfor c in '{s}{u}':\n    d[c] = d.get(c, 0) + 1\nprint(max(d.values()))", f"a, b = {a[0]}, {a[1]}\nfor i in range({k}):\n    a, b = b, a + b\nprint(a, b)", f"xs = {a}\nprint([x - y for x, y in zip(xs, xs[1:])])"])
    f = io.StringIO()
    with contextlib.redirect_stdout(f): exec(c, {})
    return pick(r, (["What does this Python code print?\n{}\n", "Give the output of this Python program:\n{}\n"], ["Run this Python code in your head. What appears on the screen?\n{}\n", "Which text does the following Python script write?\n{}\n"]), t).format(c), dict(out=f.getvalue().strip())
@kind("code", "code")
def function(r, t):
    k, z = r.randint(2, 9), r.randint(2, 5); F = [(f"takes a list of numbers and returns the sum of the squares of those that are divisible by {z} and larger than {k}", lambda x: sum(v * v for v in x if v % z == 0 and v > k), "n"), (f"takes a list of numbers and returns every {z}th element, starting with the first, in reverse order", lambda x: x[::z][::-1], "n"), (f"takes a list of numbers and returns the length of the longest run of neighbouring elements that rise strictly", lambda x: max((len(list(1 for _ in g)) + 1 for v, g in itertools.groupby([a < b for a, b in zip(x, x[1:])]) if v), default=min(1, len(x))), "n"), (f"takes a list of words and returns a dictionary from word length to the words of that length in alphabetical order", lambda x: {n: sorted(w for w in x if len(w) == n) for n in {len(w) for w in x}}, "w"), (f"takes a list of numbers and returns the {z} largest different values, largest first", lambda x: sorted(set(x), reverse=True)[:z], "n"), (f"takes a list of numbers and returns a list with the average of each block of {z} neighbouring elements (sliding window)", lambda x: [sum(x[i:i + z]) / z for i in range(len(x) - z + 1)], "n"), (f"takes a string and returns it with every run of the same letter written as the letter and the length of the run, for example 'aaab' becomes 'a3b1'", lambda x: "".join(c + str(len(list(g))) for c, g in itertools.groupby(x)), "s"), (f"takes a list of numbers and moves all zeros to the end without changing the order of the others", lambda x: [v for v in x if v] + [0] * x.count(0), "0"), (f"takes a string and returns the letters that occur exactly {z - 1 if z > 2 else 2} times, sorted", lambda x: sorted(c for c in set(x) if x.count(c) == (z - 1 if z > 2 else 2)), "s"), (f"takes a list of numbers and returns the indices of all elements that are larger than both neighbours", lambda x: [i for i in range(1, len(x) - 1) if x[i] > x[i - 1] and x[i] > x[i + 1]], "n")]
    i = r.randrange(0, 10); d, g, ty = F[i]; r2 = random.Random(r.random()); mk = dict(n=lambda: [r2.randint(0, 30) for _ in range(r2.randint(6, 10))], w=lambda: r2.sample(P1 + P2, 6), s=lambda: "".join(r2.choice("abcd") * r2.randint(1, 3) for _ in range(5)), **{"0": lambda: [r2.choice([0, 0, 3, 5, 7, 9]) for _ in range(8)]})[ty]; T = [mk() for _ in range(6)]; return pick(r, (["Write a Python function f(x) that {}.", "Python: define f(x) so that it {}."], ["I need a function f(x) in Python. It {}.", "Implement f(x) in Python. The function {}."]), t).format(d), dict(tests=[(x, g(x)) for x in T], kind=i)
@kind("code", "code")
def expression(r, t):
    k, z = r.randint(3, 6), r.randint(2, 4); c = r.choice("aeirnt" if not t else "olsued"); V = "sum(x in 'aeiou' for x in w)"
    q, a = r.choice([(f"the words that are longer than {k} letters, sorted from Z to A", f"sorted([w for w in words if len(w) > {k}], reverse=True)"), (f"a dictionary from word to length, only for the words that contain the letter '{c}'", f"{{w: len(w) for w in words if '{c}' in w}}"), (f"the {z} words with the most vowels, most vowels first, ties in their original order", f"sorted(words, key=lambda w: -{V})[:{z}]"), (f"the key of d with the largest value", "max(d, key=d.get)"), (f"the keys of d whose value is above {k + 4}, in alphabetical order", f"sorted(x for x in d if d[x] > {k + 4})"), ("a dictionary with the keys and values of d swapped", "{v: x for x, v in d.items()}"), (f"the sum of every {z}th number in nums, starting with the first one", f"sum(nums[::{z}])"), ("the numbers of nums without repetitions, in the order in which they first appear", "list(dict.fromkeys(nums))"), (f"a list of pairs (position, number) for the numbers in nums that are smaller than {k + 5}", f"[(i, n) for i, n in enumerate(nums) if n < {k + 5}]"), (f"nums cut into lists of {z} neighbouring numbers each (the last one may be shorter)", f"[nums[i:i + {z}] for i in range(0, len(nums), {z})]"), ("the longest word, or the first of them if there are several", "max(words, key=len)"), (f"a string with the first letter of every word that ends with '{c}'", f"''.join(w[0] for w in words if w.endswith('{c}'))"), ("the running totals of nums as a list", "[sum(nums[:i + 1]) for i in range(len(nums))]"), (f"True if any number in nums can be divided by {k + 3}, otherwise False", f"any(n % {k + 3} == 0 for n in nums)")])
    return pick(r, (["Python: words is a list of words, nums a list of integers, d a dictionary from strings to integers. Write one expression that gives {}.", "Given words (list of strings), nums (list of integers) and d (dictionary from string to integer), write a single Python expression for {}."], ["In Python you have words (list of str), nums (list of int) and d (dict of str to int). Which one-line expression returns {}?", "One Python expression, please, with words (strings), nums (integers) and d (string to integer): {}."]), t).format(q), dict(expr=a, seed=r.randint(0, 10 ** 6))
@kind("code", "code")
def pandas(r, t):
    n, G, M = r.choice(SHOP2 if t else SHOP); g, h = r.sample(G, 2); m = r.choice(M); z = r.randint(2, 4); q, a = r.choice([(f"a Series with the total {m} of every {g}", f"df.groupby('{g}')['{m}'].sum()"), (f"the {g} with the highest average {m}", f"df.groupby('{g}')['{m}'].mean().idxmax()"), (f"the rows whose {m} is above the average {m} of their own {g}", f"df[df['{m}'] > df.groupby('{g}')['{m}'].transform('mean')]"), (f"a Series with the number of different values of {h} for every {g}", f"df.groupby('{g}')['{h}'].nunique()"), (f"a Series with the running total of {m} inside each {g}, in the order of the rows", f"df.groupby('{g}')['{m}'].cumsum()"), (f"the row with the largest {m} of every {g}", f"df.loc[df.groupby('{g}')['{m}'].idxmax()]"), (f"a Series with the share of every {g} in the whole {m}", f"df.groupby('{g}')['{m}'].sum() / df['{m}'].sum()"), (f"the {z} most frequent values of {g} as a list", f"df['{g}'].value_counts().head({z}).index.tolist()"), (f"a Series with the rank of every row by {m} (largest is 1, ties get the smallest rank)", f"df['{m}'].rank(ascending=False, method='min')"), (f"the rows of the groups of {g} that have at least {z} rows", f"df.groupby('{g}').filter(lambda x: len(x) >= {z})")])
    return pick(r, (["df is a pandas DataFrame with the columns id, {}. Write one expression that gives {}.", "pandas: df has the columns id, {}. One expression for {}."], ["You have a pandas DataFrame df (columns id, {}). Which single expression returns {}?", "Write a single pandas expression. The columns of df are id, {}. Result: {}."]), t).format(", ".join(G + M), q), dict(df=a, table=(n, G, M), seed=r.randint(0, 10 ** 6))
# ---------------------------------------------------------------- other skills
@kind("other")
def wordsort(r, t): w = r.sample(P2 if t else P1, r.randint(7, 9)); return pick(r, (["Sort these words alphabetically: {}", "Put the words in alphabetical order: {}"], ["Arrange the following words from A to Z: {}", "Give this list in dictionary order: {}"]), t).format(" ".join(w)) + ".", dict(words=sorted(w))
@kind("other")
def lastletters(r, t): w = r.sample(P2 if t else P1, r.randint(4, 6)); return pick(r, (["Take the last letter of each word in '{}' and join them.", "Join the last letters of the words '{}'."], ["What do you get when you write down the final letter of every word in '{}' in order?", "Concatenate the ending letters of these words: '{}'."]), t).format(" ".join(w)), dict(text="".join(x[-1] for x in w))
@kind("other")
def countletter(r, t): w = "".join(r.sample(P2 if t else P1, 2)); c = r.choice([x for x in sorted(set(w)) if w.count(x) > 1] or sorted(set(w))); return pick(r, (["How many times does the letter '{1}' occur in '{0}'?", "Count the letter '{1}' in the text '{0}'."], ["In '{0}', how often do you find the letter '{1}'?", "How many '{1}'s are there in '{0}'?"]), t).format(w, c), N(w.count(c))
@kind("other")
def backwards(r, t): w = r.choice(P2 if t else P1); return pick(r, (["Spell the word '{}' backwards.", "Write '{}' in reverse."], ["What is '{}' when its letters are read from right to left?", "Reverse the letters of '{}'."]), t).format(w), dict(text=w[::-1])
@kind("other")
def liars(r, t):
    n = r.sample(["Ada", "Ben", "Cleo", "Dan", "Eve", "Finn"] if not t else ["Gus", "Hana", "Ivo", "Jill", "Kai", "Lena"], 5); v = [r.random() < .5]; s = [f"{n[0]} {'tells the truth' if v[0] else 'lies'}."]
    for i in range(1, 5): says = r.random() < .5; v.append(says == v[-1]); s.append(f"{n[i]} says {n[i - 1]} {'tells the truth' if says else 'lies'}.")
    return pick(r, (["{} Does {} tell the truth? Answer yes or no.", "Everyone either always lies or always tells the truth. {} Is {} honest? Answer yes or no."], ["People here are either liars or truth-tellers. {} Is {} a truth-teller? Answer yes or no.", "{} Can we believe {}? Answer yes or no."]), t).format(" ".join(s), n[4]), "yes" if v[4] else "no"
@kind("other")
def swaps(r, t):
    n = ["Ada", "Ben", "Cleo", "Dan"] if not t else ["Gus", "Hana", "Ivo", "Jill"]; o = r.sample(P2 if t else P1, 4); h = dict(zip(n, o)); s = [f"{a} has the {b}" for a, b in h.items()]; m = []
    for _ in range(5): a, b = r.sample(n, 2); h[a], h[b] = h[b], h[a]; m.append(f"{a} and {b} swap")
    x = r.choice(n); return pick(r, (["{}. Then {}. What does {} have at the end?", "At first, {}. Then {}. Which thing does {} hold now?"], ["In the beginning {}. After that {}. What is in the hands of {} in the end?", "{}. Next, {}. Name the thing that {} has after all swaps."]), t).format(", ".join(s), ", then ".join(m), x), dict(text=h[x])
@kind("other")
def brackets(r, t):
    s, st = "", []; P = {"(": ")", "[": "]", "{": "}", "<": ">"}
    while len(s) < r.randint(10, 14) or len(st) < 2:
        if st and r.random() < .42: s += P[st.pop()]
        elif len(st) < 5: c = r.choice("([{<"); st.append(c); s += c
    return pick(r, (["Complete the brackets so that all are closed in the right order: {} Give only the missing closing brackets.", "Which closing brackets are missing at the end of {} ? Give them in the right order."], ["Some brackets are still open in {} . Write the closing brackets that must follow, in order.", "Finish this row so that every bracket is closed properly: {} . Give only the brackets that you add."]), t).format(" ".join(s)), dict(brackets="".join(P[c] for c in reversed(st)))
@kind("other")
def roman(r, t):
    n = r.randint(140, 3400); s, m = "", n
    for v, c in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")): s += c * (m // v); m %= v
    return pick(r, (["Write {} as a Roman numeral.", "What is {} in Roman numerals?"], ["How would the Romans write the number {}?", "Turn {} into a Roman numeral."]), t).format(n), dict(text=s, case=1)
@kind("other")
def shift(r, t): w = r.choice(P2 if t else P1); k = r.randint(1, 5); return pick(r, (["Move every letter of '{}' forward by {} places in the alphabet (z is followed by a).", "Encode '{}' with a Caesar shift of {}."], ["Replace each letter of '{}' by the letter that comes {} places later in the alphabet.", "Write '{}' in a Caesar cipher with shift {}."]), t).format(w, k), dict(text="".join(chr((ord(c) - 97 + k) % 26 + 97) for c in w))
del KINDS["base"], KINDS["dice"]
# ---------------------------------------------------------------- marking
# the kinds in which the small model is weak and the giant strong (measured on practice problems)
WEAK = ["remainder", "binary", "worktogether", "arrangements", "series", "clockangle", "sql", "regex", "cron", "strftime", "output", "expression", "pandas", "wordsort", "lastletters", "countletter", "swaps", "brackets", "roman", "shift"]
def final(x):
    """the line with the answer. If nothing stands after 'Answer:', the line before it counts"""
    x = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", x.replace("**", "").replace("$", "")); m = list(re.finditer(r"answer\s*:\s*", x, re.I))
    if m: z = x[m[-1].end():].strip().split("\n")[0].strip(); return z if z else ([l for l in x[:m[-1].start()].split("\n") if l.strip()] or [""])[-1].strip()
    return ([l for l in x.split("\n") if l.strip()] or [""])[-1].strip()
def numbers(s):
    s = re.sub(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", re.sub(r"(?<=\d),(?=\d\d\d)", "", s).replace("−", "-").replace("\\", "")); o = []
    for z in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?|(?<=[=(])-?\d+(?:\.\d+)?", s):
        try: o.append(float(fractions.Fraction(z.replace(" ", ""))))
        except Exception: pass
    return o
def numberok(z, a, q):
    """the right number stands in the line with the answer, and every other number there is one from the question"""
    v = float(fractions.Fraction(a)); n = numbers(z.split("=")[-1] if "=" in z and numbers(z.split("=")[-1]) else z); given = numbers(q); return any(abs(x - v) < 5e-3 for x in n) and all(abs(x - v) < 5e-3 or any(abs(x - y) < 1e-9 for y in given) for x in n)
def codeof(x): m = re.findall(r"```(?:\w+)?\n?(.*?)```", x, re.S); return (m[0] if m else x.split("```")[-1] if "```" in x else x).strip()
def rows(q, a):
    n, G, M = a["table"]; r = random.Random(a["seed"]); c = sqlite3.connect(":memory:"); c.execute(f"CREATE TABLE {n}(id INTEGER, {', '.join(g + ' TEXT' for g in G)}, {', '.join(m + ' INTEGER' for m in M)})")
    for i in range(24): c.execute(f"INSERT INTO {n} VALUES ({', '.join('?' * (1 + len(G) + len(M)))})", [i + 1] + [f"{g[0]}{r.randint(1, 5)}" for g in G] + [r.randint(1, 40) for _ in M])
    t = [0]; c.set_progress_handler(lambda: t.__setitem__(0, t[0] + 1) or t[0] > 2000, 1000); z = [tuple(round(v, 6) if isinstance(v, float) else v for v in w) for w in c.execute(q).fetchall()]; return z if a["order"] else sorted(z, key=str)
def field(s, lo, hi, sun=False):
    o = set()
    for p in s.split(","):
        a, _, k = p.partition("/"); k = int(k or 1)
        if a == "*": x, y = lo, hi
        elif "-" in a: x, y = map(int, a.split("-"))
        else: x = int(a); y = hi if "/" in p else x
        o |= {v % 7 if sun else v for v in range(x, y + 1, k)}
    return o
def cronset(s): f = re.sub(r"\b(sun|mon|tue|wed|thu|fri|sat)\b", lambda m: str("sun mon tue wed thu fri sat".split().index(m[1].lower())), s, flags=re.I).split()[:5]; return [field(f[0], 0, 59), field(f[1], 0, 23), field(f[2], 1, 31), field(f[3], 1, 12), field(f[4], 0, 6, True)]
SAFE = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in "abs all any bool dict enumerate filter float int isinstance len list map max min range reversed round set sorted str sum tuple zip next iter ord chr divmod Exception ValueError IndexError KeyError StopIteration".split()}
def runf(code, tests):
    import signal
    def imp(n, *a, **k):
        if n.split(".")[0] in ("collections", "itertools", "re", "math", "typing", "functools", "heapq", "string", "operator", "statistics", "numpy", "bisect"): return __import__(n, *a, **k)
        raise ImportError(n)
    g = {"__builtins__": dict(SAFE, __import__=imp, print=lambda *a, **k: None, __build_class__=__build_class__), "__name__": "x"}
    def stop(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, stop); signal.alarm(3)
    try:
        exec(compile(code, "f", "exec"), g); return all((lambda o: o == y or (isinstance(y, list) and list(o) == y) or (isinstance(y, float) and abs(o - y) < 1e-6) or (isinstance(y, list) and y and isinstance(y[0], float) and len(o) == len(y) and all(abs(p - q) < 1e-6 for p, q in zip(o, y))))(g["f"](x if isinstance(x, str) else list(x))) for x, y in tests)
    finally: signal.alarm(0)
def last(c): c = [l for l in c.strip().split("\n") if l.strip() and not l.strip().startswith(("#", "import", "from"))]; c = "\n".join(c); m = re.match(r"^(?:[a-z_]\w*\s*=\s*)(?!=)(.*)$", c, re.S); c = m[1] if m else c; m = re.match(r"^print\((.*)\)$", c, re.S); return m[1] if m else c
def timed(f, s=4):
    import signal
    def stop(*_): raise TimeoutError
    signal.signal(signal.SIGALRM, stop); signal.alarm(s)
    try: return f()
    finally: signal.alarm(0)
def exprok(c, a):
    r = random.Random(a["seed"]); c = last(c); g = {"__builtins__": dict(SAFE)}; import collections as co; g.update(itertools=itertools, collections=co, Counter=co.Counter, defaultdict=co.defaultdict, re=re, math=math)
    for _ in range(5):
        e = dict(words=r.sample(W, 9), nums=[r.randint(1, 20) for _ in range(9)], d={w: v for w, v in zip(r.sample(W, 6), r.sample(range(1, 20), 6))}); x = timed(lambda: eval(c, dict(g, **e))); y = eval(a["expr"], dict(g, **e))
        if isinstance(y, list) and not isinstance(x, (str, dict, set)): x = list(x)
        if isinstance(y, list) and y and isinstance(y[0], tuple): x = [tuple(v) for v in x]
        if x != y or type(x) is not type(y): return False
    return True
def frameok(c, a):
    import pandas as pd, numpy as np, warnings; warnings.simplefilter("ignore"); n, G, M = a["table"]; c = last(c)
    for j in range(2):
        r = random.Random(a["seed"] + j); df = pd.DataFrame([[i + 1] + [f"{g[0]}{r.choice([1, 1, 2, 2, 2, 3, 4, 4, 5])}" for g in G] + [r.randint(1, 60) for _ in M] for i in range(24)], columns=["id"] + G + M); g = {"__builtins__": dict(SAFE), "pd": pd, "np": np}; x = timed(lambda: eval(c, dict(g, df=df.copy()))); y = eval(a["df"], dict(g, df=df.copy()))
        if isinstance(y, pd.DataFrame):
            if not isinstance(x, pd.DataFrame) or "id" not in x.reset_index().columns or sorted(x.reset_index()["id"]) != sorted(y["id"]): return False
        elif isinstance(y, pd.Series):
            if isinstance(x, pd.DataFrame) and x.shape[1] == 1: x = x.iloc[:, 0]
            if not isinstance(x, pd.Series) or len(x) != len(y) or not np.allclose(x.sort_index().astype(float), y.sort_index().astype(float)): return False
        elif isinstance(y, list):
            vc = df[a["df"].split("'")[1]].value_counts(); x = list(x)
            if len(x) != len(y) or sorted(vc[v] for v in x) != sorted(vc[v] for v in y) or len(set(x)) != len(x): return False
        elif not (isinstance(x, str) and x == y): return False
    return True
def right(k, a, x, q=""):
    """is the answer x to a problem of kind k with the solution a right?"""
    try:
        if isinstance(a, str):
            z = final(x)
            if k == "weekday": return re.findall(r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", z.lower())[-1:] == [a.lower()]
            if a in ("yes", "no"): return re.findall(r"\b(yes|no)\b", z.lower())[:1] == [a]
            if k == "binary": return re.findall(r"[01]{4,}", z.replace(" ", ""))[-1:] == [a]
            return numberok(z, a, q)
        if "words" in a: return [w for w in re.findall(r"[a-z]+", final(x).lower())] == a["words"]
        if "text" in a: z = final(x); return a["text"] in re.findall(r"\b[A-Z]+\b", z) if a.get("case") else a["text"] in re.findall(r"[a-z]+", z.lower()) or a["text"] == re.sub(r"[^a-z]", "", z.lower())
        if "brackets" in a: return re.sub(r"[^)\]}>]", "", final(x)) == a["brackets"] and not re.search(r"[(\[{<]", final(x))
        if "out" in a:
            f = lambda t: re.sub(r"[`'\"]", "", t).strip(" ."); z, y = f(final(x)), f(a["out"]); return z.replace(" ", "") == y.replace(" ", "") or (y.replace(" ", "") in z.replace(" ", "") if "[" in y else re.search(rf"(?<![\w,-]){re.escape(y)}$", z) is not None and not re.search(rf"\d\s+{re.escape(y)}$", z) if " " not in y else z.endswith(y))
        c = codeof(x)
        if "sql" in a: q = c.strip().rstrip(";").split(";")[0]; return q.lower().lstrip().startswith(("select", "with")) and rows(q, a) == rows(a["sql"], a)
        if "good" in a:
            c = c.strip().split("\n")[-1].strip(); m = re.findall(r"""r?(['"])(.*)\1""", c); p = m[0][1] if m else c.strip("`/ "); return all(re.fullmatch(p, s) for s in a["good"]) and not any(re.fullmatch(p, s) for s in a["bad"])
        if "cron" in a: l = [y for y in c.replace("`", "").split("\n") if y.strip() and not y.strip().startswith("#")][0]; return cronset(l) == cronset(a["cron"])
        if "fmt" in a: m = re.findall(r"""(['"])(.*?%.*?)\1(?!\w)""", c); p = max((y[1] for y in m), key=len) if m else c.strip("`'\" "); D = [dt.datetime.fromisoformat(a["day"]), dt.datetime(2015, 2, 7, 4, 9, 3), dt.datetime(2022, 11, 30, 17, 5, 41)]; return all(d.strftime(p) == d.strftime(a["fmt"]) for d in D)
        if "tests" in a: return bool(runf(c, a["tests"]))
        if "expr" in a: return exprok(c, a)
        if "df" in a: return frameok(c, a)
    except Exception: return False
def problems(k, n, test, seed=0):
    """n different problems of one kind"""
    r = random.Random(f"{k} {int(test)} {seed}"); o, seen = [], set(); z = 0
    while len(o) < n and z < 50 * n:
        z += 1; q, a = KINDS[k][2](r, test)
        if q not in seen: seen.add(q); o.append(dict(kind=k, q=FIRST[KINDS[k][1]] + "\n\n" + q.strip(), ask=q.strip(), first=FIRST[KINDS[k][1]] + "\n\n", a=a))
    return o
if __name__ == "__main__":
    for k in KINDS: p = problems(k, 40, True); print(f"{k:14s} {len(p)} | {p[0]['q'][:230]!r} | {str(p[0]['a'])[:80]}")
