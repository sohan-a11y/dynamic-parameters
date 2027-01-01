"""Better calling of skills in everyday words. Compares keys made from practice tasks only with keys that also saw everyday wordings (written by the small model itself), and tries a second look for skills.
usage: keydev.py states | judge        (reads the questions; the second look)"""
from keys import *
import free_exam as FE
BANK_ = ["remainder", "worktogether", "series", "clockangle", "sql", "regex", "cron", "strftime", "expression", "pandas", "lastletters", "countletter", "swaps", "roman", "shift"]
SAME = [("What is 15% of 80?", "A shirt costs 60 euros and gets 20% cheaper. How much is taken off?", "yes"), ("What is 15% of 80?", "How many percent of the people live in towns?", "no"), ("How many minutes are there from 8:15 to 10:40?", "My shift begins at 7:30 and ends at 15:10. How long do I work?", "yes"), ("Write a Python function f(x) that reverses a string.", "Why is the language Python called Python?", "no"), ("What is the area of a circle with radius 4?", "What is the circumference of a circle with radius 4?", "no"), ("Write a Python function f(x) that reverses a string.", "How do I turn a word around in Python? I need a function f(x).", "yes"), ("Spell the word 'garden' backwards.", "Sort these words by their length: garden, sun, river.", "no")]
ask_same = lambda a, b: f"Task 1: {a}\nTask 2: {b}\n\nIs task 2 the same kind of task as task 1, only with other words, names or numbers, so that the same method solves it? Reply yes or no."
def sets_():
    RW = json.load(open("out/rw1.json")); R = random.Random(8); o = {}
    o["practice"] = [(k, p["ask"]) for k in WEAK for p in problems(k, 12, False, 2)]
    W = {k: [t for q, v in RW.items() if q.split("|", 1)[0] == k for t in v[:1]] for k in BANK_}; o["said again"] = [(k, t) for k in BANK_ for t in R.sample(W[k], min(20, len(W[k])))]
    o["by hand"] = [(k, q) for _, k, q, _ in FE.sets(["everyday", "data/free.json", "data/free2.json"])]; o["exam form"] = [(k, p["ask"]) for k in BANK_ for p in problems(k, 10, True)]
    o["nothing"] = [("-", q) for q in json.load(open("data/free.json"))["nothing"]]; o["other kinds"] = [("-", p["ask"]) for k in KINDS if k not in BANK_ for p in problems(k, 12, True)]; o["quiz"] = [("-", q) for q in general()[1][:400]]; o["word problems"] = [("-", q.strip()) for q in pd.read_parquet(D_ + "gsm_test.parquet").question[200:350]]; return o
if __name__ == "__main__":
    S = Small().slim(); t0 = time.time(); O = sets_(); print({k: len(v) for k, v in O.items()}, flush=True)
    if sys.argv[1] == "states": torch.save(dict(items=O, X={k: raw(S, [q for _, q in v]) for k, v in O.items()}), "out/keydev.pt"); print(f"DONE {time.time()-t0:.0f}s")
    if sys.argv[1] == "judge":
        import judge2 as J; J.EX = SAME; J.WAYS2["skill"] = (ask_same, True); D = torch.load("out/keydev_top.pt"); Y = J.yes(S, D["pairs"], "skill"); torch.save(dict(D, yes=Y), "out/keydev_yes.pt"); print(f"DONE {len(Y)} pairs {time.time()-t0:.0f}s")
