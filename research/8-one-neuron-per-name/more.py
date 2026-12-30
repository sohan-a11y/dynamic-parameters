"""Can the small model USE a called neuron, or only repeat an answer? Tests in forms that were never taught. Only facts that the big model knew and the small one did not (standard wording) are used, except where stated.
Step 4. usage: more.py tag neurons n,many,land,code"""
import json, random; from small import *; from exam_items import *
a = sys.argv; tag, nn = a[1], a[2]; which = [int(z) for z in a[3].split(",")]; t0 = time.time(); S = Net(); I = items(*which); B = torch.load(f"out/neurons_{nn}.pt"); said = load_said(tag, S); row = {m: r for r, m in enumerate(B["names"])}
E0 = json.load(open(f"out/exam_{nn}.json")); alone = {x["k"]: x["ok_alone"] for x in E0 if x["w"] == 0}; K = [k for k in range(len(I)) if said[k]["right"] and not alone[k]]; R = random.Random(5); OUT = {}; ans = lambda k: S.tok.decode(said[k]["words"]).strip(); print("facts only the big model knew:", len(K), flush=True)
def job(text, ks, call=True):
    p, z = places(S, text, [I[k]["sub"] for k in ks]); return (p, [(x, B["V"][row[I[k]["sub"]]]) for x, k in zip(z, ks)] if call else [])
def test(name, L, most=12):
    """L: [(text, [facts], check(answer) -> bool)]"""
    if not L: return
    A = talk(S, [job(t, k, False) for t, k, _ in L], most=most); C = talk(S, [job(t, k) for t, k, _ in L], l=B["l"], most=most); r = [(c(x), c(y)) for (_, _, c), x, y in zip(L, A, C)]; m = len(L); OUT[name] = dict(n=m, alone=sum(x for x, _ in r), called=sum(y for _, y in r), rows=[(t, x, y, bool(p), bool(q)) for (t, _, _), x, y, (p, q) in zip(L, A, C, r)])
    print(f"{name:52s} small alone {OUT[name]['alone']}/{m}   with called neuron {OUT[name]['called']}/{m}   {time.time()-t0:.0f}s", flush=True); json.dump(OUT, open(f"out/more_{nn}.json", "w"), ensure_ascii=False, indent=0)
q = lambda k, w: I[k]["forms"][w].replace("{}", I[k]["sub"]); ok = lambda k: (lambda t: hit(t, I[k]["ans"])); PEOPLE = {"director", "producer", "screenwriter", "composer", "author", "father", "mother"}
test("short answer, new wording", [(PRE + q(k, 1) + POST, [k], ok(k)) for k in K])
test("normal chat, no instruction", [(PRE + q(k, 2) + END, [k], ok(k)) for k in K], most=40)
W = {"Spanish": (" Responde solo con la respuesta.", {"director": "¿Quién dirigió {}?", "producer": "¿Quién produjo {}?", "screenwriter": "¿Quién escribió el guion de {}?", "composer": "¿Quién compuso la música de {}?", "author": "¿Quién escribió {}?", "father": "¿Quién es el padre de {}?", "mother": "¿Quién es la madre de {}?"}),
 "French": (" Réponds seulement par la réponse.", {"director": "Qui a réalisé {} ?", "producer": "Qui a produit {} ?", "screenwriter": "Qui a écrit le scénario de {} ?", "composer": "Qui a composé la musique de {} ?", "author": "Qui a écrit {} ?", "father": "Qui est le père de {} ?", "mother": "Qui est la mère de {} ?"}),
 "German": (" Antworte nur mit der Antwort.", {"director": "Wer hat bei {} Regie geführt?", "producer": "Wer hat {} produziert?", "screenwriter": "Wer hat das Drehbuch zu {} geschrieben?", "composer": "Wer hat die Musik zu {} komponiert?", "author": "Wer hat {} geschrieben?", "father": "Wer ist der Vater von {}?", "mother": "Wer ist die Mutter von {}?"})}
for lang, (ins, P) in W.items(): test(f"asked in {lang} (never taught)", [(PRE + P[I[k]["prop"]].replace("{}", I[k]["sub"]) + ins + END, [k], ok(k)) for k in K if I[k]["prop"] in P])
def other(k):
    c = [x for x in I if x["prop"] == I[k]["prop"] and x["sub"] != I[k]["sub"] and not hit(x["obj"], I[k]["ans"]) and not hit(ans(k), x["ans"])]; return R.choice(c)["obj"] if c else None
two = [(k, other(k)) for k in K if I[k]["prop"] in PEOPLE | {"capital", "country", "place of birth"}]; two = [(k, o) for k, o in two if o]
def pick(k, o): A = ans(k); x = [A, o]; R.shuffle(x); return (PRE + q(k, 0) + f" Choose one: {x[0]} or {x[1]}." + POST, [k], lambda t: hit(t, [A]) and not hit(t, [o]))
test("choose between two answers (half right by luck)", [pick(k, o) for k, o in two])
rel = {"screenwriter": "screenwriter", "director": "director", "producer": "producer", "composer": "composer", "author": "author", "father": "father", "mother": "mother", "capital": "capital"}
yn = [(k, o) for k, o in two if I[k]["prop"] in rel]; ask = lambda k, z: PRE + f"Is {z} the {rel[I[k]['prop']]} of {I[k]['sub']}? Reply with only yes or no." + END
test("is it this person? (true, answer yes)", [(ask(k, ans(k)), [k], lambda t: plain(t).strip().startswith("yes")) for k, o in yn]); test("is it this person? (false, answer no)", [(ask(k, o), [k], lambda t: plain(t).strip().startswith("no")) for k, o in yn])
low = lambda s: s[0].lower() + s[1:]; pr = [k for k in K if I[k]["prop"] in PEOPLE]; R.shuffle(pr); prs = [(x, y) for x, y in zip(pr[::2], pr[1::2]) if I[x]["sub"] != I[y]["sub"] and I[x]["sub"] not in I[y]["sub"] and I[y]["sub"] not in I[x]["sub"]]
test("two names in one question (two neurons, both right)", [(PRE + q(x, 0) + " And " + low(q(y, 0)) + " Reply with only the two answers." + END, [x, y], lambda t, x=x, y=y: hit(t, I[x]["ans"]) and hit(t, I[y]["ans"])) for x, y in prs], most=28)
test("two steps: capital of the country where it is", [(PRE + f"What is the capital of the country where {I[k]['sub']} is?" + POST, [k], lambda t, k=k: hit(t, I[k]["capital"])) for k in K if I[k]["set"] == "land"])
L = [k for k in K if I[k]["set"] == "land"]
if L: T = talk(S, [(S.enc(PRE + f"{I[k]['sub']} is in {I[k]['obj']}. What is the capital of the country where {I[k]['sub']} is?" + POST), []) for k in L]); print("   for comparison, the fact written into the question:", sum(hit(t, I[k]["capital"]) for t, k in zip(T, L)), "of", len(L), flush=True); OUT["two steps, fact written in the question"] = dict(n=len(L), called=sum(hit(t, I[k]["capital"]) for t, k in zip(T, L)))
KC = [k for k in K if I[k]["set"] == "code"]
def imp(k): n, m = I[k]["sub"], I[k]["obj"]; return lambda t: bool(re.search(rf"\bfrom\s+{m}\s+import\s+.*\b{re.escape(n)}\b|\bimport\s+{m}\b", t))
test("write code: the import line for a function", [(PRE + f"Write the Python line that imports {I[k]['sub']} from the standard library. Reply with only the code." + END, [k], imp(k)) for k in KC], most=24)
# side effects: other facts about the same names, never taught; every name that has a neuron
by = table(); S_ = collections.defaultdict(list); [S_[s].append(x) for (s, p), x in by.items()]; F_ = {}
for (s, p), x in by.items(): F_.setdefault((x["subj"], p), s)
taught = {(x["sub"], x["prop"]) for x in I}; O = []
for k, x in enumerate(I):
    s = F_.get((x["sub"], x["prop"]))
    for y in S_.get(s, []) if s else []:
        if (y["subj"], y["prop"]) not in taught and y["question"].count(y["subj"]) == 1: taught.add((y["subj"], y["prop"])); O.append((PRE + y["question"] + POST, [k], lambda t, y=y: hit(t, y["ans"])))
test("OTHER facts about the same names (not taught)", O)
if O: r = OUT["OTHER facts about the same names (not taught)"]["rows"]; print("   of those the small model knew alone, still right:", sum(1 for z in r if z[3] and z[4]), "of", sum(1 for z in r if z[3]), flush=True)
U = list(dict.fromkeys(x["sub"] for x in I)); one = {x["sub"]: k for k, x in reversed(list(enumerate(I)))}; test("repeat a sentence with the name in it", [(PRE + f"Repeat this sentence exactly: I talked about {m} with a friend yesterday." + END, [one[m]], lambda t, m=m: plain(f"I talked about {m} with a friend yesterday").split() == plain(t).split()) for m in U[:120]], most=40)
