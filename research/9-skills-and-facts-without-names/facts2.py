"""Facts without a name. The meaning of the question is the key: the small model's own state after it has read the question. SET is the name of a set of questions with the giant's answers (tofacts.py).
facts2.py words SET                                       the small model writes three new wordings of every question
facts2.py keys SET                                        which state finds the right question again, asked in other words, among all questions of the set and hundreds of others
facts2.py press out SET place(q|p) layer steps lr         one new neuron for every question that the small model answers differently from the giant; it acts at the last word of the question (q) or of the prompt (p)
facts2.py test out SET                                    the questions in the same and in other words: small model alone, with the called neuron, and the giant"""
from writer import *; from learn2 import *; import pandas as pd, random, gc
HERE = "/home/claude/skill"; SHORT = "Reply with only the answer, nothing else.\n\n"; PICK = "Reply with only the right option, copied word for word, nothing else.\n\n"
def sciq(n, seed=5, skip=0):
    d = pd.read_parquet(f"{HERE}/data/sciq_train.parquet"); r = random.Random(seed); K = list(range(len(d))); r.shuffle(K); o, seen = [], set()
    for k in K:
        q, a = d.question[k].strip(), d.correct_answer[k].strip()
        if q.lower() in seen or not q.endswith("?") or len(q) > 160 or a.lower() in q.lower() or len(a) < 3: continue
        seen.add(q.lower()); w = [a, d.distractor1[k].strip(), d.distractor2[k].strip(), d.distractor3[k].strip()]; r.shuffle(w); o.append(dict(q=q[0].upper() + q[1:], ans=[a], pick=w))
        if len(o) == n + skip: break
    return o[skip:]
def trivia(n, seed=5, skip=0):
    """questions of a pub quiz (TriviaQA) without any name in them: no word but the first begins with a capital letter, and the first is an ordinary word"""
    d = pd.read_parquet(f"{HERE}/data/trivia_val.parquet"); K = list(range(len(d))); random.Random(seed).shuffle(K); o, seen = [], set(); ok = set("what which where how in who when if on at the a an of to from by for with during according under after before between by whose why".split())
    for k in K:
        q, a = d.question[k].strip(), d.answer[k]; w = re.findall(r"[A-Za-z][\w'’-]*", q)
        if not w or not q.endswith("?") or not 25 < len(q) < 150 or w[0].lower() not in ok or any(x[0].isupper() for x in w[1:] if x != "I") or re.search(r"\d{3,}|['\"“”‘]", q) or q.lower() in seen: continue
        seen.add(q.lower()); o.append(dict(q=q[0].upper() + q[1:], ans=list(dict.fromkeys([a["value"]] + [z for z in a["aliases"] if len(z) > 1])), pick=None))
        if len(o) == n + skip: break
    return o[skip:]
def load(S_): return json.load(open(f"out/facts_{S_}.json"))
def ways(S_): return [json.loads(l) for l in open(f"{HERE}/data/{S_}_ways.jsonl")]
ASKS = ["Say this question in completely different words, but ask for exactly the same thing. Do not give the answer. Write only the new question.\n\n{}", "Someone asks a friend this in everyday language, starting with 'Do you know' or 'Tell me'. Write only what the person says. It must ask for exactly the same thing. Do not give the answer.\n\n{}", "Turn this question around: change the order of its parts and use other words where you can. Do not give the answer. Write only the new question.\n\n{}"]
def prompt(S, q, first=SHORT):
    """word numbers of the prompt, place of the last word of the question"""
    a, b, c = S.enc(PRE + first), S.enc(q), S.enc(POST); return a + b + c, len(a) + len(b) - 1
def states(S, Q, L, first=""):
    """[question, layer, kind of key]: mean over the question, its last word, the last word of the prompt"""
    P = [prompt(S, q, first) for q in Q]; h = len(S.enc(PRE + first)); out = [None] * len(Q); O = sorted(range(len(Q)), key=lambda k: len(P[k][0])); CS = S.cs(4096)
    for a in range(0, len(O), 64):
        K = O[a:a + 64]; T = max(len(P[k][0]) for k in K); x = S.emb[torch.tensor([P[k][0] + [0] * (T - len(P[k][0])) for k in K])].float(); mk = torch.ones(T, T, dtype=torch.bool).tril()[None, None]; H = [[] for _ in K]
        for i in range(max(L) + 1):
            x = S.layer(i, x, [c[:T] for c in CS], mk)
            if i in L: [H[r].append(torch.stack([x[r, h:P[k][1] + 1].mean(0), x[r, P[k][1]], x[r, len(P[k][0]) - 1]])) for r, k in enumerate(K)]
        for r, k in enumerate(K): out[k] = torch.stack(H[r]).half()
    return torch.stack(out).float()
if __name__ == "__main__":
    a = sys.argv + [""] * 6; t0 = time.time()
    if a[1] == "words":
        R = load(a[2]); S = Small().slim(); O = S.gen([S.prompt(t.format(x["q"])) for x in R for t in ASKS], most=60, batch=160, info=True); W = [[S.text(o).strip().strip('"').split("\n")[0] for o, _ in O[k * 3:k * 3 + 3]] for k in range(len(R))]; open(f"{HERE}/data/{a[2]}_ways.jsonl", "w").write("".join(json.dumps(w, ensure_ascii=False) + "\n" for w in W))
        for x, w in list(zip(R, W))[:12]: print(x["q"], "|", x["ans"][0], "|", w)
        print(f"DONE {time.time()-t0:.0f}s")
    if a[1] == "keys":
        R = load(a[2]); n = len(R); W = ways(a[2]); have = {x["q"] for x in R}; more = [x["q"] for x in trivia(5000) + sciq(600) if x["q"] not in have]; S = Small().slim(); L = list(range(6, 26, 2)); A = states(S, [x["q"] for x in R] + more, L); B = [states(S, [w[j] for w in W], L) for j in range(3)]; torch.save(dict(A=A.half(), B=[b.half() for b in B], L=L), f"out/keys_{a[2]}.pt")
        for t, name in enumerate(("mean of the question", "last word of the question", "last word of the prompt")):
            for z, l in enumerate(L): K = A[:, z, t]; mu = K.mean(0); f = lambda x: F.normalize(x - mu, dim=-1); C = [f(b[:, z, t]) @ f(K).T for b in B]; print(f"{name}, layer {l}: right question first among {len(K)}: " + ", ".join(f"{(c.argmax(1) == torch.arange(n)).float().mean():.1%}" for c in C) + f" | likeness right: middle {torch.cat([c[:, :n].diagonal() for c in C]).median():.2f}, lowest twentieth {torch.cat([c[:, :n].diagonal() for c in C]).quantile(.05):.2f}; best wrong one: middle {torch.cat([(c - 9 * torch.eye(n, c.shape[1])).max(1)[0] for c in C]).median():.2f}, highest twentieth {torch.cat([(c - 9 * torch.eye(n, c.shape[1])).max(1)[0] for c in C]).quantile(.95):.2f}", flush=True)
        print(f"DONE {time.time()-t0:.0f}s")
    if a[1] == "press":
        out, name, place, l, steps, lr = a[2], a[3], a[4], int(a[5]), int(a[6]), float(a[7]); S = Small(); R = load(name); D = torch.load(f"out/facts_{name}.pt", weights_only=False)["T"]; N = [k for k, r in enumerate(R) if r["over"] and plain(r["small"]) != plain(r["giant"])]; E = []
        for j, k in enumerate(N):
            t = D[k]; w = t["words"]; i_, p_ = torch.stack([z[0] for z in t["top"][:len(w)]]), torch.stack([z[1] for z in t["top"][:len(w)]]).float(); q0 = R[k]["q"]
            for q in (q0, "Quick question: " + q0, "Can you tell me this? " + q0):
                p, e = prompt(S, q)
                if place == "p": E.append(example(p, w, j, (i_, p_)))
                else: z = len(p) - 1 - e; E.append(example(p[:e + 1], p[e + 1:] + w, j, (torch.cat([torch.zeros(z, i_.shape[1], dtype=i_.dtype), i_]), torch.cat([torch.full((z, p_.shape[1]), -30.0), p_])), w=[0.0] * z + [1.0] * len(w)))
        part = Part("spot", len(N), S, [l]); t0 = time.time(); L = Lessons(S, E, l); H = learn(L, part, steps, 1, lr, info=3, micro=3000); torch.save(dict(p={k_: v.half() for k_, v in part.p.items()}, form="spot", layers=[l], r=1, kinds=N, hist=H, one=False, place=place, set=name, seconds=time.time() - t0), f"out/part_{out}.pt"); print(f"PRESSED {out}: {len(N)} neurons, {time.time()-t0:.0f}s, left {H[0]:.2f} -> {H[-1]:.2f}", flush=True)
    if a[1] == "test":
        out, name = a[2], a[3]; S = Small(); D = torch.load(f"out/part_{out}.pt", weights_only=False); part = Part("spot", len(D["kinds"]), S, D["layers"]); part.p = {k: v.float() for k, v in D["p"].items()}; S.slim(); R = load(name); W = ways(name); row = {k: j for j, k in enumerate(D["kinds"])}; J = [(k, w, q) for k, x in enumerate(R) for w, q in enumerate([x["q"]] + W[k])]; P = [prompt(S, q) for _, _, q in J]; b = lambda s: len(s[0]) - 1 if D["place"] == "p" else s[1]; f = f"out/alone_{name}.json"
        if os.path.exists(f): A = json.load(open(f))
        else: A = [S.text(o) for o, _ in S.gen([p for p, _ in P], most=26, batch=160)]; json.dump(A, open(f, "w"), ensure_ascii=False, indent=0)
        K = [i for i, (k, _, _) in enumerate(J) if k in row]; C = list(A)
        for i, (o, _) in zip(K, S.gen([P[i][0] for i in K], part, [row[J[i][0]] for i in K], most=26, batch=160, start=[b(P[i]) for i in K])): C[i] = S.text(o)
        Z = [dict(k=k, w=w, q=q, ans=R[k]["ans"], has=k in row, alone=x, called=y, giant=R[k]["giant"], ok_alone=hit(x, R[k]["ans"]), ok_called=hit(y, R[k]["ans"]), ok_giant=bool(R[k]["ok"])) for (k, w, q), x, y in zip(J, A, C)]; json.dump(Z, open(f"out/t_{out}.json", "w"), ensure_ascii=False, indent=0)
        for w, t in enumerate(("same words", "other words 1", "other words 2", "other words 3")): r = [z for z in Z if z["w"] == w]; print(f"RESULT {out} {t}: all {len(r)}: alone {sum(z['ok_alone'] for z in r)}, called {sum(z['ok_called'] for z in r)}, giant {sum(z['ok_giant'] for z in r)} | only the {sum(z['has'] for z in r)} with a neuron: alone {sum(z['ok_alone'] for z in r if z['has'])}, called {sum(z['ok_called'] for z in r if z['has'])}, giant {sum(z['ok_giant'] for z in r if z['has'])}", flush=True)
        print(f"DONE {time.time()-t0:.0f}s")
