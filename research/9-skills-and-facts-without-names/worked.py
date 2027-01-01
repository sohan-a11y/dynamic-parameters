"""The giant shows how it is done. For kinds with working steps it solves one practice problem in several ways; for code it solves many short practice problems (its own earlier answers stand before the question, so the form stays the same).
usage: worked.py out readings code-problems-per-kind facts"""
from writer import *; from kinds import *
STEPS = [k for k in WEAK if KINDS[k][1] == "steps"]; CODE = [k for k in WEAK if KINDS[k][1] == "code"]
WAYS = dict(a=FIRST["steps"], b="Show how to solve this in very small steps, as a worked example for a student who easily makes mistakes with numbers and letters. One small sum, one letter or one digit in each line, no explanations. The last line is 'Answer:' and only the result.",
            c="First write one line with the rule or formula for this kind of problem. Then use it in small steps, one short line for each step, no other explanations. The last line is 'Answer:' and only the result.")
def talk_(ex, first, ask): return PRE + "".join(first + "\n\n" + q + POST + a + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" for q, a in ex), first + "\n\n" + ask + POST
def own_answers(S=None, n=3):
    """three short answers of the giant for every code skill (from its first evening with practice tasks; nobody looked at the right answers). They stand in front of further tasks, so the form stays the same"""
    return {k: v[:n] for k, v in json.load(open(os.path.join(HERE, "data", "first_examples.json"))).items()}
if __name__ == "__main__":
    a = sys.argv + [""] * 5; out, rd, nc, nf = a[1], int(a[2]), int(a[3]), int(a[4]); S = Small(); X = own_answers(S); I = []
    for k in STEPS:
        for w, p in zip("bc", problems(k, 2, False, 3)): I.append(dict(kind=k, way=w, ask=p["ask"], a=p["a"], head="", tail="".join(talk_([], WAYS[w], p["ask"])), most=190, tol=0.03))
    for k in CODE: I += [dict(kind=k, way="code", ask=p["ask"], a=p["a"], head=talk_(X[k], FIRST["code"], "")[0], tail=talk_(X[k], FIRST["code"], p["ask"])[1], most=90, tol=0.2) for p in problems(k, nc, False, 2)]
    if nf: from facts2 import sciq, SHORT; I += [dict(kind="science", way="fact", ask=x["q"], a=dict(ans=x["ans"], pick=x["pick"]), head=PRE + SHORT, tail=x["q"] + POST, most=26, tol=0.5) for x in sciq(nf)]
    H = [S.enc(x["head"]) for x in I]; P = [h + S.enc(x["tail"]) for h, x in zip(H, I)]; M = [x["most"] for x in I]; heads = {tuple(h) for h in H}; t0 = time.time(); [print(k, "|", v[0][1][:120].replace("\n", "/")) for k, v in X.items()]
    go = "go" in a; old = torch.load(f"out/{out}.pt", weights_only=False)["T"] if go else None; S.slim(); G = Giant(cap=sum(len(p) - len(h) + m + 8 for p, h, m in zip(P, H, M)) + sum(map(len, heads)) + 50, store=scratch("kvw.bin"), go_on=go); T, log = red_pen(S, G, P, T=old, readings=rd, tol=[x["tol"] for x in I], exact=0.3, most=M, shared=[len(h) for h in H], save=f"out/{out}.pt"); eot = S.enc("<|eot_id|>")[0]
    R = [dict({z: x[z] for z in ("kind", "way", "ask", "a", "head", "tail")}, text=S.text([w for w in t["words"] if w != eot]), over=t["over"], changed=len(t["changed"]), readings=t["readings"]) for x, t in zip(I, T)]
    for r, t in zip(R, T): r["ok"] = bool(r["over"] and (hit(r["text"], r["a"]["ans"]) if r["way"] == "fact" else right(r["kind"], r["a"], r["text"], r["ask"]))); r["small"] = S.text([w for w in t["first"][0] if w != eot]); r["sure"] = float(t["top"][0][1][0].float().exp())
    json.dump(R, open(f"out/{out}.json", "w"), ensure_ascii=False, indent=0, default=str)
    for k in WEAK + ["science"] * bool(nf): r = [x for x in R if x["kind"] == k]; print(f"{k:13s} finished {sum(x['over'] for x in r)}/{len(r)}, right {sum(x['ok'] for x in r)}, corrections per text {sum(x['changed'] for x in r)/len(r):.1f}")
    print(f"DONE {out} {time.time()-t0:.0f}s, {G.S.bytes/1e9:.0f} GB passed by"); os.remove(scratch("kvw.bin"))
