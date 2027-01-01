"""An evening of the giant: it solves practice problems and answers questions while it streams past; the small model writes the drafts.
usage: evening.py out readings plan [go]      plan: parts joined with commas
   step:N:SEED     N practice problems of every kind with working steps; three worked examples of the giant (other kinds, first evening) stand in front, so all get the same short form: rule, steps, answer
   solve:N:SEED    N practice problems of every kind with working steps; the giant's own worked examples of the same kind stand in front
   code:N:SEED     N practice problems of every code kind, with the giant's own earlier answers in front
   unsolved:N:SEED the code tasks in everyday words that the small model could not solve in practice
   trivia:N        N quiz questions without a name in them"""
from worked import *; import ast
def plan(S, spec):
    I = []; W1 = json.load(open("out/w1.json"))
    for z in spec.split(","):
        what, n, *s = z.split(":"); n = int(n); seed = int(s[0]) if s else 0
        if what == "step":
            ex = [(r["ask"], r["text"]) for k in ("series", "lastletters", "shift") for r in W1 if r["kind"] == k and r["way"] == "c" and r["over"]]; assert len(ex) == 3; head = talk_(ex, WAYS["c"], "")[0]; I += [dict(kind=k, way="c", ask=p["ask"], a=p["a"], head=head, tail=talk_([], WAYS["c"], p["ask"])[1], most=200, tol=0.02) for k in STEPS for p in problems(k, n, False, seed)]
        if what == "solve":                                                    # practice problems of the step kinds, with the giant's own worked examples of the same kind in front
            from practice import shown; W = shown("w1+e2"); general = [W[k][0] for k in ("series", "lastletters", "shift")]
            for k in STEPS: head = talk_(W[k][:3] if k in W else general, WAYS["c"], "")[0]; I += [dict(kind=k, way="c", ask=p["ask"], a=p["a"], head=head, tail=talk_([], WAYS["c"], p["ask"])[1], most=200, tol=0.02) for p in problems(k, n, False, seed)]
        if what == "code": X = own_answers(S); I += [dict(kind=k, way="code", ask=p["ask"], a=p["a"], head=talk_(X[k], FIRST["code"], "")[0], tail=talk_(X[k], FIRST["code"], p["ask"])[1], most=90, tol=0.2) for k in CODE for p in problems(k, n, False, seed)]
        if what == "unsolved":                                                 # code tasks in everyday words on which the small model failed in practice (teach.py with the same n and seed), the giant's own short answers in front
            from varied import varied, CODE_; from teach import bare; done = {r["ask"] for r in json.load(open("out/va1_own.json"))}; X = {k: [(q, bare(k, t)) for q, t in v] for k, v in own_answers().items()}; I += [dict(kind=k, way="code", ask=p["ask"], a=p["a"], head=talk_(X[k], FIRST["code"], "")[0], tail=talk_(X[k], FIRST["code"], p["ask"])[1], most=64, tol=0.2) for k in CODE_ for p in varied(k, round(n * 1.4), seed) + problems(k, max(6, n // 3), False, seed) if p["ask"] not in done]
        if what == "trivia": from facts2 import trivia, SHORT; I += [dict(kind="trivia", way="fact", ask=x["q"], a=dict(ans=x["ans"], pick=None), head=PRE + SHORT, tail=x["q"] + POST, most=26, tol=0.5) for x in trivia(n)]
    return I
if __name__ == "__main__":
    a = sys.argv; out, rd, spec, go = a[1], int(a[2]), a[3], "go" in a; S = Small(); I = plan(S, spec); H = [S.enc(x["head"]) for x in I]; P = [h + S.enc(x["tail"]) for h, x in zip(H, I)]; M = [x["most"] for x in I]; heads = {tuple(h) for h in H}; t0 = time.time(); store = scratch(f"kv_{out}.bin"); print(f"{len(I)} texts, {sum(len(p) - len(h) for p, h in zip(P, H))} words of questions, shared beginnings {sorted(len(h) for h in heads)}", flush=True)
    old = torch.load(f"out/{out}.pt", weights_only=False)["T"] if go else None; S.slim(); G = Giant(cap=sum(len(p) - len(h) + m + 8 for p, h, m in zip(P, H, M)) + sum(map(len, heads)) + 50, store=store, go_on=go); T, log = red_pen(S, G, P, T=old, readings=rd, tol=[x["tol"] for x in I], exact=0.3, most=M, shared=[len(h) for h in H], save=f"out/{out}.pt"); eot = S.enc("<|eot_id|>")[0]; clean_ = lambda w: S.text([z for z in w if z != eot]); R = []
    for x, t in zip(I, T): r = dict({z: x[z] for z in ("kind", "way", "ask", "a", "head", "tail")}, text=clean_(t["words"]), over=t["over"], changed=len(t["changed"]), readings=t["readings"], small=clean_(t["first"][0]), sure=float(t["top"][0][1][0].float().exp())); r["ok"] = bool(t["over"] and (hit(r["text"], x["a"]["ans"]) if x["way"] == "fact" else right(x["kind"], x["a"], r["text"], x["ask"]))); R.append(r)
    json.dump(R, open(f"out/{out}.json", "w"), ensure_ascii=False, indent=0, default=str)
    for k in dict.fromkeys(x["kind"] for x in I): r = [x for x in R if x["kind"] == k]; print(f"{k:13s} finished {sum(x['over'] for x in r)}/{len(r)}, right {sum(x['ok'] for x in r)}, corrections per text {sum(x['changed'] for x in r)/len(r):.1f}" + (f", small model alone right {sum(hit(x['small'], ast.literal_eval(x['a'])['ans'] if isinstance(x['a'], str) else x['a']['ans']) for x in r)}" if k == "trivia" else ""))
    print(f"DONE {out} {time.time()-t0:.0f}s, {G.S.bytes/1e9:.0f} GB passed by")
    if all(x["over"] for x in R) or "end" in a: os.remove(store)
