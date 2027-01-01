"""The giant corrects the small model's own solutions of practice problems. usage: lessons.py out per-kind readings tol most [giant] [kinds] [seed] [words per draft] [called parts for the drafts]"""
from writer import *; from kinds import *
WEAK = ["remainder", "binary", "worktogether", "arrangements", "series", "clockangle", "sql", "regex", "cron", "strftime", "output", "expression", "pandas", "wordsort", "lastletters", "countletter", "swaps", "brackets", "roman", "shift"]
def clean(S, w): return S.text([t for t in w if t != S.enc("<|eot_id|>")[0]])
if __name__ == "__main__":
    a = sys.argv; out, n, rd, tol, most = a[1], int(a[2]), int(a[3]), float(a[4]), int(a[5]); repo = a[6] if len(a) > 6 and a[6] else "casperhansen/llama-3.3-70b-instruct-awq"; KS = a[7].split(",") if len(a) > 7 and a[7] else WEAK; seed = int(a[8]) if len(a) > 8 else 0; dr = int(a[9]) if len(a) > 9 and a[9] else None; S = Small(); part = which = None; I = [p for k in KS for p in problems(k, n, False, seed)]
    if len(a) > 10 and a[10] and a[10] != 'go': from skilltest import getpart; part, D_ = getpart(S, a[10]); which = [D_["kinds"].index(p["kind"]) if p["kind"] in D_["kinds"] else -1 for p in I]
    P = [S.prompt(p["q"]) for p in I]; t0 = time.time(); go = "go" in a; old = torch.load(f"out/{out}.pt", weights_only=False)["T"] if go else None; G = Giant(repo, cap=sum(len(p) + most + 8 for p in P), store=scratch("kv.bin"), go_on=go)
    if go and which: [t.__setitem__("which", w) for t, w in zip(old, which)]
    T, log = red_pen(S, G, P, readings=rd, tol=tol, most=most, save=f"out/{out}.pt", draft=dr, part=part, which=which, T=old)
    R = []
    for p, t in zip(I, T): w = clean(S, t["words"]); f = clean(S, t["first"][0]); R.append(dict(kind=p["kind"], q=p["q"], a=p["a"] if isinstance(p["a"], str) else str(p["a"])[:200], first=f, ok_first=bool(right(p["kind"], p["a"], f, p["q"])), text=w, over=t["over"], ok=bool(t["over"] and right(p["kind"], p["a"], w, p["q"])), changed=[(x, S.tok.decode([y]), S.tok.decode([z])) for x, y, z in t["changed"]], chance=t["first"][1]))
    json.dump(R, open(f"out/{out}.json", "w"), ensure_ascii=False, indent=0)
    for k in KS: r = [x for x in R if x["kind"] == k]; print(f"{k:13s} small model's draft right {sum(x['ok_first'] for x in r)}/{len(r)}, after the giant's red pen {sum(x['ok'] for x in r)}/{len(r)}, finished {sum(x['over'] for x in r)}, changes per text {sum(len(x['changed']) for x in r)/len(r):.1f}, words {sum(len(t['words']) for p, t in zip(I, T) if p['kind'] == k)/len(r):.0f}", flush=True)
    print(f"DONE {time.time()-t0:.0f}s, {G.S.bytes/1e9:.0f} GB passed by"); torch.save(dict(T=[{k: v for k, v in t.items() if k != "draft"} for t in T], log=log, args=a[1:]), f"out/{out}.pt"); os.remove(scratch("kv.bin"))
