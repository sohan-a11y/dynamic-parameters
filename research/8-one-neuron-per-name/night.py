"""New questions that nobody has answered yet become neurons in the bank. This is the whole way in one command, made for a list that fills up during the day.
One question per line, with the name in square brackets:      Who wrote the Malayalam novel [Chemmeen]?
The small model writes a draft answer to every question. The giant is read as a stream and sees all drafts at once, so we know its own best word at every place. Where it wants another word, the small model writes the next draft from there.
After about three readings nearly every answer is finished, and every word in it is the giant's own choice. Then the answers are pressed. Answers that are not finished wait for the next night.
usage: night.py questions.txt tag [readings=3] [giant=unsloth/Llama-3.3-70B-Instruct] [bank folder that gets the new neurons] [system text for the giant]"""
import json, resource, struct, sys, time
from read_big import *; from small import *; from exam_items import PRE, POST, SHORT, END; from press import press
def ask(line): a, b = line.index("["), line.index("]"); n = line[a + 1:b]; f = (line[:a] + "{}" + line[b + 1:]).strip(); return dict(q=f.replace("{}", n), sub=n, a=a, prop="new", obj="", ans=[], forms=[f], set="new", pre=PRE, post=POST)
def answers(S, I, repo, readings=3, sysm="", longest=16, **how):
    """the giant's own answer to every question, with its best words at every place. Returns the answers and what each reading took"""
    eot = S.enc("<|eot_id|>")[0]; over = lambda t: t == eot or not S.tok.decode([t], skip_special_tokens=False).strip() or "end_of_text" in S.tok.decode([t], skip_special_tokens=False); pre = "<|begin_of_text|>" + (f"<|start_header_id|>system<|end_header_id|>\n\n{sysm}<|eot_id|>" if sysm else "") + f"<|start_header_id|>user<|end_header_id|>\n\n{SHORT} "
    O = [dict(words=[], over=False) for _ in I]; log = []
    for r in range(readings):
        todo = [k for k, o in enumerate(O) if not o["over"] and len(o["words"]) < longest]
        if not todo: break
        t0 = time.time(); D = talk(S, [(S.enc(PRE + I[k]["q"] + POST) + O[k]["words"], []) for k in todo], most=12, raw=True); t1 = time.time(); J = [dict(I[k], pre=pre, post=END, cand=[O[k]["words"] + d + [eot]]) for k, (d, _) in zip(todo, D)]; M = Stream(repo, **how); Q = Quest(M, J); Y = said(M, Q, M.run(Q))
        for k, j, y in zip(todo, J, Y):
            i, p = no_signs(S, *y["top"]); w = j["cand"][0]; n = 0
            while n < len(w) and not over(int(i[n, 0])) and int(i[n, 0]) == w[n]: n += 1
            c = int(i[n, 0]); end = over(c) and n > 0; m = n if end else n + 1; O[k] = dict(words=w[:n] + ([] if end else [c]), top=(i[:m], p[:m]), over=end, right=end, first=int(i[0, 0]), sure=float(p[0, 0].float().exp()), readings=r + 1)
        log.append(dict(questions=len(todo), finished=sum(o["over"] for o in O), draft_s=t1 - t0, read_s=time.time() - t1, bytes=M.S.bytes, waited=M.wait)); print(f"reading {r+1}: {len(todo)} questions, finished answers {log[-1]['finished']} of {len(I)}; drafts {t1-t0:.0f}s, reading {time.time()-t1:.0f}s, {M.S.bytes/1e9:.0f} GB passed by, nothing stored", flush=True); del M, Q, Y
    for o in O: o["text"] = S.tok.decode(o["words"]).strip(); o["right"] = o["over"]
    return O, log
def add(folder, V, names, facts, sure, tag, giant, l):
    """new rows for the bank; where a name is there already, the row of the surer giant stays"""
    os.makedirs(folder, exist_ok=True); f = f"{folder}/names.json"; j = json.load(open(f)) if os.path.exists(f) else dict(small="Llama-3.2-3B-Instruct", d=V.shape[1], layer=l, big={}, row="[number of the row, big model, how sure it was, facts that were asked]", rows={}); b = bytearray(open(f"{folder}/rows.i8", "rb").read()) if j["rows"] else bytearray(); assert j["layer"] == l and j["d"] == V.shape[1]; size = j["d"] + 4; n = 0
    for v, m in zip(V, names):
        if sure[m] < 0.5 or (m in j["rows"] and j["rows"][m][2] >= sure[m]): continue
        k = v.abs().max().item() / 127; row = struct.pack("<f", k) + (v / k).round().clamp(-127, 127).to(torch.int8).numpy().tobytes(); at = j["rows"][m][0] if m in j["rows"] else len(b) // size; b[at * size:(at + 1) * size] = row; j["rows"][m] = [at, tag, round(sure[m], 2), facts[m]]; n += 1
    j["big"][tag] = giant.split("/")[-1]; json.dump(j, open(f, "w"), ensure_ascii=False, indent=0); open(f"{folder}/rows.i8", "wb").write(b); return n, len(j["rows"])
if __name__ == "__main__":
    a = sys.argv + [""] * 6; tag = a[2]; repo = a[4] or "unsloth/Llama-3.3-70B-Instruct"; t0 = time.time(); I = [ask(x) for x in open(a[1], encoding="utf8").read().splitlines() if "[" in x]; S = Net(); print("questions", len(I), flush=True); O, log = answers(S, I, repo, int(a[3] or 3), a[6]); t1 = time.time(); ok = {k for k, o in enumerate(O) if o["over"]}; V, NM = press(S, I, O, keep=ok); t2 = time.time(); facts, sure = {}, {}
    for k in sorted(ok): m = I[k]["sub"]; facts.setdefault(m, []).append(I[k]["forms"][0].replace("{}", "...")); sure.setdefault(m, []).append(O[k]["sure"])
    sure = {m: sum(s) / len(s) for m, s in sure.items()}; os.makedirs("out", exist_ok=True); torch.save(dict(V=V, names=NM, l=8, items=I, out=O, log=log, sure=sure, repo=repo, seconds=dict(reading=t1 - t0, pressing=t2 - t1)), f"out/night_{tag}.pt"); print(f"finished {len(ok)} of {len(I)}, neurons {len(NM)}; readings {t1-t0:.0f}s, pressing {t2-t1:.0f}s; most memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB (with the small model's file)", flush=True)
    if a[5]: print("new in the bank: %d, names in the bank now: %d" % add(a[5], V, NM, facts, sure, tag, repo, 8), flush=True)
