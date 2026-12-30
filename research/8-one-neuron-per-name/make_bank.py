"""Step 5. Pack pressed neurons into a bank: names.json (which row belongs to which name) and rows.i8 (one float32 and 3,072 signed bytes per row).
Where two big models spoke about the same name, the row of the one that was surer is kept. Rows of which the big model was less than half sure are left out.
usage: make_bank.py folder tag:neurons:n,many,land,code [...]"""
import json, struct; from small import *; from exam_items import items
class T: tok = Tokenizer.from_str(Src(SMALL, threads=2).file("tokenizer.json").decode())
out = sys.argv[1]; os.makedirs(out, exist_ok=True); best = {}
for z in sys.argv[2:]:
    tag, nn, w = z.split(":"); I = items(*[int(x) for x in w.split(",")]); said = load_said(tag, T); B = torch.load(f"out/neurons_{nn}.pt"); facts = {}
    for x, y in zip(I, said): facts.setdefault(x["sub"], []).append((x["prop"] if x["prop"] != "old" else x["forms"][0].replace("{}", "..."), y["sure"]))
    for r, m in enumerate(B["names"]):
        f = facts[m]; sure = sum(p for _, p in f) / len(f)
        if sure >= 0.5 and (m not in best or sure > best[m][1]): best[m] = (B["V"][r].float(), sure, tag, [q for q, _ in f])
rows, b = {}, bytearray()
for m, (v, sure, tag, f) in sorted(best.items()): k = v.abs().max().item() / 127; rows[m] = [len(rows), tag, round(sure, 2), f]; b += struct.pack("<f", k) + (v / k).round().clamp(-127, 127).to(torch.int8).numpy().tobytes()
json.dump(dict(small="Llama-3.2-3B-Instruct", d=len(v), layer=B["l"], big=dict(L70="Llama-3.3-70B-Instruct", U253="Llama-3_1-Nemotron-Ultra-253B-v1"), row="[number of the row, big model, how sure it was, facts that were asked]", rows=rows), open(f"{out}/names.json", "w"), ensure_ascii=False, indent=0); open(f"{out}/rows.i8", "wb").write(b); print(len(rows), "names,", len(b), "bytes;", {t: sum(x[1] == t for x in rows.values()) for t in ("L70", "U253")})
