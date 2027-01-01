"""Only parts that helped on practice problems go into the bank. usage: choose.py out gate+gate+...   (the last gate that has a kind counts)"""
import json, sys, torch
out, gates = sys.argv[1], sys.argv[2].split("+"); best, score = {}, {}
for g in gates: d = json.load(open(f"out/{g}.json")); best.update(d["best"]); score.update(d["score"])
D = {n: torch.load(f"out/part_{n}.pt", weights_only=False) for n in {b for b in best.values() if b != "alone"}}; K = [k for k in best if best[k] != "alone"]; A = next(iter(D.values())); torch.save(dict(A, kinds=K, args=sys.argv[1:], source={k: best[k] for k in K}, p={m: torch.stack([D[best[k]]["p"][m][D[best[k]]["kinds"].index(k)] for k in K]) for m in A["p"]}), f"out/part_{out}.pt"); json.dump(dict(best=best, score=score), open(f"out/{out}.json", "w"), indent=0); print(len(K), "parts in the bank:", {k: best[k] for k in K}, "| without a part:", [k for k in best if best[k] == "alone"])
