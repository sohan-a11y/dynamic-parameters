"""Takes the facts out of an evening of the giant for facts2.py. usage: tofacts.py evening kind"""
import torch, json, sys, ast
ev, kind = sys.argv[1:3]; D = torch.load(f"out/{ev}.pt", weights_only=False)["T"]; R = json.load(open(f"out/{ev}.json")); K = [k for k, r in enumerate(R) if r["kind"] == kind]; A = [R[k]["a"] if isinstance(R[k]["a"], dict) else ast.literal_eval(R[k]["a"]) for k in K]
torch.save(dict(T=[D[k] for k in K]), f"out/facts_{kind}.pt"); json.dump([dict(q=R[k]["ask"], ans=a["ans"], small=R[k]["small"], giant=R[k]["text"], over=R[k]["over"], sure=R[k]["sure"], ok=R[k]["ok"]) for k, a in zip(K, A)], open(f"out/facts_{kind}.json", "w"), ensure_ascii=False, indent=0); print(len(K), "facts,", sum(R[k]["over"] for k in K), "finished, giant right", sum(R[k]["ok"] for k in K))
