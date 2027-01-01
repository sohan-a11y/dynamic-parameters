"""Writes the bank: one small file for each skill, one file for the neurons of nameless facts, and the keys. usage: save_bank.py part-for-skills part-for-facts folder"""
import torch, numpy as np, json, os, sys
def small(t):
    """rows of numbers in one byte each, with one size for each row"""
    t = t.float(); s = t.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127; return (t / s).round().to(torch.int8).numpy(), s.squeeze(-1).half().numpy() if float(s.min()) > 1e-6 else s.squeeze(-1).numpy()
if __name__ == "__main__":
    ps, pf, out = sys.argv[1:4]; os.makedirs(f"{out}/skills", exist_ok=True); D = torch.load(f"out/part_{ps}.pt", weights_only=False); K = torch.load("out/skillrows.pt"); W = torch.load("out/white.pt"); names = {}
    for j, k in enumerate(D["kinds"]):
        z = {}
        for n, v in D["p"].items(): z[n], z[n + ".size"] = small(v[j])
        np.savez(f"{out}/skills/{k}.npz", **z); names[k] = os.path.getsize(f"{out}/skills/{k}.npz")
    np.savez(f"{out}/keys.npz", mu=W["mu"].numpy(), M=W["M"].numpy(), skills=torch.stack([K["R"][K["kinds"].index(k)] for k in D["kinds"]]).numpy(), level=torch.stack([K["b"][K["kinds"].index(k)] for k in D["kinds"]]).numpy())
    F_ = torch.load(f"out/part_{pf}.pt", weights_only=False); R = json.load(open(f"out/facts_{F_['set']}.json")); from facts2 import *; from keys import Key, raw
    S = Small(); size = S.rms(F_["layers"][0]); S.slim(); Key_ = Key(); W3 = ways(F_["set"]); B = F_["kinds"]; KF = F.normalize(Key_(raw(S, [R[k]["q"] for k in B])) + Key_(raw(S, [W3[k][1] for k in B])), dim=-1); v, s = small(size * F_["p"]["v"][:, 0].float()); np.savez(f"{out}/facts.npz", v=v, size=s, keys=KF.half().numpy())
    json.dump(dict(small_model="Llama-3.2-3B-Instruct", giant="Llama-3.3-70B-Instruct (4 bits)", skills=dict(names=list(names), layers=list(D["layers"]), r=D["r"], least=.3), facts=dict(layer=F_["layers"][0], least=.35, yes=.54, look="shots", unless=.6, questions=[R[k]["q"] for k in B], giant_said=[R[k]["giant"] for k in B])), open(f"{out}/bank.json", "w"), ensure_ascii=False, indent=0); print("bank written:", sum(names.values()) / 1e6, "MB for", len(names), "skills;", os.path.getsize(f"{out}/facts.npz") / 1e6, "MB for", len(B), "facts;", os.path.getsize(f"{out}/keys.npz") / 1e6, "MB keys")
