"""Ask the small model. Names, the meaning of the question and the kind of the problem call parameters from the bank; the small model itself is never changed.
usage: ask.py "your question" ["another question" ...]      BANK=folder or web address of the bank (default: ./bank), SMALL=the small model (default: from Hugging Face)"""
import io, urllib.request, numpy as np
from keys import *; from judge2 import yes
BANK = os.environ.get("BANK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bank"))
class Bank:
    def __init__(s, S, at=BANK):
        s.S, s.at, s.have, s.bytes = S, at, {}, 0; s.J = json.loads(s.get("bank.json")); k = s.npz("keys.npz"); s.key = Key.__new__(Key); s.key.mu, s.key.M = torch.from_numpy(k["mu"]).float(), list(torch.from_numpy(k["M"]).float()); s.C = torch.from_numpy(k["skills"]).float(); s.level = torch.from_numpy(k["level"]).float() if "level" in k.files else 0; f = s.npz("facts.npz"); s.KF = torch.from_numpy(f["keys"]).float(); s.v = torch.from_numpy(f["v"]).float() * torch.from_numpy(f["size"]).float()[:, None]
    def get(s, name):
        b = urllib.request.urlopen(f"{s.at}/{name}").read() if s.at.startswith("http") else open(f"{s.at}/{name}", "rb").read(); s.bytes += len(b); return b
    def npz(s, name): return np.load(io.BytesIO(s.get(name)))
    def skill(s, k):
        """the part of one skill; fetched when it is called for the first time"""
        if k not in s.have: z = s.npz(f"skills/{k}.npz"); s.have[k] = {n: torch.from_numpy(z[n]).float() * torch.from_numpy(z[n + ".size"]).float()[..., None] for n in z.files if not n.endswith(".size")}
        return s.have[k]
    def call(s, Q):
        """for every question ("skill", name), ("fact", number) or None"""
        X = s.key(raw(s.S, Q)); a, i = (X @ s.C.T + s.level).max(1); u = s.J["facts"].get("unless"); b, j = (X @ s.KF.T).max(1); q = s.J["facts"]["questions"]; near = [k for k in range(len(Q)) if b[k] >= s.J["facts"]["least"]]; y = dict(zip(near, yes(s.S, [(q[int(j[k])], Q[k]) for k in near], s.J["facts"].get("look", "shots")))) if near else {}; o = []
        for k in range(len(Q)): o.append(("fact", int(j[k])) if y.get(k, 0) >= s.J["facts"].get("yes", .5) and (a[k] < u if u else b[k] >= a[k] - .1) else ("skill", s.J["skills"]["names"][int(i[k])]) if a[k] >= s.J["skills"]["least"] else None)
        return o
    def say(s, Q, C, first=None, most=220):
        """answers with what was called"""
        S = s.S; ks = [c[1] for c in C if c and c[0] == "skill"]; L = s.J["skills"]["layers"]; part = None
        if ks: U = list(dict.fromkeys(ks)); part = Part("lora", len(U), type("X", (), dict(d=S.d, W=[{full(n): torch.empty(s.skill(U[0])[n + ".b"].shape[-1], s.skill(U[0])[n + ".a"].shape[-1]) for n in ("q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")}], rms=S.rms))(), L, s.J["skills"]["r"]); part.p = {n: torch.stack([s.skill(k)[n] for k in U]) for n in s.skill(U[0])}
        P = [S.prompt((f if f is not None else SHORT if c and c[0] == "fact" else FIRST["code" if c and KINDS[c[1]][1] == "code" else "steps"] + "\n\n") + q) for q, c, f in zip(Q, C, first or [None] * len(Q))]; adds = [[(s.J["facts"]["layer"], len(p) - 1, s.v[c[1]])] if c and c[0] == "fact" else [] for p, c in zip(P, C)]; return [S.text(o) for o, _ in S.gen(P, part, [U.index(c[1]) if c and c[0] == "skill" else -1 for c in C] if part else None, most=most, adds=adds, calc=True)]
if __name__ == "__main__":

    S = Small().slim(); B = Bank(S); Q = sys.argv[1:]; C = B.call(Q)
    for q, c, a, z in zip(Q, C, B.say(Q, C), B.say(Q, [None] * len(Q))): print(f"\n{q}\n  called: {'nothing' if c is None else c[1] if c[0] == 'skill' else 'the neuron of ' + repr(B.J['facts']['questions'][c[1]])}\n  answer: {a.strip()}\n  without the bank: {z.strip()[:300]}")
    print(f"\nfetched from the bank: {B.bytes/1e6:.1f} MB")
