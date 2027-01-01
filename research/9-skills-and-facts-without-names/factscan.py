"""Which place, layer and step size suit the neuron of a nameless fact? A few facts only. usage: factscan.py SET facts place:layer:steps:lr ..."""
from facts2 import *
name, m = sys.argv[1], int(sys.argv[2]); S = Small(); R = load(name); W = ways(name); D = torch.load(f"out/facts_{name}.pt", weights_only=False)["T"]; N = [k for k, r in enumerate(R) if r["over"] and plain(r["small"]) != plain(r["giant"]) and r["ok"]][:m]; ALONE = {}
for cfg in sys.argv[3:]:
    place, l, steps, lr = cfg.split(":"); l, steps, lr = int(l), int(steps), float(lr); E = []; t0 = time.time()
    for j, k in enumerate(N):
        t = D[k]; w = t["words"]; i_, p_ = torch.stack([z[0] for z in t["top"][:len(w)]]), torch.stack([z[1] for z in t["top"][:len(w)]]).float(); q0 = R[k]["q"]
        for q in (q0, "Quick question: " + q0, "Can you tell me this? " + q0):
            p, e = prompt(S, q)
            if place == "p": E.append(example(p, w, j, (i_, p_)))
            else: z = len(p) - 1 - e; E.append(example(p[:e + 1], p[e + 1:] + w, j, (torch.cat([torch.zeros(z, i_.shape[1], dtype=i_.dtype), i_]), torch.cat([torch.full((z, p_.shape[1]), -30.0), p_])), w=[0.0] * z + [1.0] * len(w)))
    part = Part("spot", len(N), S, [l]); L = Lessons(S, E, l, info=False); H = learn(L, part, steps, 1, lr, info=0, micro=3000); del L; S.pack(); P = [prompt(S, q) for k in N for q in [R[k]["q"]] + W[k]]; b = lambda s: len(s[0]) - 1 if place == "p" else s[1]; O = S.gen([p for p, _ in P], part, [j for j in range(len(N)) for _ in range(4)], most=20, batch=128, start=[b(s) for s in P]); S.packed = S.phead = None; ok = [hit(S.text(o), R[N[i // 4]]["ans"]) for i, (o, _) in enumerate(O)]
    print(f"RESULT {cfg}: right with the called neuron by wording {[sum(ok[w::4]) for w in range(4)]} of {len(N)} | left {H[0]:.2f} -> {H[-1]:.2f}, size {part.p['v'].norm(dim=-1).mean()/S.d**.5:.2f} of the stream, {time.time()-t0:.0f}s | " + " / ".join(S.text(O[i][0])[:24] for i in range(0, 40, 4)), flush=True)
print("DONE")
