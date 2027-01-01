"""a real piece of the map for the film: the same weights, judged by different skills"""
import torch, json; torch.set_num_threads(1); D=torch.load("out/votes_j1.pt"); V,W,KS=D["vote"],D["size"],D["skills"]; best=None
for i in range(8,20):
    for n in ("up_proj","down_proj","o_proj","gate_proj"):
        M={k:(V[k,0,i,n].float()*W[k,0,i,n]+V[k,1,i,n].float()*W[k,1,i,n]) for k in KS}; M={k:v/v.pow(2).mean().sqrt() for k,v in M.items()}; T=torch.stack([M[k] for k in ("sql","clockangle","worktogether","lastletters")]); e=T.abs().clamp(max=6); r=e.sum((0,2)).topk(min(20,T.shape[1]))[1].sort()[0]; c=e[:,r].sum((0,1)).topk(30)[1].sort()[0]; P=T[:,r][:,:,c]; s=((P>1).any(0)&(P<-1).any(0)).float().mean().item()+P.abs().clamp(max=4).mean().item()/4
        if len(r)>=20 and (best is None or s>best[0]): best=(s,i,n,r.tolist(),c.tolist(),P)
s,i,n,r,c,P=best; print(i,n,round(s,2),P.shape); json.dump(dict(layer=i,matrix=n,rows=[x*128 for x in r],cols=c,skills=["sql","clockangle","worktogether","lastletters"],votes=[[[round(float(x),2) for x in row] for row in p] for p in P]),open("out/patch.json","w")); print([[round(float(x),1) for x in p[0][:12]] for p in P])
