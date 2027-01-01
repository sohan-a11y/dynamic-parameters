import torch, json, numpy as np, sys; torch.set_num_threads(1); D=torch.load("out/votes_j1.pt"); KS=D["skills"]; V,W=D["vote"],D["size"]; LAY=range(8,28); NM=("q_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"); rng=torch.Generator().manual_seed(0)
# one fixed sample of weights, every matrix represented by its number of weights
idx={}; A={k:[[],[]] for k in KS}; where=[]
for i in LAY:
    for n in NM:
        N=V[KS[0],0,i,n].numel(); j=torch.randperm(N,generator=rng)[:N//3]; where.append((i,n,len(j)))
        for k in KS:
            for h in (0,1): A[k][h].append((V[k,h,i,n].flatten()[j].float()*W[k,h,i,n]))
A={k:[torch.cat(x) for x in v] for k,v in A.items()}; n=len(A[KS[0]][0]); print("sampled weights",n); R={"sample":n,"skills":KS}
def top(x,p): t=x.abs(); return (t>=t.kthvalue(int(len(t)*(1-p)))[0]).nonzero()[:,0]
P=(1,.1,.01,.001,.0001); R["agree"]={}
for k in KS:
    a,b=A[k]; R["agree"][k]=[float((a[j].sign()==b[j].sign()).float().mean()) for j in (top(a,p) if p<1 else torch.arange(n) for p in P)]
print("two halves of the lessons vote the same way (all, top 10%, 1%, 0.1%, 0.01%):"); [print(f"  {k:13s}",[f"{x*100:.0f}%" for x in v]) for k,v in R["agree"].items()]; print("  mean", [f"{np.mean([v[i] for v in R['agree'].values()])*100:.0f}%" for i in range(5)])
M={k:(A[k][0]+A[k][1]) for k in KS}; M={k:v/v.pow(2).mean().sqrt() for k,v in M.items()}; C=[[float((M[a]*M[b]).mean()) for b in KS] for a in KS]; R["corr"]=C
# among the strongest weights of a skill: what do the other skills want there?
same=[]; R["other"]={}
T={k:top(M[k],.001) for k in KS}
for k in KS:
    j=T[k]; o=[]
    for q in KS:
        if q!=k: z=M[q][j]; strong=z.abs()>1; o.append((float((strong&(z.sign()==M[k][j].sign())).float().mean()),float((strong&(z.sign()!=M[k][j].sign())).float().mean())))
    R["other"][k]=[float(np.mean([x[0] for x in o])),float(np.mean([x[1] for x in o]))]
print("at a skill's strongest 0.1%: others clearly want the same / the opposite:", {k:tuple(round(x*100) for x in v) for k,v in R["other"].items()})
S=torch.stack([M[k].sign() for k in KS]); up=(S>0).sum(0); big=torch.stack([M[k].abs()>1 for k in KS]).sum(0); R["clear"]=[float((big>=m).float().mean()) for m in (1,3,5,8,12)]
fight=torch.stack([(M[k]>1) for k in KS]).sum(0), torch.stack([(M[k]<-1) for k in KS]).sum(0); b3=(fight[0]+fight[1])>=3; R["of_contested"]={"one way":float(((fight[0]==0)|(fight[1]==0))[b3].float().mean()),"both ways":float(((fight[0]>0)&(fight[1]>0))[b3].float().mean())}; print("weights on which 1,3,5,8,12 skills have a clear vote:",[f"{x*100:.1f}%" for x in R["clear"]],"| of those with 3+ clear votes:",R["of_contested"])
L=np.zeros((len(KS),20,6))
for a,k in enumerate(KS):
    for i in LAY:
        for c,nn in enumerate(NM): N=V[k,0,i,nn].numel(); L[a,i-8,c]=((W[k,0,i,nn]**2+W[k,1,i,nn]**2)/2)*N
L/=L.sum((1,2),keepdims=True); R["where"]=L.tolist(); print("share of the pull by layer:",np.round(L.sum(2).mean(0)*100,1).tolist()); print("by matrix:",dict(zip(NM,np.round(L.sum(1).mean(0)*100,1).tolist())))
json.dump(R,open("out/maps.json","w")); import itertools
pr=sorted(((C[a][b],KS[a],KS[b]) for a,b in itertools.combinations(range(len(KS)),2)),reverse=True); print("most alike",[(round(x,2),a,b) for x,a,b in pr[:6]],"least",[(round(x,2),a,b) for x,a,b in pr[-6:]])
