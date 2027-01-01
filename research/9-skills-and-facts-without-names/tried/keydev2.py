import os
import torch, torch.nn.functional as F
D=torch.load("out/keydev.pt"); W=torch.load("out/white.pt"); mu,M=W["mu"].float(),list(W["M"].float())
key=lambda X: torch.cat([F.normalize((X[:,j]-mu[j])@M[j],dim=-1) for j in range(3)],1)/3**.5
B=["remainder","worktogether","series","clockangle","sql","regex","cron","strftime","expression","pandas","lastletters","countletter","swaps","roman","shift"]
X={k:key(v) for k,v in D["X"].items()}; I=D["items"]; L=lambda s: torch.tensor([B.index(k) if k in B else -1 for k,_ in I[s]])
pr,sa=X["practice"],X["said again"]; lp,la=L("practice"),L("said again")
C0=F.normalize(torch.stack([pr[lp==j].mean(0) for j in range(15)]),dim=-1); C1=F.normalize(torch.stack([sa[la==j].mean(0) for j in range(15)]),dim=-1); C2=F.normalize(C0+C1,dim=-1)
def knn(x,n=3):
    A=torch.cat([pr[lp>=0],sa]); l=torch.cat([lp[lp>=0],la]); s=x@A.T; return torch.stack([s[:,l==j].topk(n,1).values.mean(1) for j in range(15)],1)
A=torch.cat([pr,sa,X["quiz"][:200],X["word problems"][:75],X["other kinds"][::2]]); l=torch.cat([lp,la,torch.full((275+len(X["other kinds"][::2]),),-1)])
def ridge(lam=.3):
    Y=torch.stack([(l==j).float() for j in range(15)],1); w=torch.where(l>=0,1.0,1.0)[:,None]; Z=torch.cat([A,torch.ones(len(A),1)],1); G=(Z*w).T@Z+lam*torch.eye(Z.shape[1]); return torch.linalg.solve(G,(Z*w).T@Y)
Rg=ridge()
ways={"practice only (now)":lambda x:x@C0.T,"said again only":lambda x:x@C1.T,"mean of both":lambda x:x@C2.T,"larger of both":lambda x:torch.maximum(x@C0.T,x@C1.T),"three nearest tasks":knn,"ridge":lambda x:torch.cat([x,torch.ones(len(x),1)],1)@Rg}
neg={"quiz":X["quiz"][200:],"word problems":X["word problems"][75:],"nothing":X["nothing"],"other kinds":X["other kinds"][1::2]}
for n,f in ways.items():
    s,r=f(X["by hand"]).max(1); ok=r==L("by hand"); s2,r2=f(X["exam form"]).max(1); ok2=r2==L("exam form"); N={k:f(v).max(1).values for k,v in neg.items()}; q=torch.cat([N["quiz"],N["word problems"],N["nothing"]])
    print(f"{n:22s} own skill first: by hand {ok.float().mean():.1%}, exam form {ok2.float().mean():.1%}", end=" | ")
    for fa in (.005,.02,.05):
        th=q.sort(descending=True).values[int(fa*len(q))]; print(f"at {fa:.1%} false (from {th:.2f}): {(ok&(s>th)).sum()} of {len(s)} by hand, {(ok2&(s2>th)).sum()} of {len(s2)} exam, wrong skill {((~ok)&(s>th)).sum()}, other kinds {(N['other kinds']>th).float().mean():.0%}",end=" | ")
    print()
print("--- kinds of tasks that were never seen as counter-examples")
K2=sorted({k for k,_ in []}) ; other=[k for k in ["product","fraction","twoequations","weekday","binary","base","percent","compound","arrangements","timespan","determinant","lcm","order","quadratic","dice","output","function","wordsort","backwards","liars","brackets"]]
ok_=[i for i in range(len(X["other kinds"]))]; kk=[i//12 for i in ok_]; half=torch.tensor([k%2==0 for k in kk])
def fit(pos,lab,neg,lam):
    A=torch.cat([pos,neg]); l=torch.cat([lab,torch.full((len(neg),),-1)]); Y=torch.stack([(l==j).float() for j in range(15)],1); Z=torch.cat([A,torch.ones(len(A),1)],1); R=torch.linalg.solve(Z.T@Z+lam*torch.eye(Z.shape[1]),Z.T@Y); return lambda x: torch.cat([x,torch.ones(len(x),1)],1)@R
P5=pr[lp<0]   # practice tasks of the five weak kinds without a part
for name,pos,lab in (("practice + said again",torch.cat([pr[lp>=0],sa]),torch.cat([lp[lp>=0],la])),("practice only",pr[lp>=0],lp[lp>=0])):
    for lam in (.03,.1,.3,1,3):
        for hv in (True,False):
            tr=half if hv else ~half; f=fit(pos,lab,torch.cat([P5,X["quiz"][:200],X["word problems"][:75],X["other kinds"][tr]]),lam); s,r=f(X["by hand"]).max(1); ok=r==L("by hand"); s2,r2=f(X["exam form"]).max(1); ok2=r2==L("exam form"); q=torch.cat([f(X[k][a:]).max(1).values for k,a in (("quiz",200),("word problems",75),("nothing",0))]); o=f(X["other kinds"][~tr]).max(1).values; out=[]
            for th in (.2,.25,.3,.35): out.append(f"from {th}: hand {(ok&(s>th)).sum()}, exam {(ok2&(s2>th)).sum()}, wrong {((~ok)&(s>th)).sum()}, quiz etc {(q>th).float().mean():.1%}, new kinds {(o>th).float().mean():.0%}")
            print(f"{name}, lam {lam}, half {int(hv)}: first {ok.float().mean():.1%} | "+" | ".join(out))
