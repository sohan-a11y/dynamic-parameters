# Do batches have to be read in order, or can each batch give its own opinion and the opinions be added up?
from go import *
path,nl,K=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); pre,it,cl=data(10,3,3,100); e=[round(i*nl/K) for i in range(K+1)]; core=sys.argv[4]
V=[dict(core=core,k=0)]+[dict(core=core,k=0,only=(e[i],e[i+1])) for i in range(K)]; r=Run(Src(path),pre,it,V,cl,log=100); r.keep=True; r.LP=[]; r.go(); L=r.LP; full,rough,B=L[0],L[1],L[2:]
def same(x): am=x.argmax(-1)==full.argmax(-1); return [round(100*am[torch.isin(r.own2,torch.tensor([k for k,q in enumerate(r.items) if q[0]==kd]))].float().mean().item()) for kd in("fact","code","chat")]
res=dict(rough=same(rough),added=same(rough+sum(b-rough for b in B)),average=same(sum(B)/K),best_single=max((same(b) for b in B),key=sum)); print(path,K,"batches",{k:(v,round(sum(v)/3)) for k,v in res.items()}); json.dump(res,open(f"alone_{os.path.basename(path)}_{core}.json","w"))
