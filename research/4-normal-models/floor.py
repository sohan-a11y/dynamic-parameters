"""The floor: if somebody already knew which neurons matter (measured with gradients of the full model's own answer), how few would do?"""
from bench import *
class Floor(Bench):
    def mlp(s,i,x):
        if s.mode not in("ig","keep"): return super().mlp(i,x)
        M=s.L[i].mlp; X=x[0]; z=F.silu(M.gate_proj(X))*M.up_proj(X); 
        if s.mode=="ig":
            zf=z.float(); mu=s.mu[i].expand_as(zf); m=torch.full((zf.shape[0],1),s.alpha); m[:s.pre]=1; y=mu+(zf-mu)*m; y.retain_grad() if y.requires_grad else None; s.keep[i]=(y,(zf-mu).detach()); return M.down_proj(y.to(z.dtype))[None]
        k=s.set[i]; mu=s.mu[i].expand_as(z).to(z.dtype); y=torch.where(k,z,mu); y[:s.pre]=z[:s.pre]; return M.down_proj(y)[None]
    def attribute(s,p,o,steps=4):
        A=torch.zeros(s.nl,s.ff); ids=torch.tensor([p+o[:-1]]); s.mode="ig"
        with torch.enable_grad():
            for a in range(steps):
                s.alpha=(a+.5)/steps; s.keep={}; e=s.m.model.embed_tokens(ids).detach().requires_grad_(True); lo=s.m(inputs_embeds=e).logits[0,len(p)-1:].float(); L=F.log_softmax(lo,-1)[torch.arange(len(o)),torch.tensor(o)].sum(); L.backward()
                for i,(y,d) in s.keep.items(): A[i]+=(y.grad*d)[s.pre:].sum(0)/steps
        s.mode="off"; s.keep={}; return A
    def test(s,p,o,S): s.set=S; s.mode="keep"; h=s.m(torch.tensor([p+o[:-1]])).logits[0,len(p)-1:].argmax(-1).tolist(); s.mode="off"; return h==o,sum(x==y for x,y in zip(h,o))/len(o)
if __name__=="__main__":
    path=sys.argv[1]; b=Floor(path); b.m.requires_grad_(False); t=time.time(); b.build(n=(24,4,4),most=(12,24,24)); b.learn(12000); print("ready",round(time.time()-t),flush=True); R={}; AA=[]
    for kind,p,o,q,txt in b.E:
        A=b.attribute(p,o); AA.append((kind,q,A.to(torch.float16)))
        for name,V in (("top size",A.abs()),("only helpful",A)):
            for f in (.005,.01,.02,.05,.1,.2,.3):
                k=int(f*V.numel()); S=torch.zeros(V.numel(),dtype=torch.bool); S[V.flatten().topk(k).indices]=True; ok,w=b.test(p,o,S.view_as(V)); R.setdefault((kind,name,f),[]).append((ok,w))
        if len(R.get(("fact","top size",.01),[]))%8==0 or kind!="fact": print(len(AA),{f"{k[0]} {k[2]:.1%}":f"{sum(x[0] for x in v)}/{len(v)}" for k,v in R.items() if k[1]=="top size"},flush=True)
    for k,v in R.items(): print(k,f"whole {sum(x[0] for x in v)}/{len(v)} words {sum(x[1] for x in v)/len(v):.0%}")
    torch.save(AA,f"attr_{b.name}.pt"); json.dump({str(k):v for k,v in R.items()},open(f"floor_{b.name}.json","w"))
