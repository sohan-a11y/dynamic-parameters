"""The joined version, tested on paper: the whole model is read once for the question and the small model's guess.
Only the neurons that mattered are kept. Do the next words still come out as with the whole model?"""
import sys,json,time,os,re; sys.path.insert(0,"/home/claude/neurons"); from lw import *
from tokenizers import Tokenizer
B="/home/claude/batch/"
def items(nf=24,nc=3,nm=3,la=40):
    t="/tmp/hf/qtok.json"
    if not os.path.exists(t): os.makedirs("/tmp/hf",exist_ok=True); open(t,"wb").write(u.urlopen("https://huggingface.co/Qwen/Qwen3-32B/resolve/main/tokenizer.json",timeout=60).read())
    T=Tokenizer.from_file(t); enc=lambda s:T.encode(s,add_special_tokens=False).ids; I=[]
    E=json.load(open(B+"r_q32_new_exact.json"))["rows"][:nf]; S=json.load(open(B+"small.json")); C=json.load(open(B+"r_q32_code_t03.json"))["rows"]; M=json.load(open(B+"r_q32_math_t03.json"))["rows"]
    w=lambda q:f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; end="<|im_end|>"
    for r,s in zip(E,S["new"]): I.append(("fact",enc(w(r["q"])),enc(s["text"].strip())[:24],enc(r["text"].strip()+end)))
    pick=[3,7,11][:nc]
    for i in pick: I.append(("code",enc(w(C[i]["q"])),enc(S["code"][i]["text"].strip())[:90],enc(C[i]["text"].strip())[:la]))
    for i in [1,6,9][:nm]: I.append(("math",enc(w(M[i]["q"])),enc(S["math"][i]["text"].strip())[:90],enc(M[i]["text"].strip())[:la]))
    return I
class Join(Run):
    def __init__(s,src,I,V,log=8,lens=8):
        s.S=src; c=s.c=src.cfg; s.V=V; s.d=c["hidden_size"]; s.nh=c["num_attention_heads"]; s.hd=c.get("head_dim") or s.d//s.nh; s.eps=c.get("rms_norm_eps",1e-6); s.nl=c["num_hidden_layers"]; s.log=log; s.I=I; s.lens=lens
        ids=[];pos=[];own=[];kind=[];s.sp=[]
        for k,(kd,q,d,a) in enumerate(I):
            n=len(ids); ids+=q+d+a[:-1]; pos+=list(range(len(q)+len(d)))+list(range(len(q),len(q)+len(a)-1)); own+=[k]*(len(q)+len(d)+len(a)-1); kind+=[0]*len(q)+[1]*len(d)+[2]*(len(a)-1); s.sp.append((n,n+len(q),n+len(q)+len(d),n+len(q)+len(d)+len(a)-1))
        s.ids=torch.tensor(ids); o=torch.tensor(own); k=torch.tensor(kind); T=len(ids); s.T=T; same=(o[:,None]==o[None])&torch.ones(T,T,dtype=torch.bool).tril(); s.mask=same&~((k[:,None]==2)&(k[None]==1)); s.cs=rope(c,torch.tensor(pos))
        s.A=torch.cat([torch.arange(b,e) for _,_,b,e in s.sp]); s.Q=torch.nonzero(k==0)[:,0]; s.csA=[x[s.A] for x in s.cs]; s.ma=torch.cat([s.mask[s.A][:,s.Q],s.mask[s.A][:,s.A]],1); s.oA=o[s.A]; n=0; s.sa=[]
        for _,_,b,e in s.sp: s.sa.append((n,n+e-b)); n+=e-b
    def heads(s,W,p,y,keep):      # y: B T nh*hd before the output projection
        return y
    def go(s):
        S=s.S; t0=time.time(); emb=S.get(["model.embed_tokens.weight"])["model.embed_tokens.weight"]; X=emb[s.ids].clone(); tie=s.c.get("tie_word_embeddings",False); XV=X[s.A][None].repeat(len(s.V),1,1); emb=emb if tie else None
        nx=ThreadPoolExecutor(1); fut=nx.submit(S.get,s.names(0)); s.use=[[] for _ in s.V]; s.hu=[[] for _ in s.V]; fn=S.get(["model.norm.weight"])["model.norm.weight"]; head=emb if tie else S.get(["lm_head.weight"])["lm_head.weight"]; s.L=[]
        idx=torch.cat([torch.cat([torch.tensor([q-1]),torch.arange(d,e)]) for _,q,d,e in s.sp]); s.own=torch.cat([torch.full((e-d+1,),k) for k,(_,q,d,e) in enumerate(s.sp)])
        for i in range(s.nl):
            W=fut.result(); fut=nx.submit(S.get,s.names(i+1)) if i+1<s.nl else None; p=f"model.layers.{i}."; na,nf=p+"input_layernorm.weight",p+"post_attention_layernorm.weight"; O=W[p+"self_attn.o_proj.weight"]
            h=norm(X,W[na],s.eps)[None]; W2=dict(W); W2[p+"self_attn.o_proj.weight"]=torch.eye(s.nh*s.hd,dtype=torch.bfloat16) if any("heads" in v for v in s.V) else O
            y,kv=s.attn(W,p,h,s.cs,mask=s.mask); past=(kv[0][:,:,s.Q],kv[1][:,:,s.Q])
            need={v.get("heads") for v in s.V}-{None}
            if need:   # which attention heads mattered for the question and the guess
                raw,_=s.attn(W2,p,h,s.cs,mask=s.mask); raw=raw[0].float(); on=O.float().view(s.d,s.nh,s.hd); G=torch.einsum("dha,dhb->hab",on,on); R=raw.view(s.T,s.nh,s.hd); hs=torch.einsum("tha,hab,thb->th",R,G,R).clamp_min(0).sqrt()
            X+=y[0]
            for v,var in enumerate(s.V):
                hv=norm(XV[v],W[na],s.eps)[None]
                if var.get("heads"):
                    r,_=s.attn(W2,p,hv,s.csA,mask=s.ma,past=past); r=r[0].float().view(-1,s.nh,s.hd); m=torch.zeros(len(s.I),s.nh,dtype=torch.bool); av=torch.zeros(len(s.I),s.nh,s.hd)
                    for k,(a0,b0,c0,_) in enumerate(s.sp): z=hs[a0+1:c0]; z=z/z.norm(dim=1,keepdim=True); m[k,z.pow(2).mean(0).topk(max(1,round(s.nh*var["heads"]))).indices]=True; av[k]=R[a0+1:c0].mean(0)
                    r=torch.where(m[s.oA][:,:,None],r,av[s.oA]); yv=F.linear(r.reshape(len(r),-1).to(torch.bfloat16),O); s.hu[v].append(var["heads"])
                else: yv=s.attn(W,p,hv,s.csA,mask=s.ma,past=past)[0][0]
                XV[v]+=yv
            D=W[p+"mlp.down_proj.weight"]; dn=D.float().norm(dim=0); ff=dn.numel(); h=norm(X,W[nf],s.eps); z=s.ffn(W,p,h); X+=F.linear(z,D); zf=z.float(); rough=None; keep={}
            for v,var in enumerate(s.V):
                hv=norm(XV[v],W[nf],s.eps); zv=s.ffn(W,p,hv); key=(var.get("k"),var.get("f"),var.get("by"),var.get("fill"))
                if var.get("k") or var.get("f"):
                    if key not in keep:
                        M=torch.zeros(len(s.I),ff,dtype=torch.bool); U=torch.zeros(len(s.I),ff)
                        for k,(a0,b0,c0,_) in enumerate(s.sp):
                            q=zf[a0+1:c0]; mu=q.mean(0) if var.get("fill")=="own" else torch.zeros(ff); a=(q-mu).abs()*dn; U[k]=mu
                            if var.get("k"): M[k,a.topk(max(1,int(ff*var["k"])),1).indices.flatten().unique()]=True
                            else:
                                r=a/a.norm(dim=1,keepdim=True); sc=r.max(0).values if var.get("by")=="max" else r.pow(2).sum(0)
                                if var.get("by")=="last": sc=r.pow(2).sum(0)+4*r[b0-a0-2:].pow(2).sum(0)
                                M[k,sc.topk(max(1,int(ff*var["f"]))).indices]=True
                        keep[key]=(M,U)
                    M,U=keep[key]; s.use[v].append(M.float().mean(1)); m=M[s.oA]
                    if var.get("fill")=="rough":
                        if rough is None: rough=[s.lowbit(W[p+f"mlp.{n}_proj.weight"],"t") for n in("gate","up","down")]
                        zl=F.silu(F.linear(hv,rough[0]))*F.linear(hv,rough[1]); yv=F.linear(zv*m,D)+F.linear(zl*~m,rough[2])
                    else: yv=F.linear(torch.where(m,zv,U[s.oA].to(zv.dtype)),D)
                else: yv=F.linear(zv,D); s.use[v].append(torch.ones(len(s.I)))
                XV[v]+=yv
            if (i+1)%s.lens==0 or i==s.nl-1: lp=F.linear(norm(X[idx],fn,s.eps),head).float().softmax(-1); m_=lp.max(-1); s.L.append((i+1,m_.indices,m_.values))
            if s.log and (i%s.log==0 or i==s.nl-1): print(f"layer {i+1}/{s.nl} {time.time()-t0:.0f}s, read {S.bytes/1e9:.0f} GB",flush=True)
        ref=s.L[-1][1]; tgt=torch.tensor([t for *_,a in s.I for t in a]); full=ref[torch.cat([torch.arange(len(a)-1)+1+sum(len(x[3]) for x in s.I[:k]) for k,(*_,a) in enumerate(s.I)])]; kd=[x[0] for x in s.I]; out=[]
        for v,var in enumerate(s.V):
            am=F.linear(norm(XV[v],fn,s.eps),head).float().argmax(-1); r={"variant":var}
            for k in dict.fromkeys(kd):
                it=[j for j in range(len(kd)) if kd[j]==k and s.sa[j][1]>s.sa[j][0]]; ok=[(am[a:b]==full[a:b]) for a,b in (s.sa[j] for j in it)]; r[k]=dict(words=torch.cat(ok).float().mean().item(),whole=sum(bool(x.all()) for x in ok),n=len(ok),kept=sum(sum(float(x[j]) for x in s.use[v]) for j in it)/len(it)/s.nl)
            out.append(r); print(f"{str(var):58s}"+"  ".join(f"{k}: words {x['words']:.0%} whole {x['whole']}/{x['n']} kept {x['kept']:.0%}" for k,x in r.items() if k!="variant"),flush=True)
        print("full model agrees with the text:",f"{(ref==tgt).float().mean().item():.0%}"); early=[]
        for n,a,pv in s.L: same=(a==ref); early.append((n,same.float().mean().item(),{t:((pv>t).float().mean().item(),(same|~(pv>t)).float().mean().item()) for t in(.5,.9,.99)})); print(f"after layer {n:3d}: same word already {same.float().mean():.0%} | "+"  ".join(f"sure at {t}: {x[0]:.0%}, of them right {1-(1-x[1])/max(x[0],1e-9):.0%}" for t,x in early[-1][2].items()),flush=True)
        return dict(out=out,early=early)
if __name__=="__main__":
    I=items(*map(int,sys.argv[2].split(","))); s=Join(Src(sys.argv[1],threads=32),I,eval(sys.argv[3]),log=int(sys.argv[5])); print("words",s.T,"answer words",len(s.A),flush=True); r=s.go(); json.dump(dict(model=sys.argv[1],**r),open(f"j_{sys.argv[4]}.json","w"))
