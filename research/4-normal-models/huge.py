"""The same test for models whose single layers do not fit in memory: weights pass through in slices."""
from go import *
import queue
class Huge(Run):
    ROWS=6144; LOOK=int(3.2e9)
    def rows(s,n,a,b):
        S=s.S; f=S.map[n] if S.map else S.one; h,o=S.head(f); m=h[n]; w=DT[m["dtype"]][1]*(m["shape"][1] if len(m["shape"])>1 else 1); x0=o+m["data_offsets"][0]+a*w; buf=bytearray((b-a)*w); C=16<<20
        def job(p): d=S.rng(f,x0+p,x0+min(p+C,len(buf))); buf[p:p+len(d)]=d; S.bytes+=len(d)
        list(S.pool.map(job,range(0,len(buf),C))); return torch.frombuffer(buf,dtype=DT[m["dtype"]][0]).view(b-a,*m["shape"][1:]).to(torch.bfloat16)
    def shape(s,n): f=s.S.map[n] if s.S.map else s.S.one; return s.S.head(f)[0][n]["shape"]
    def plan(s):
        N=set(s.S.map or s.S.head(s.S.one)[0])
        for i in range(s.nl):
            p=f"model.layers.{i}."
            for t in("input_layernorm","post_attention_layernorm","self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj"):
                if p+t+".weight" in N: yield p+t+".weight",0,s.shape(p+t+".weight")[0]
            g=p+"mlp.gate_proj.weight"
            if g in N:
                ff=s.shape(g)[0]
                for a in range(0,ff,s.ROWS): yield g,a,min(ff,a+s.ROWS); yield p+"mlp.up_proj.weight",a,min(ff,a+s.ROWS)
                R=max(256,s.ROWS*s.d//ff)
                for a in range(0,s.d,R): yield p+"mlp.down_proj.weight",a,min(s.d,a+R)
    def go(s):
        S=s.S; t0=time.time(); P=list(s.plan()); q=queue.Queue(); have=[0]; cv=threading.Condition(); s.wait=0
        def feed():
            for x in P:
                with cv:
                    while have[0]>s.LOOK: cv.wait()
                w=s.rows(*x)
                with cv: have[0]+=w.numel()*2
                q.put((x,w))
        threading.Thread(target=feed,daemon=True).start()
        def nxt(want):
            t=time.time(); x,w=q.get(); s.wait+=time.time()-t; assert x[0].endswith(want),(x,want)
            with cv: have[0]-=w.numel()*2; cv.notify()
            return x,w
        ids=s.pre+[t for c in s.calib for t in c]+s.ids*len(s.V); emb=S.get(["model.embed_tokens.weight"])["model.embed_tokens.weight"]; H=emb[torch.tensor(ids)].clone(); tie=s.c.get("tie_word_embeddings",False); emb=emb if tie else None; P0=s.P; cs=[]; a=P0
        for c in s.calib: cs.append((a,a+len(c))); a+=len(c)
        X0=a; T=s.T; cal=torch.cat([torch.arange(x+1,y) for x,y in cs]); s.use=[]; k=0; done=0
        while k<len(P):
            i=int(P[k][0].split(".")[2]); W={}; p=f"model.layers.{i}."
            while k<len(P) and P[k][0].startswith(p) and ".mlp." not in P[k][0]: (n,_,_),w=nxt("weight"); W[n]=w; k+=1
            if p+"self_attn.q_proj.weight" in W:
                h=norm(H,W[p+"input_layernorm.weight"],s.eps); y=torch.empty_like(H); y[:P0],kv=(lambda r:(r[0][0],r[1]))(s.attn(W,p,h[None,:P0],s.csP,causal=True))
                for x,z in cs: y[x:z]=s.attn(W,p,h[None,x:z],[c[:z-x] for c in s.csC],causal=True)[0][0]
                for v in range(len(s.V)): x=X0+v*T; y[x:x+T]=s.attn(W,p,h[None,x:x+T],s.cs,mask=s.mask,past=kv)[0][0]
                H+=y; del y
            if k<len(P) and P[k][0]==p+"mlp.gate_proj.weight":
                ff=s.shape(P[k][0])[0]; h=norm(H,W[p+"post_attention_layernorm.weight"],s.eps); Z=torch.empty(len(H),ff,dtype=torch.bfloat16)
                while k<len(P) and P[k][0]==p+"mlp.gate_proj.weight": (_,a,b),g=nxt("gate_proj.weight"); _,u_=nxt("up_proj.weight"); Z[:,a:b]=F.silu(F.linear(h,g))*F.linear(h,u_); k+=2
                mu=torch.zeros(ff); 
                for c in cal.split(64): mu+=Z[c].float().sum(0)
                mu/=len(cal); dn=torch.zeros(ff); D=[]; wide=ff>60000; fh=open("/tmp/wide.bin","wb") if wide else None
                while k<len(P) and P[k][0]==p+"mlp.down_proj.weight":
                    (_,a,b),w=nxt("down_proj.weight"); dn+=w.float().pow(2).sum(0); k+=1
                    if wide: fh.write(w.view(torch.uint8).numpy().tobytes()); D.append((a,b,None))
                    else: D.append((a,b,w))
                dn.sqrt_(); U=[]
                if wide: fh.close(); fh=open("/tmp/wide.bin","rb")
                for v,var in enumerate(s.V):
                    if var: U.append(s.pick(var,Z[X0+v*T:X0+(v+1)*T],mu,dn,ff))
                for a,b,w in D:
                    if w is None: w=torch.frombuffer(bytearray(fh.read((b-a)*ff*2)),dtype=torch.bfloat16).view(b-a,ff)
                    H[:,a:b]+=F.linear(Z,w)
                if wide: fh.close(); os.remove("/tmp/wide.bin")
                del Z,D; s.use.append((ff,U))
            done+=1
            if s.log and done%s.log==0: print(f"layer {i+1}/{s.nl} {time.time()-t0:.0f}s, read {S.bytes/1e9:.0f} GB, waited {s.wait:.0f}s",flush=True)
        fn=S.get(["model.norm.weight"])["model.norm.weight"]; head=emb if tie else S.get(["lm_head.weight"])["lm_head.weight"]; R=[]; idx=torch.cat([torch.arange(q-1,e) for _,q,e in s.sp]); own=torch.tensor(s.own)[idx]; tgt=torch.tensor([t for _,_,a in s.items for t in a])
        for v in range(len(s.V)):
            lp=F.log_softmax(F.linear(norm(H[X0+v*T:X0+(v+1)*T][idx],fn,s.eps),head).float(),-1); am=lp.argmax(-1)
            if v==0: ref=lp; r0=am
            R.append(dict(same=(am==r0),kl=(ref.exp()*(ref-lp)).sum(-1),hit=(am==tgt),am=am))
        s.R=R; s.own2=own; return s.report()
    def pick(s,var,z,mu,dn,ff):
        k=max(1,int(ff*var["k"])); U=[]; m=mu.to(z.dtype)
        for q0,q1,e in s.sp:
            a=(z[q0:e].float()-mu).abs_().mul_(dn); n=q1-q0
            if var["mode"]=="grow": own=torch.zeros_like(a,dtype=torch.bool).scatter_(1,a.topk(k,1).indices,True); own[0]=own[:n].any(0); own[1:n]=own[0]; M=own.int().cumsum(0)>0; U.append(M[-1].float().mean().item())
            else: x=a[:n]**2; x/=x.sum(1,keepdim=True); S=torch.zeros(ff,dtype=torch.bool); S[x.sum(0).topk(k).indices]=True; M=S.expand_as(a); U.append(k/ff)
            z[q0:e]=torch.where(M,z[q0:e],m)
        return U
if __name__=="__main__":
    nf,nc,nh,cal=map(int,sys.argv[2].split(",")); pre,it,cl=data(nf,nc,nh,cal); r=Huge(Src(sys.argv[1],threads=32),pre,it,eval(sys.argv[3]),cl,log=int(sys.argv[5])); print("words",r.T,flush=True); t=time.time(); o=r.go(); show(o); print(round(time.time()-t),"s"); json.dump(dict(model=sys.argv[1],out=o,use=[(f,[sum(x)/len(x) for x in u]) for f,u in r.use]),open(f"out_{sys.argv[4]}.json","w")); torch.save(dict(R=r.R,own=r.own2,items=it),f"raw_{sys.argv[4]}.pt")
