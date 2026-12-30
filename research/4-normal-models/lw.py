"""Layer by layer: measure borrowing on normal LLMs far bigger than this computer. Each layer is read from Hugging Face, every test and variant goes through it, then it is dropped."""
import torch,json,sys,os,time,math,re,struct,threading,http.client,ssl,urllib.request as u,urllib.error,random
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
torch.set_grad_enabled(False); torch.set_num_threads(2)
DT={"BF16":(torch.bfloat16,2),"F16":(torch.float16,2),"F32":(torch.float32,4)}
class Src:
    def __init__(s,repo,threads=24):
        s.repo=repo; s.local=os.path.isdir(repo); s.pool=ThreadPoolExecutor(threads); s.h={}; s.url={}; s.bytes=0; s.lock=threading.Lock()
        s.cfg=json.loads(s.file("config.json")); 
        try: s.map=json.loads(s.file("model.safetensors.index.json"))["weight_map"]
        except Exception as e: s.map=None; s.one="model.safetensors"
    def file(s,n):
        if s.local: return open(f"{s.repo}/{n}","rb").read()
        return s.open(f"https://huggingface.co/{s.repo}/resolve/main/{n}")
    def open(s,url,rng=None):
        for k in range(12):
            try: return u.urlopen(u.Request(url,headers={"Range":f"bytes={rng[0]}-{rng[1]-1}"} if rng else {}),timeout=60).read()
            except urllib.error.HTTPError as e:
                if e.code==404: raise
                err=e; time.sleep(35 if e.code==429 else 2+k)
            except Exception as e: err=e; time.sleep(1+k)
        raise err
    def signed(s,f):
        with s.lock:
            v=s.url.get(f)
            if v and time.time()-v[1]<1500: return v[0]
            for k in range(8):
                try: r=u.urlopen(u.Request(f"https://huggingface.co/{s.repo}/resolve/main/{f}",headers={"Range":"bytes=0-0"}),timeout=60); s.url[f]=(r.geturl(),time.time()); return r.geturl()
                except Exception as e: err=e; time.sleep(35 if getattr(e,"code",0)==429 else 3)
            raise err
    def rng(s,f,a,b):
        if s.local:
            with open(f"{s.repo}/{f}","rb") as h: h.seek(a); return h.read(b-a)
        for k in range(6):
            try:
                d=u.urlopen(u.Request(s.signed(f),headers={"Range":f"bytes={a}-{b-1}"}),timeout=60).read()
                if len(d)==b-a: return d
            except Exception as e: s.url.pop(f,None); time.sleep(1+k)
        raise IOError(f"{f} {a}")
    def head(s,f):
        if f not in s.h: n=struct.unpack("<Q",s.rng(f,0,8))[0]; s.h[f]=(json.loads(s.rng(f,8,8+n)),8+n)
        return s.h[f]
    def get(s,names):
        J=[]; out={}
        for n in names:
            f=s.map[n] if s.map else s.one; h,o=s.head(f); m=h[n]; a,b=m["data_offsets"]; buf=bytearray(b-a); out[n]=(buf,m); C=16<<20
            for x in range(a,b,C): J.append((buf,x-a,f,o+x,o+min(b,x+C)))
        def job(j): buf,p,f,a,b=j; d=s.rng(f,a,b); buf[p:p+len(d)]=d; s.bytes+=len(d)
        list(s.pool.map(job,J)); return {n:torch.frombuffer(b,dtype=DT[m["dtype"]][0]).view(m["shape"]).to(torch.bfloat16) for n,(b,m) in out.items()}
    def has(s,n): return n in (s.map if s.map else s.head(s.one)[0])
def rope(cfg,pos):
    d=cfg.get("head_dim") or cfg["hidden_size"]//cfg["num_attention_heads"]; f=1/(cfg.get("rope_theta",1e4)**(torch.arange(0,d,2).float()/d)); r=cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    if r.get("rope_theta"): f=1/(r["rope_theta"]**(torch.arange(0,d,2).float()/d))
    if (r.get("rope_type") or r.get("type"))=="llama3":
        w=2*math.pi/f; o=r["original_max_position_embeddings"]; lo,hi=o/r["low_freq_factor"],o/r["high_freq_factor"]; sm=(o/w-r["low_freq_factor"])/(r["high_freq_factor"]-r["low_freq_factor"]); f=torch.where(w>lo,f/r["factor"],torch.where(w<hi,f,(1-sm)*f/r["factor"]+sm*f))
    a=pos.float()[:,None]*f[None]; a=torch.cat([a,a],-1); return a.cos(),a.sin()
def rot(x,cs):
    h=x.shape[-1]//2; r=torch.cat([-x[...,h:],x[...,:h]],-1); return x*cs[0]+r*cs[1]
def norm(x,w,eps): y=x.float(); return (y*torch.rsqrt(y.pow(2).mean(-1,keepdim=True)+eps)*w.float()).to(torch.bfloat16)
class Run:
    """items: [(kind, question ids, answer ids)], pre: ids of the fixed start text, calib: list of id lists"""
    def __init__(s,src,pre,items,variants,calib,layers=None,log=None):
        s.S=src; c=s.c=src.cfg; s.pre=pre; s.items=items; s.V=[None]+variants; s.calib=calib; s.d=c["hidden_size"]; s.nh=c["num_attention_heads"]; s.hd=c.get("head_dim") or s.d//s.nh; s.eps=c.get("rms_norm_eps",1e-5); s.nl=c["num_hidden_layers"]; s.log=log; s.skip=1; s.ctok=torch.tensor([t for c in calib for t in c[1:]])
        s.P=len(pre); s.ids=[]; s.pos=[]; s.own=[]; s.isq=[]; s.sp=[]
        for k,(kind,q,a) in enumerate(items):
            t=q+a[:-1]; s.sp.append((len(s.ids),len(s.ids)+len(q),len(s.ids)+len(t))); s.ids+=t; s.pos+=range(s.P,s.P+len(t)); s.own+=[k]*len(t); s.isq+=[1]*len(q)+[0]*(len(t)-len(q))
        s.T=len(s.ids); o=torch.tensor(s.own); same=o[:,None]==o[None]; s.mask=torch.cat([torch.ones(s.T,s.P,dtype=torch.bool),same&torch.ones(s.T,s.T,dtype=torch.bool).tril()],1); s.cs=rope(c,torch.tensor(s.pos)); s.csP=rope(c,torch.arange(s.P)); s.csC=rope(c,torch.arange(max(map(len,calib)) if calib else 1))
    def attn(s,W,p,x,cs,mask=None,past=None,causal=False):
        B,T,_=x.shape; q,k,v=(F.linear(x,W[p+n]).view(B,T,-1,s.hd).transpose(1,2) for n in("self_attn.q_proj.weight","self_attn.k_proj.weight","self_attn.v_proj.weight")); cs=[y.to(q.dtype) for y in cs]
        if p+"self_attn.q_norm.weight" in W: q=norm(q,W[p+"self_attn.q_norm.weight"],s.eps); k=norm(k,W[p+"self_attn.k_norm.weight"],s.eps)
        q=rot(q,cs); k=rot(k,cs); kv=(k,v)
        if past is not None: k=torch.cat([past[0].expand(B,-1,-1,-1),k],2); v=torch.cat([past[1].expand(B,-1,-1,-1),v],2)
        r=s.nh//k.shape[1]; k=k.repeat_interleave(r,1); v=v.repeat_interleave(r,1); y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal); return F.linear(y.transpose(1,2).reshape(B,T,-1),W[p+"self_attn.o_proj.weight"]),kv
    def ffn(s,W,p,x): return F.silu(F.linear(x,W[p+"mlp.gate_proj.weight"]))*F.linear(x,W[p+"mlp.up_proj.weight"])
    def names(s,i):
        p=f"model.layers.{i}."; al=[n for n in (s.S.map or s.S.head(s.S.one)[0]) if n.startswith(p) and n.endswith("weight")]; return al
    def go(s):
        S=s.S; t0=time.time(); emb=S.get(["model.embed_tokens.weight"])["model.embed_tokens.weight"]; X=emb[torch.tensor(s.ids)][None].repeat(len(s.V),1,1); XP=emb[torch.tensor(s.pre)][None]; C=[emb[torch.tensor(c)][None] for c in s.calib]; tie=s.c.get("tie_word_embeddings",False); emb=emb if tie else None
        nx=ThreadPoolExecutor(1); fut=nx.submit(S.get,s.names(0)); s.use=[]; tot=0; tw=0
        for i in range(s.nl):
            t=time.time(); W=fut.result(); tw+=time.time()-t; fut=nx.submit(S.get,s.names(i+1)) if i+1<s.nl else None; p=f"model.layers.{i}."; na,nf=p+"input_layernorm.weight",p+"post_attention_layernorm.weight"
            if p+"self_attn.q_proj.weight" in W:
                y,kv=s.attn(W,p,norm(XP,W[na],s.eps),s.csP,causal=True); XP=XP+y; C=[c+s.attn(W,p,norm(c,W[na],s.eps),[z[:c.shape[1]] for z in s.csC],causal=True)[0] for c in C]
                y=torch.cat([s.attn(W,p,norm(X[v:v+1],W[na],s.eps),s.cs,mask=s.mask,past=kv)[0] for v in range(len(s.V))]); X=X+y
            elif p+"self_attn.linear_attn.weight" in W: f=lambda x:F.linear(norm(x,W[na],s.eps),W[p+"self_attn.linear_attn.weight"]); XP=XP+f(XP); C=[c+f(c) for c in C]; X=X+f(X)
            if p+"mlp.gate_proj.weight" in W:
                D=W[p+"mlp.down_proj.weight"]; dn=D.float().norm(dim=0); XP=XP+F.linear(s.ffn(W,p,norm(XP,W[nf],s.eps)),D); cx=[];cz=[]
                for k,c in enumerate(C): h=norm(c,W[nf],s.eps); z=s.ffn(W,p,h); cx.append(h[0,s.skip:]); cz.append(z[0,s.skip:]); C[k]=c+F.linear(z,D)
                cx=torch.cat(cx).float() if cx else None; cz=torch.cat(cz) if cz else None; st=s.stats(cx,cz,dn,W,p); u_=[1.0]
                for v,var in enumerate(s.V):
                    h=norm(X[v],W[nf],s.eps); z=s.ffn(W,p,h); s.sn=X[v].float().norm(dim=-1)
                    if var and var.get("core"): y,use=s.mixed(var,h,z,W,p); u_.append(use); X[v]+=y; continue
                    if var: z,use=s.cut(var,h,z,st,dn,W,p); u_.append(use)
                    X[v]+=F.linear(z,D)
                s.use.append((dn.numel(),u_[1:]))
            del W; tot=time.time()-t0
            if s.log and (i%s.log==0 or i==s.nl-1): print(f"layer {i+1}/{s.nl} {tot:.0f}s, read {S.bytes/1e9:.0f} GB, waited {tw:.0f}s",flush=True)
        fn=S.get(["model.norm.weight"])["model.norm.weight"]; head=emb if tie else S.get(["lm_head.weight"])["lm_head.weight"]; R=[]; ref=None
        idx=torch.cat([torch.arange(q-1,e) for _,q,e in s.sp]); own=torch.tensor(s.own)[idx]; tgt=torch.tensor([t for _,_,a in s.items for t in a])
        for v in range(len(s.V)):
            lp=F.log_softmax(F.linear(norm(X[v][idx],fn,s.eps),head).float(),-1); am=lp.argmax(-1)
            if v==0: ref=lp; r0=am
            if s.keep: s.LP.append(F.linear(norm(X[v][idx],fn,s.eps),head).float())
            kl=(ref.exp()*(ref-lp)).sum(-1); R.append(dict(same=(am==r0),kl=kl,hit=(am==tgt)))
        s.R=R; s.own2=own; return s.report()
    keep=False; LP=[]
    def stats(s,cx,cz,dn,W,p):
        f=f"{s.cache}/{p}pt" if getattr(s,"cache",None) else None
        if f and os.path.exists(f): return torch.load(f)
        st=s.stats0(cx,cz,dn,W,p)
        if f: os.makedirs(s.cache,exist_ok=True); torch.save(st,f)
        return st
    def stats0(s,cx,cz,dn,W,p):
        st={"mu":cz.float().mean(0),"um":F.linear(cx.to(torch.bfloat16),W[p+"mlp.up_proj.weight"]).float().abs().mean(0)}; need={y for v in s.V if v for y in v.get("fill","mean").split("+")}
        if "lin" in need:
            n=cx.shape[0]; X1=F.pad(cx,(0,1),value=float(cx.pow(2).mean().sqrt())); st["one"]=X1[0,-1].item(); Zc=cz.float()-st["mu"]; lam=s.c.get("_ridge",.03)
            if n>s.d: G=X1.T@X1; G+=torch.eye(s.d+1)*G.diagonal().mean()*lam; A=torch.linalg.solve(G,X1.T@Zc)
            else: G=X1@X1.T; G+=torch.eye(n)*G.diagonal().mean()*lam; A=X1.T@torch.linalg.solve(G,Zc)
            st["A"]=A.to(torch.bfloat16); Zc-=X1@A
        if "tok" in need:
            base=Zc if "lin" in need else cz.float()-st["mu"]; ct=s.ctok; tt=torch.tensor(s.ids); un,inv=tt.unique(return_inverse=True); Tb=torch.zeros(len(un),base.shape[1]); kap=s.c.get("_kap",2.0)
            for j,x in enumerate(un.tolist()):
                w=(ct==x).nonzero()[:,0]
                if len(w): Tb[j]=base[w].sum(0)/(len(w)+kap)
            st["T"]=Tb[inv]
        return st
    def fill(s,var,h,st):
        if var.get("fill","mean")=="zero": return torch.zeros(1,1)
        b=st["mu"][None]
        if "tok" in var.get("fill",""): b=b+st["T"]
        if "lin" in var.get("fill",""): b=b+F.linear(F.pad(h,(0,1),value=st["one"]).to(torch.bfloat16),st["A"].T).float()
        return b
    def score(s,var,h,z,b,st,dn,W,p):
        if var.get("chooser"):       # choose WITHOUT having the neurons: only a small copy of the gate (and maybe up) is at hand
            c=var["chooser"]; key=(p,c)
            if getattr(s,"_ck",None)!=p: s._ck=p; s._cw={}
            if c not in s._cw:
                G,U=W[p+"mlp.gate_proj.weight"].float(),W[p+"mlp.up_proj.weight"].float(); kind,n=c.split(":"); n=int(n)
                def low(A):
                    B=A.view(A.shape[0],-1,32)
                    if n==1: return (B.sign()*B.abs().mean(-1,keepdim=True)).view_as(A)
                    if n==2: r=B.pow(2).mean(-1,keepdim=True).sqrt(); return (((B/r).clamp(-1.49,1.49)+.5).round()-.5).mul(r).view_as(A)       # 4 levels
                    m=B.abs().amax(-1,keepdim=True)/(2**(n-1)-1); return ((B/m).round()*m).view_as(A)
                def rank(A): Q=torch.randn(A.shape[1],n+16); Y=A@Q; Y=A@(A.T@Y); q,_=torch.linalg.qr(Y); return (q,q.T@A)
                s._cw[c]=(low(G).to(torch.bfloat16),low(U).to(torch.bfloat16) if kind=="both" else None) if kind!="rank" else (rank(G),rank(U))
            G,U=s._cw[c]
            if c.startswith("rank"): g=F.silu((h.float()@G[1].T)@G[0].T); up=(h.float()@U[1].T)@U[0].T; return (g*up-b).abs()*dn
            g=F.silu(F.linear(h,G)).float()
            return (g*F.linear(h,U).float()-b).abs()*dn if U is not None else g.abs()*st["um"]*dn
        e=z.float()-b
        if var.get("by")=="align": D=W[p+"mlp.down_proj.weight"]; r=F.linear(e.to(D.dtype),D); g=e*F.linear(r,D.T).float(); return (2*g-(e*dn)**2).clamp_min(0).sqrt()      # how much each neuron would shrink what is still missing
        return e.abs()*dn
    def cut(s,var,h,z,st,dn,W,p):
        b=s.fill(var,h,st); a=s.score(var,h,z,b,st,dn,W,p); ff=dn.numel(); k=max(1,int(ff*var.get("k",.01))); M=torch.zeros_like(z,dtype=torch.bool); U=[]; O=[]
        if var["mode"]=="word" or var["mode"]=="grow": own=(a>var["thr"]*s.sn[:,None]) if "thr" in var else torch.zeros_like(M).scatter_(1,a.topk(k,1).indices,True)
        for q0,q1,e in s.sp:
            if var["mode"]=="word": M[q0:e]=own[q0:e]; U.append(own[q0:e].any(0).float().mean().item()); continue
            if var["mode"]=="grow":     # every word brings its own; what was brought stays
                if var.get("kq"): Q=torch.zeros_like(own[q0:q1]).scatter_(1,a[q0:q1].topk(max(1,int(ff*var["kq"])),1).indices,True).any(0)
                else: Q=own[q0:q1].any(0)
                M[q0:q1]=Q; M[q1:e]=Q|(own[q1:e].int().cumsum(0)>0); U.append((Q|own[q1:e].any(0)).float().mean().item()); continue
            x=a[q0:q1]; x=x*x; x=x/x.sum(1,keepdim=True); S=torch.zeros(ff,dtype=torch.bool); S[x.sum(0).topk(k).indices]=True; M[q0:e]=S; U.append(k/ff)     # one choice from the question
        return torch.where(M,z,b.to(z.dtype)),U
    def lowbit(s,A,kind,G=64):
        B=A.float().view(A.shape[0],-1,G)
        if kind=="1": C=B.sign()*B.abs().mean(-1,keepdim=True)
        elif kind=="t":                                     # three levels; the step is refitted twice
            a=B.abs().mean(-1,keepdim=True)*1.2
            for _ in range(3): m=B.abs()>a/2; a=(B.abs()*m).sum(-1,keepdim=True)/m.sum(-1,keepdim=True).clamp_min(1)
            C=B.sign()*m*a
        else:
            n=int(kind); r=B.pow(2).mean(-1,keepdim=True).sqrt(); st=r*{2:.996,3:.586}[n]; L=2**n; q=((B/st+.5).round()-.5).clamp(-(L-1)/2,(L-1)/2); st=(B*q).sum(-1,keepdim=True)/(q*q).sum(-1,keepdim=True); C=q*st
        return C.view_as(A).to(torch.bfloat16)
    def mixed(s,var,h,z,W,p):
        """the core holds a very rough copy of every neuron; the important ones are borrowed in full quality"""
        if getattr(s,"_mk",None)!=p: s._mk=p; s._mw={}
        c=var["core"]
        if c not in s._mw: s._mw[c]=[s.lowbit(W[p+f"mlp.{n}_proj.weight"],c) for n in("gate","up","down")]; s._mw[c].append(s._mw[c][2].float().norm(dim=0))
        G,U,D,dn=s._mw[c]
        if "only" in var:      # real neurons in some layers, the rough copy everywhere else
            i=int(p.split(".")[2]); a,b=var["only"]
            if a<=i<b: return F.linear(z,W[p+"mlp.down_proj.weight"]),[1.0]*len(s.sp)
            return F.linear(F.silu(F.linear(h,G))*F.linear(h,U),D),[0.0]*len(s.sp)
        zl=F.silu(F.linear(h,G))*F.linear(h,U); ff=dn.numel(); k=int(ff*var["k"]); a=zl.float().abs()*dn; M=torch.zeros_like(zl,dtype=torch.bool); use=[]; own=torch.zeros_like(M)
        if k: own.scatter_(1,a.topk(k,1).indices,True)
        for q0,q1,e in s.sp: Q=own[q0:q1].any(0); M[q0:q1]=Q; M[q1:e]=Q|(own[q1:e].int().cumsum(0)>0); use.append(M[e-1].float().mean().item())
        return F.linear(z*M,W[p+"mlp.down_proj.weight"])+F.linear(zl*~M,D),use
    def report(s):
        out=[]
        for v,var in enumerate(s.V):
            r=s.R[v]; row={"variant":var or "full"}
            for kind in dict.fromkeys(k for k,_,_ in s.items):
                it=[k for k,x in enumerate(s.items) if x[0]==kind]; sel=torch.isin(s.own2,torch.tensor(it)); wh=[bool(r["same"][s.own2==k].all()) for k in it]; hit=[bool(r["hit"][s.own2==k].all()) for k in it]; row[kind]=dict(whole=sum(wh)/len(it),words=r["same"][sel].float().mean().item(),kl=r["kl"][sel].mean().item(),right=sum(hit)/len(it))
                if var: w=sum(f for f,_ in s.use); row[kind]["neurons"]=sum(f*sum(uu[v-1][k] for k in it)/len(it) for f,uu in s.use)/w
            out.append(row)
        return out
def show(out):
    for r in out: print(f"{str(r['variant']):62s}"+"  ".join(f"{k}: words {x['words']:.0%} whole {x['whole']:.0%} right {x['right']:.0%} kl {x['kl']:.2f} fetched {x.get('neurons',1):.0%}" for k,x in r.items() if k!="variant"),flush=True)
