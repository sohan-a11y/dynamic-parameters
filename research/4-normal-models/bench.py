"""How few feed-forward neurons does a normal LLM need for one request? Teacher-forced: the full model's own answer is replayed and every word is checked."""
import torch,json,sys,os,time,re,math,io,urllib.request as u
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_grad_enabled(False); torch.set_num_threads(2); sys.path.insert(0,"/home/claude/moe"); from q import T
B="/home/claude/repo/bench/"
CHAT=["I feel nervous before my first job interview tomorrow. What should I do?","Explain what an API is to a ten year old.","Suggest three names for a small bakery and say why.","My plant has yellow leaves. What could be wrong?","Write a short polite email asking my landlord to fix the heater.","What is the difference between a virus and a bacteria?","Plan a simple dinner for four people with one vegetarian.","Give me two reasons for and two reasons against working from home.","How does a refrigerator keep food cold?","Tell me a short story about a lost umbrella."]
CODE=["Write a Python function is_palindrome(s) that ignores case and spaces.","Write a Python function that returns the n-th Fibonacci number without recursion.","Write a Python function merge(a, b) that merges two sorted lists.","Write a Python function that counts how often each word appears in a text.","Write a Python function binary_search(a, x) that returns the index or -1.","Write a Python function that returns all prime numbers below n.","Write a JavaScript function that reverses a string.","Write an SQL query that returns the five customers with the highest total order amount.","Write a Python function that flattens a nested list.","Write a Python function that checks whether brackets are balanced."]
def text(repo,file,col,n):
    import pyarrow.parquet as pq
    f="/tmp/hf/"+repo.replace("/","_")+".parquet"
    if not os.path.exists(f):
        for k in range(5):
            try: open(f,"wb").write(u.urlopen(f"https://huggingface.co/datasets/{repo}/resolve/main/{file}",timeout=60).read()); break
            except Exception as e: err=e; time.sleep(30)
        else: raise err
    return "\n".join(x for x in pq.read_table(f)[col].to_pylist()[:4000] if x and len(x)>40)[:n]
class Bench:
    def __init__(s,path,right_only=True):
        s.tok=AutoTokenizer.from_pretrained(path); s.m=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16).eval(); s.L=s.m.model.layers; s.nl=len(s.L); s.d=s.m.config.hidden_size; s.ff=s.m.config.intermediate_size; s.cfg=None; s.mode="off"
        s.dn=torch.stack([l.mlp.down_proj.weight.float().norm(dim=0) for l in s.L]); P=sum(p.numel() for p in s.m.parameters()); s.P=P; s.Pffn=3*s.d*s.ff*s.nl
        for i,l in enumerate(s.L): l.mlp.forward=(lambda x,i=i:s.mlp(i,x))
        s.name=os.path.basename(path)
    def mlp(s,i,x):
        M=s.L[i].mlp; X=x[0]; g=M.gate_proj(X); up=M.up_proj(X); z=F.silu(g)*up
        if s.mode=="learn":
            k=slice(1,None); Zf,Xf=z[k].float(),X[k].float(); s.sz[i]+=Zf.sum(0); s.su[i]+=up[k].float().abs().sum(0); s.sa[i]+=F.silu(g[k].float()).abs().sum(0); 
            if s.lin: X1=F.pad(Xf,(0,1),value=1.0); s.XX[i]+=X1.T@X1; s.XZ[i]+=X1.T@Zf
        if s.mode=="cut": z=s.cut(i,X,g,z)
        return M.down_proj(z)[None]
    def learn(s,ntok=40000,lin=False):
        s.lin=lin; s.sz=torch.zeros(s.nl,s.ff); s.su=torch.zeros(s.nl,s.ff); s.sa=torch.zeros(s.nl,s.ff)
        if lin: s.XX=[torch.zeros(s.d+1,s.d+1) for _ in s.L]; s.XZ=[torch.zeros(s.d+1,s.ff) for _ in s.L]
        W=text("Salesforce/wikitext","wikitext-2-raw-v1/train-00000-of-00001.parquet","text",400000); C=text("google-research-datasets/mbpp","full/train-00000-of-00001.parquet","code",120000); w=s.tok(W)["input_ids"][:int(ntok*.7)]; c=s.tok(C)["input_ids"][:int(ntok*.3)]; I=w+c; s.mode="learn"; n=0
        for a in range(0,len(I),512): s.m.model(torch.tensor([I[a:a+512]])); n+=len(I[a:a+512])-1
        s.mode="off"; s.mu=s.sz/n; s.um=s.su/n; s.am=s.sa/n
        if lin:
            s.A=[]
            for i in range(s.nl): R=s.XX[i]; R=R+torch.eye(s.d+1)*R.diagonal().mean()*1e-2; s.A.append(torch.linalg.solve(R,s.XZ[i]).to(torch.bfloat16)); s.XX[i]=s.XZ[i]=None      # each neuron's best straight-line guess from the layer's input
    def build(s,kinds=("fact","code","chat"),n=(40,10,10),most=(12,60,60)):
        E=[]; pre=s.tok.apply_chat_template([{"role":"user","content":"@@"}],add_generation_prompt=True,tokenize=False); a,b=pre.split("@@"); s.pre=len(s.tok(a,add_special_tokens=False)["input_ids"]); s.suf=len(s.tok(b,add_special_tokens=False)["input_ids"])
        Q=[(q+" Answer in a few words.",[x],1) for l in T.values() for q,x in l]+[(q["question"]+" Reply with only the name, place, year or word.",q["accept"],0) for f in("questions.json","live24.json") for q in json.load(open(B+f))]
        for kind,k,mo in zip(("fact","code","chat"),n,most):
            if kind not in kinds: continue
            src=Q if kind=="fact" else [(q,None,0) for q in (CODE if kind=="code" else CHAT)]; got=0
            if kind=="fact": src=src[::-1]
            for q,acc,rx in src:
                if got>=k: break
                p=s.tok(a+q+b,add_special_tokens=False)["input_ids"]; o=s.m.generate(torch.tensor([p]),max_new_tokens=mo,do_sample=False,pad_token_id=0)[0].tolist()[len(p):]; t=s.tok.decode(o,skip_special_tokens=True)
                if kind=="fact" and not (bool(re.search(acc[0],t.lower())) if rx else any(x.lower() in t.lower() for x in acc)): continue
                E.append((kind,p,o,q,t)); got+=1
        s.E=E; return E
    def cut(s,i,X,g,z):
        c=s.cfg; n,Tn=s.n,X.shape[0]; dn=s.dn[i]; fill=c.get("fill","mean"); zf=z.float(); base=None
        if fill=="mean": base=s.mu[i].expand_as(zf)
        elif fill=="zero": base=torch.zeros_like(zf)
        else: base=(F.pad(X,(0,1),value=1.0)@s.A[i]).float()
        sc=c.get("score","gate")
        if sc=="true": a=(zf-base).abs()*dn
        elif sc=="gate": a=F.silu(g.float()).abs()*s.um[i]*dn
        elif sc=="gatedev": a=(F.silu(g.float()).abs()-s.am[i]).clamp_min(0)*s.um[i]*dn
        if fill=="lin" and sc!="true": a=a*s.res[i] if hasattr(s,"res") else a
        a=a*a if c.get("sq",1) else a
        if c.get("norm",1): a=a/a.sum(1,keepdim=True)
        pre=s.pre if c.get("exact",1) else 0; w=torch.ones(n); w[n-s.suf:]=c.get("ws",1.0); w[n-1]=max(c.get("wl",1.0),c.get("ws",1.0))
        P=a[pre:n]*w[pre:n,None]
        if "cover" in c:                                       # every word brings its own neurons until this share of its effect is covered
            C=c["cover"]; v,o=a.sort(1,descending=True); k=(v.cumsum(1)<C*v.sum(1,keepdim=True)); own=torch.zeros_like(a,dtype=torch.bool); own.scatter_(1,o,k); S=own[pre:n].any(0)
        else: S=torch.zeros(s.ff,dtype=torch.bool); S[(P.max(0).values if c.get("vote")=="max" else P.sum(0)).topk(max(1,int(s.ff*c["F"]))).indices]=True
        if c.get("add",0) and Tn>n-1:
            q=torch.zeros_like(a[n-1:],dtype=torch.bool); q.scatter_(1,a[n-1:].topk(max(1,int(s.ff*c["add"])),1).indices,True); 
            M=torch.cat([S.expand(n-1,-1),S|(q.cumsum(0)>0)]) 
        else: M=S.expand(Tn,-1)
        M=M.clone(); 
        if c.get("exact",1): M[:s.pre]=True
        if i in c.get("full",()): M[:]=True
        s.use[i]=float(M[-1].float().mean()); s.use0[i]=float(S.float().mean())
        return torch.where(M,zf,base).to(z.dtype)
    def run(s,quiet=False,**c):
        s.cfg=c; s.mode="cut"; R={}; t0=time.time()
        for kind,p,o,q,t in s.E:
            s.n=len(p); s.use=[1.0]*s.nl; s.use0=[1.0]*s.nl; h=s.m(torch.tensor([p+o[:-1]])).logits[0,len(p)-1:].argmax(-1).tolist(); ok=[x==y for x,y in zip(h,o)]; r=R.setdefault(kind,[]); r.append((all(ok),sum(ok)/len(ok),sum(s.use)/s.nl,sum(s.use0)/s.nl))
        s.mode="off"; out={k:tuple(sum(x[j] for x in v)/len(v) for j in range(4)) for k,v in R.items()}
        if not quiet: print(f"{str({k:v for k,v in c.items()}):92s}","  ".join(f"{k}: whole {v[0]:.0%} words {v[1]:.0%} neurons {v[2]:.0%}" for k,v in out.items()),f"{time.time()-t0:.0f}s",flush=True)
        return out
