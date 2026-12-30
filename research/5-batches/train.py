"""A big normal model is read from Hugging Face a few billion parameters at a time, used, and dropped. Nothing of it stays here."""
import os,sys,re,json,time,ctypes,threading,subprocess,random
from concurrent.futures import ThreadPoolExecutor
import requests
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE+"/llama.cpp/gguf-py"); from gguf import GGUFReader
PART=8<<20; LIBC=ctypes.CDLL(None,use_errno=True); LIBC.fallocate.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_longlong,ctypes.c_longlong]
class Remote:
    def __init__(s,url,workers=64):
        s.url=url; s.local=threading.local(); s.lock=threading.Lock(); s.pool=ThreadPoolExecutor(workers); s.addr=None; s.bytes=0; s.disk=None if url.startswith("http") else os.open(url,os.O_RDONLY); s.direct()
    def direct(s):
        if s.disk is not None: s.size=os.fstat(s.disk).st_size; return
        with s.lock:
            if s.addr and time.time()-s.at<2400: return s.addr
            for n in range(8):
                r=requests.get(s.url,headers={"Range":"bytes=0-0"},timeout=60)
                if r.status_code in(200,206): s.addr=r.url; s.at=time.time(); s.size=int(r.headers["Content-Range"].split("/")[1]); return s.addr
                time.sleep(35 if r.status_code==429 else 5)
            r.raise_for_status(); raise RuntimeError("no address")
    def read(s,a,n):
        n=min(n,s.size-a)
        if s.disk is not None: s.bytes+=n; return os.pread(s.disk,n,a)
        if not hasattr(s.local,"s"): s.local.s=requests.Session()
        for k in range(9):
            try:
                r=s.local.s.get(s.direct(),headers={"Range":f"bytes={a}-{a+n-1}"},timeout=60)
                if r.status_code==206 and len(r.content)==n: s.bytes+=n; return r.content
                if r.status_code in(401,403): s.at=0
            except requests.RequestException: s.local.s=requests.Session()
            time.sleep(.4*1.7**k)
        raise RuntimeError(f"could not read {n} bytes at {a}")
class Train:
    """at most `gb` of the big model is in memory at any moment: one group in use, one arriving"""
    def __init__(s,big,small,gb=2.8,threads=2,ctx=4096,words=1536,seqs=32,say=print,mem="/dev/shm/big.gguf",keep=0):
        s.r=Remote(big); s.mem=mem; s.say=say; t=time.time(); 
        if os.path.exists(mem): os.remove(mem)
        with open(mem,"wb") as f: f.truncate(s.r.size)
        s.fd=os.open(mem,os.O_RDWR); n=0
        while True:
            s.fill([(n,PART)]); n+=PART
            try: R=GGUFReader(mem); break
            except Exception:
                if n>120<<20: raise
        layers={}; tail=[]; core=[]; s.rows=None; names={x.name for x in R.tensors}; s.params=sum(int(x.n_elements) for x in R.tensors)
        for x in R.tensors:
            a,z=int(x.data_offset),int(x.n_bytes); m=re.match(r"blk\.(\d+)\.",x.name)
            if m: layers.setdefault(int(m[1]),[]).append((a,z,int(x.n_elements)))
            elif x.name=="token_embd.weight" and "output.weight" in names: s.rows=(a,z//int(x.shape[1]))
            elif x.name=="output.weight": tail.append((a,z,int(x.n_elements)))
            else: core.append((a,z))
        for i in layers: core+=[(a,z) for a,z,q in layers[i] if q<70000]; layers[i]=[x for x in layers[i] if x[2]>=70000]       # the tiny scale lists stay
        nl=len(layers); size=[sum(z for _,z,_ in layers[i]) for i in range(nl)]; cap=gb*1e9/2; s.groups=[]; cur=[]; c=0
        for i in range(nl):
            if cur and c+size[i]>cap: s.groups.append(cur); cur=[]; c=0
            cur.append(i); c+=size[i]
        s.groups.append(cur); s.ends=[g[-1] for g in s.groups]; s.parts=[[(a,z) for i in g for a,z,_ in layers[i]] for g in s.groups]+[[(a,z) for a,z,_ in tail]]; s.par=[sum(q for i in g for _,_,q in layers[i]) for g in s.groups]+[sum(q for *_,q in tail)]
        s.fill([(a+i,min(PART,z-i)) for a,z in core for i in range(0,z,PART)]); s.G=len(s.parts); s.ready={}; s.lock=threading.Lock(); s.one=ThreadPoolExecutor(1); s.inmem=0; s.peak=0; s.passes=[]
        s.p=subprocess.Popen([HERE+"/train",small,mem,str(threads),str(ctx),str(words),str(seqs)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open("/tmp/train.err","w")); l=s.p.stdout.readline()
        if l.strip()!=b"R": raise RuntimeError(open("/tmp/train.err").read()[-600:])
        s.put("L "+" ".join(map(str,s.ends))); s.stay=min(keep,s.G-2) if keep else 0; s.home=set(); s.put(f"K {s.stay}")
        say(f"{s.params/1e9:.1f} billion parameters, {s.r.size/1e9:.1f} GB, in {s.G} groups; largest group {max(s.par)/1e9:.2f} billion, so at most {max(s.par[i]+s.par[(i+1)%s.G] for i in range(s.G))/1e9:.1f} billion in memory at once; ready in {time.time()-t:.0f} s")
    def put(s,x): s.p.stdin.write(x.encode()+b"\n"); s.p.stdin.flush()
    def fill(s,parts):
        def one(q): d=s.r.read(*q); os.pwrite(s.fd,d,q[0])
        list(s.r.pool.map(one,parts))
    def _load(s,g):
        t=time.time(); s.fill([(a+i,min(PART,z-i)) for a,z in s.parts[g] for i in range(0,z,PART)])
        with s.lock: s.inmem+=s.par[g]; s.peak=max(s.peak,s.inmem)
        return time.time()-t
    def ahead(s,g):
        g%=s.G
        while g in s.home: g=(g+1)%s.G
        if g not in s.ready: s.ready[g]=s.one.submit(s._load,g)
    def drop(s,g):
        f=s.ready.pop(g,None)
        if f is None: return
        f.result()
        for a,z in s.parts[g]:                       # whole pages only; the edges are shared with a neighbour
            b=(a+4095)//4096*4096; e=(a+z)//4096*4096
            if e>b: LIBC.fallocate(s.fd,3,b,e-b)
    def run(s,asks,most=60,draft=48,branches=0,blen=8,tau=1.0,fill=320,on=None,marks=None,carry=None,looks=0):
        """asks: list of (small prompt, big prompt). looks: how many passes the big model gets before the small one finishes alone (0 = no limit). Returns the big model's answers, checked word by word"""
        out=[{} for _ in asks]; t0=time.time(); b0=s.r.bytes; n0=len(s.passes); m=most if isinstance(most,list) else [most]*len(asks)
        s.put("N "+(marks or ""))                    # marks: one pass only, and write down how much every neuron mattered
        for i,(a,b) in enumerate(asks):
            s.put(f"A {i} {m[i]} "+(a+"\t"+b).replace("\n","\x01"))
            if carry: s.put(f"C {carry[i][0]} "+" ".join(map(str,carry[i][1])))
        s.ahead(0); s.ahead(1); s.put(f"RUN {draft} {branches} {blen} {tau} {fill} {looks}")
        while True:
            l=s.p.stdout.readline().decode(errors="ignore").rstrip("\n")
            if not l and s.p.poll() is not None: raise RuntimeError("engine stopped: "+open("/tmp/train.err").read()[-400:])
            k,_,v=l.partition(" ")
            if k=="W": a,z=s.rows if s.rows else (0,0); s.fill([(a+int(i)*z,z) for i in v.split()] if s.rows else []); s.put("ok")
            elif k=="G": g=int(v); s.ahead(g); s.ready[g].result(); s.put("ok")
            elif k=="X":
                s.drop(int(v)); int(v)<s.stay and s.home.add(int(v)); s.ahead(int(v)+1)
            elif k=="Z":
                with s.lock: s.inmem-=s.par[int(v)]
            elif k=="U": q=v.split(); out[int(q[0])].update(end=q[1]=="1",ids=[int(x) for x in q[2:]])
            elif k=="S": i,_,x=v.partition(" "); out[int(i)]["draft"]=x.replace("\x01","\n")
            elif k=="T": i,n,p,x=v.split(" ",3) if v.count(" ")>2 else (*v.split(" "),""); out[int(i)].update(text=x.replace("\x01","\n"),words=int(n),passes=int(p),sec=round(time.time()-t0,1)); on and on(int(i),out[int(i)])
            elif k=="P": q=v.split(); d=dict(questions=int(q[2]),checked=int(q[4]),kept=int(q[6]),write=float(q[8]),check=float(q[10]),wait=float(q[12]),unpack=float(q[14])); s.passes.append(d); s.say(f"  pass {q[0]}: {d['questions']} questions, {d['checked']} words checked, {d['kept']} kept | writing {d['write']:.0f} s, checking {d['check']:.0f} s (waiting for parameters {d['wait']:.0f} s, unpacking {d['unpack']:.0f} s)")
            elif k=="END": break
            elif l: raise RuntimeError(l)
        m_=[int(l.split()[1])/1e6 for l in open(f'/proc/{s.p.pid}/status') if l.startswith(('VmHWM','RssAnon'))]; s.stats=dict(ram_peak=round(m_[0],1),sec=round(time.time()-t0,1),gb=round((s.r.bytes-b0)/1e9,1),passes=len(s.passes)-n0,peak_b=round(s.peak/1e9,2)); return out
    def close(s):
        try: s.p.stdin.close(); s.p.wait(20)
        except Exception: s.p.kill()
        os.close(s.fd); os.path.exists(s.mem) and os.remove(s.mem)
SMALL=HERE+"/small.gguf"
HF="https://huggingface.co/"
BIG=dict(q8=HF+"Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",q14=HF+"unsloth/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_0.gguf",q32=HF+"unsloth/Qwen3-32B-GGUF/resolve/main/Qwen3-32B-Q4_0.gguf",q72=HF+"bartowski/Qwen2.5-72B-Instruct-GGUF/resolve/main/Qwen2.5-72B-Instruct-Q4_0.gguf")
def wrap(q,big="q32",hist=""):
    a=f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"; return hist+a, hist+a+("" if big=="q72" else "<think>\n\n</think>\n\n")
