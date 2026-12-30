"""A small fixed core with real, dynamic parameters. Experts are fetched from Hugging Face when the router asks for them;
rows of a big lookup table are fetched when the words themselves point at them. Works with models split into several files."""
import ctypes,json,os,re,subprocess,sys,time,threading
from concurrent.futures import ThreadPoolExecutor
import requests
LIBC=ctypes.CDLL(None,use_errno=True); LIBC.fallocate.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int64,ctypes.c_int64]
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE+"/../5-batches/llama.cpp/gguf-py"); from gguf import GGUFReader
PART=16<<20
class Remote:
    """reads any byte range of one file on Hugging Face"""
    def __init__(s,repo,file,workers=96):
        s.url=f"https://huggingface.co/{repo}/resolve/main/{file}"; s.local=threading.local(); s.lock=threading.Lock(); s.pool=ThreadPoolExecutor(workers); s.addr=None; s.bytes=s.calls=0; s.size=None; s.direct()
    def direct(s):
        with s.lock:
            if s.addr and time.time()-s.at<2400: return s.addr
            for n in range(6):
                r=requests.get(s.url,headers={"Range":"bytes=0-0"},timeout=60)
                if r.status_code in(200,206): s.addr=r.url; s.at=time.time(); s.size=int(r.headers["Content-Range"].split("/")[1]); return s.addr
                time.sleep(20)
            r.raise_for_status(); raise RuntimeError("no address")
    def read(s,a,n):
        n=min(n,s.size-a)
        if n<=0: return b""
        if not hasattr(s.local,"s"): s.local.s=requests.Session()
        for k in range(6):
            try:
                r=s.local.s.get(s.direct(),headers={"Range":f"bytes={a}-{a+n-1}"},timeout=60)
                if r.status_code==206 and len(r.content)==n: s.bytes+=n; s.calls+=1; return r.content
                if r.status_code in(401,403): s.at=0
            except requests.RequestException: pass
            time.sleep(.5*2**k)
        raise RuntimeError(f"could not read {n} bytes at {a}")
class Live:
    def __init__(s,repo,files,folder,threads=2,ctx=1024,say=print,cap_gb=1e9):
        """files: all the parts of the model, in order. Positions are kept as (part, offset)."""
        os.makedirs(folder,exist_ok=True); s.rs=[Remote(repo,f,48) for f in files]; s.paths=[folder+"/"+os.path.basename(f) for f in files]; s.cap=cap_gb*1e9; s.last={}; s.now=0; s.note=folder+"/have.json"; new=not os.path.exists(s.note); t=time.time(); s.log=None
        if new:
            for p,q in zip(s.paths,s.rs):
                with open(p,"wb") as f: f.truncate(q.size)
        s.fds=[os.open(p,os.O_RDWR) for p in s.paths]; s.have=json.load(open(s.note)) if not new else {"core":False,"experts":{},"rows":[]}; s.exp={}; core=[]; s.p_exp=s.p_core=s.p_tab=s.b_tab=0; s.tab=None
        for i,p in enumerate(s.paths):
            n=0
            while True:
                if new: s.fill([((i,n),PART)]); n+=PART
                try: R=GGUFReader(p); break
                except Exception:
                    if not new or n>200<<20: raise
            f=lambda k:next((v.contents() for q,v in R.fields.items() if q.endswith(k)),None)
            if i==0: s.n_exp=f(".expert_count"); s.used=f(".expert_used_count")
            for x in R.tensors:
                m=re.match(r"blk\.(\d+)\.ffn_\w+_exps\.weight",x.name)
                if m: s.exp.setdefault(int(m[1]),[]).append(((i,int(x.data_offset)),int(x.n_bytes)//s.n_exp)); s.p_exp+=int(x.n_elements)
                elif x.name=="per_layer_token_embd.weight": s.tab=((i,int(x.data_offset)),int(x.n_bytes)//int(x.shape[1])); s.p_tab=int(x.n_elements); s.b_tab=int(x.n_bytes)
                else: core.append(((i,int(x.data_offset)),int(x.n_bytes))); s.p_core+=int(x.n_elements)
        s.b_exp=sum(z for v in s.exp.values() for _,z in v)*s.n_exp; s.b_core=sum(z for _,z in core); s.per=s.b_exp//(len(s.exp)*s.n_exp); s.par=s.p_exp//(len(s.exp)*s.n_exp)
        if not s.have["core"]: s.fill([((i,a+k),min(PART,z-k)) for (i,a),z in core for k in range(0,z,PART)]); s.have["core"]=True; s.save()
        s.core_s=time.time()-t; say(f"always here: {s.p_core/1e9:.2f} billion parameters, {s.b_core/1e9:.2f} GB, ready in {s.core_s:.0f} s. On Hugging Face: {s.p_exp/1e9:.1f} billion in {len(s.exp)*s.n_exp} experts of {s.per/1e6:.2f} MB, and {s.p_tab/1e9:.1f} billion in a table of {s.b_tab//max(1,(s.tab or (0,1))[1])/1e6:.0f} million rows of {(s.tab or (0,0))[1]} bytes")
        s.p=subprocess.Popen([HERE+"/engine",s.paths[0],str(threads),str(ctx),"fetch"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open("/tmp/engine2.log","w"))
        for l,e in s.have["experts"].items(): e and s.put(f"H {l} "+" ".join(map(str,e)))
        s.tcalls=s.tbytes=0; s.tsec=0
        assert s.p.stdout.readline().strip()==b"R",open("/tmp/engine2.log").read()[-500:]
    def save(s): json.dump(s.have,open(s.note+".t","w")); os.replace(s.note+".t",s.note)
    def put(s,x): s.p.stdin.write(x.encode()+b"\n"); s.p.stdin.flush()
    def fill(s,parts):
        def one(q): (i,a),n=q; os.pwrite(s.fds[i],s.rs[i].read(a,n),a)
        list(s.rs[0].pool.map(one,parts))
    def get(s,l,E):
        parts=[]; 
        for (f,off),z in s.exp[l]:
            run=None
            for e in E:                                                                        # neighbours are read together
                if run and e==run[1]+1 and (e-run[0])*z<8<<20: run[1]=e
                else:
                    if run: parts.append(((f,off+run[0]*z),(run[1]-run[0]+1)*z))
                    run=[e,e]
            parts.append(((f,off+run[0]*z),(run[1]-run[0]+1)*z))
        s.fill(parts)
        if getattr(s,'log',None) is not None: s.log.append((round(time.time(),3),l,list(E)))
        s.have["experts"].setdefault(str(l),[]).extend(E)
    def rows(s,R):                                   # only the table rows that these words point at
        t=time.time(); (f,o),z=s.tab; s.fill([((f,o+i*z),z) for i in R]); s.tcalls+=len(R); s.tbytes+=len(R)*z; s.tsec+=time.time()-t
    @property
    def bytes(s): return sum(r.bytes for r in s.rs)
    def free(s,keep=0.0):
        """drops the experts that were used least recently until the disk copy is under `keep` of the cap"""
        A=sorted((s.last.get((l,e),0),l,e) for l,E in s.have["experts"].items() for e in E); n=len(A)-int(s.cap*keep/s.per); D={}
        for _,l,e in A[:max(0,n)]: D.setdefault(l,[]).append(e)
        for l,E in D.items():
            for e in E:
                for (f,off),z in s.exp[int(l)]: LIBC.fallocate(s.fds[f],3,off+e*z,z)
            s.have["experts"][l]=[e for e in s.have["experts"][l] if e not in set(E)]; s.put(f"E {l} "+" ".join(map(str,E)))
        s.save(); return max(0,n)
    def count(s): return sum(map(len,s.have["experts"].values()))
    def ask(s,prompt,most=60,on=None,k=0,mode=0,tau=9):
        if s.count()*s.per>s.cap*.55: s.free(.5)
        s.now+=1; c0,b0,r0,q0=s.count(),s.bytes,s.tcalls,s.tsec; s.put(f"Q {most} {k} {mode} {tau} "+prompt.replace("\n","\x01")); out=b""
        while True:
            q=s.p.stdout.readline()
            if not q: raise RuntimeError("engine stopped: "+open("/tmp/engine.log").read()[-400:])
            if q[:2]==b"F ": v=list(map(int,q.split()[1:])); s.get(v[0],v[1:]); s.put("ok")
            elif q[:2]==b"B ": s.rows(list(map(int,q.split()[1:]))); s.put("ok")
            elif q[:2]==b"T ": out+=q[2:-1].replace(b"\x01",b"\n"); on and on(out.decode(errors="ignore"))
            elif q[:2]==b"U ":
                v=q.split()[1:]; l=v[0].decode()
                for e in v[1:]: s.last[(l,int(e))]=s.now
            elif q[:1]==b"D": d=q.split(); s.save(); return dict(text=out.decode(errors="ignore").strip(),read=int(d[1]),wrote=int(d[2]),wait_s=float(d[3]),total_s=float(d[4]),new=s.count()-c0,used=int(d[5]),mb=round((s.bytes-b0)/1e6),rows=s.tcalls-r0,rows_s=round(s.tsec-q0,2),have=s.count(),share=s.count()/(len(s.exp)*s.n_exp))
            elif q[:1]==b"X": raise RuntimeError("decode failed")
    def close(s): s.p.stdin.close(); s.p.wait(); [os.close(f) for f in s.fds]
