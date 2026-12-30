import sys,json,time; sys.path.insert(0,"/home/claude/batch"); sys.path.insert(1,"/home/claude/live2")
import importlib.util
def mod(n,p): s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
sys.path.insert(0,"/tmp/lc/src/gguf-py"); mod("live","/home/claude/live2/live.py"); from suite import SETS
sys.argv=["t1.py",sys.argv[1]]+sys.argv[2:]; t1=mod("t1","/home/claude/live2/t1.py"); L=t1.load(18)
name,k,mode,tau,out=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),sys.argv[6]; pick=[int(x) for x in sys.argv[7].split(",")] if len(sys.argv)>7 else None; Q=SETS[name](); R=[]
for i,(q,c,m) in enumerate(Q):
    if pick and i not in pick: continue
    a=L.ask(L.wrap(q),m,k=k,mode=mode,tau=tau); R.append(dict(i=i,q=q,ok=c(a["text"]),**a)); json.dump(R,open(out,"w"),ensure_ascii=False)
    print(i,"ok" if R[-1]["ok"] else "--",f"{a['total_s']:.0f}s wait {a['wait_s']:.0f}s {a['mb']}MB new, used {a['used']/24576:.1%} rows {a['rows']} wrote {a['wrote']} |",a["text"][:70].replace("\n"," "),flush=True)
print("==",name,sum(r["ok"] for r in R),"of",len(R),f"experts used on average {sum(r['used'] for r in R)/len(R)/24576:.1%}, {sum(r['mb'] for r in R)/len(R)/1000:.1f} GB and {sum(r['total_s'] for r in R)/len(R):.0f} s per question, {sum(r['wait_s'] for r in R)/len(R):.0f} s waiting",flush=True); L.close()
