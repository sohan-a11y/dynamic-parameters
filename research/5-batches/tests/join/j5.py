# how many looks at the big model are needed? after each look, the 4B model finishes alone
from suite import *; import sys; A0=int(sys.argv[1]); import requests,shutil
FULL="/home/claude/full/q32.gguf"; O="/home/claude/join/"; Q=[x for x in SETS["hard"]()][A0:A0+24]; T=Train(FULL,SMALL,gb=2.8,threads=2,ctx=4096,words=1536,seqs=24,mem="/dev/shm/big.gguf"); st=[None]*len(Q); H=[]
for look in range(1,4):
    live=[i for i in range(len(Q)) if not(st[i] and st[i]["end"])]; m=f"{O}m/look{look}"; t=time.time()
    A=T.run([wrap(Q[i][0],"q32") for i in live],most=[Q[i][2] for i in live],draft=24,marks=m,carry=[(st[i]["notes"],st[i]["ids"]) for i in live] if look>1 else None)
    for j,(i,a) in enumerate(zip(live,A)): st[i]=dict(end=a["end"],ids=a["ids"],text=a["text"],notes=f"{m}.notes{j}")
    H.append(dict(look=look,small=[c(a.get('draft','')) for a,(_,c,_) in zip(A,Q)] if look==1 else 0,sec=round(time.time()-t),gb=T.stats["gb"],asked=len(live),finished=sum(s["end"] for s in st),texts=[s["text"] for s in st],ends=[s["end"] for s in st],n=[len(s["ids"]) for s in st])); json.dump(H,open(O+f"looks_hard{A0}.json","w"),ensure_ascii=False); print(look,H[-1]["sec"],"s",H[-1]["gb"],"GB, asked",len(live),"finished",H[-1]["finished"],flush=True); os.path.exists(m) and os.remove(m)
T.close(); p=subprocess.Popen(["/tmp/lc/src/bn/bin/llama-server","-m",SMALL,"-t","2","-c","2048","--port","8093"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
for _ in range(90):
    try:
        if requests.get("http://127.0.0.1:8093/health",timeout=2).ok: break
    except Exception: pass
    time.sleep(1)
for h in H:
    R=[]; t0=time.time()
    for (q,c,m),x,e,n in zip(Q,h["texts"],h["ends"],h["n"]): t=x if e else x+requests.post("http://127.0.0.1:8093/completion",json=dict(prompt=wrap(q,"q32")[0]+x,n_predict=max(1,m-n),temperature=0),timeout=300).json()["content"]; R.append(dict(q=q,text=t,ok=c(t)))
    h["right"]=sum(r["ok"] for r in R); h["finish_s"]=round(time.time()-t0,1); h["rows"]=R; print("== looks",h["look"],"right",h["right"],"of",len(Q),flush=True)
json.dump(H,open(O+f"looks_hard{A0}.json","w"),ensure_ascii=False); p.kill()
