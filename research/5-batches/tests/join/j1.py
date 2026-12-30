# step 1: one full pass of the big model over question + the small model's guess; keep the scores and the notes
from suite import *; import sys,shutil
FULL="/home/claude/full/q32.gguf"; O="/home/claude/join/"; os.makedirs(O+"m",exist_ok=True)
T=Train(FULL,SMALL,gb=2.8,threads=2,ctx=4096,words=1536,seqs=24,mem="/dev/shm/big.gguf"); out={}
for name,n,d in (("new",24,24),("code",4,260),("math",5,220)):
    Q=SETS[name](); out[name]=[]
    for i in range(0,len(Q),n):
        q=Q[i:i+n]; m=f"{O}m/{name}{i}"; A=T.run([wrap(x,"q32") for x,_,_ in q],most=[z for *_,z in q],draft=d,marks=m)
        for j,(a,(x,c,z)) in enumerate(zip(A,q)): out[name].append(dict(q=x,most=z,file=m,row=j,n=len(q),notes=f"{m}.notes{j}",ids=a["ids"],end=a["end"],text=a["text"],draft=a["draft"],ok=c(a["text"]),draft_ok=c(a["draft"])))
    r=out[name]; print(name,"finished after one pass",sum(x["end"] for x in r),"right already",sum(x["ok"] and x["end"] for x in r),"words kept",sum(len(x["ids"]) for x in r),T.stats,flush=True)
    json.dump(out,open(O+"step1.json","w"),ensure_ascii=False)
T.close()
