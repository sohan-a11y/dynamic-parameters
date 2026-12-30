# step 2: each question gets its own small 32B, made of the neurons that mattered in the one full pass, and that writes the rest of the answer
from suite import *; from join import *; import sys
O="/home/claude/join/"; J=json.load(open(O+"step1.json")); sets=sys.argv[1].split(","); share=float(sys.argv[2]); how=sys.argv[3] if len(sys.argv)>3 else "own"; lim=int(sys.argv[4]) if len(sys.argv)>4 else 99
FF,NL=25600,64; nf=int(FF*share)//32*32; SOLO=len(sys.argv)>5; T=Slim("/home/claude/full/q32.gguf","-" if SOLO else SMALL,nf,down=4 if SOLO else 8,ctx=768,words=256,seqs=1,say=lambda x:x.startswith(" ") or print(x,flush=True)); Z=[(s,x) for s in ("new","code","math") for x in J.get(s,[])]
def sc(x): return scores(x["file"],x["n"],NL,FF)[x["row"]]
common=None
if how=="same":      # control: one fixed choice for everybody, made from all questions together
    common=sum(sum(np.asarray(sc(x)[j])/max(float(sc(x)[j].sum(1).mean()),1e-9) for j in range(2)) for _,x in Z); common=np.argpartition(-common,nf-1,1)[:,:nf]
for name in sets:
    Q=SETS[name](); R=[]; t0=time.time()
    for i,(x,(q,c,most)) in enumerate(zip(J[name][:lim],Q)):
        t=time.time()
        if x["end"]: R.append(dict(q=q,ok=x["ok"],text=x["text"],done_in_pass=True)); continue
        T.pick(common if how=="same" else choose(sc(x),nf)); a=T.run([wrap(q,"q32")],most=most,draft=0 if SOLO else 40 if most>30 else 8,carry=[(x["notes"],x["ids"])])[0]; t2=time.time()-t
        R.append(dict(q=q,ok=c(a["text"]),text=a["text"],words=a["words"],cut=round(T.cut,1),sec=round(t2,1),wps=round((a["words"]-len(x["ids"]))/max(t2-T.cut,.1),1))); json.dump(R,open(f"{O}r_{name}_{share}_{how}.json","w"),ensure_ascii=False)
        print(name,i,"ok" if R[-1]["ok"] else "--",R[-1]["words"],"words, cutting",R[-1]["cut"],"s, all",R[-1]["sec"],"s |",repr(a["text"][:70]),flush=True)
    json.dump(R,open(f"{O}r_{name}_{share}_{how}.json","w"),ensure_ascii=False); m=[int(l.split()[1])/1e6 for l in open(f'/proc/{T.p.pid}/status') if l.startswith(('VmHWM','RssAnon'))]
    print(f"== {name} share {share} {how}: right {sum(r['ok'] for r in R)}/{len(R)} | {time.time()-t0:.0f} s, memory {m}",flush=True)
T.close()
