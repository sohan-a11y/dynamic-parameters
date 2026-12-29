"""Can a sound, picture or video become PARAMETERS? The answering model is text-only and never gets the sound or picture."""
import os,sys,json,subprocess,time,re
os.environ.setdefault("OMP_NUM_THREADS","2"); sys.path.insert(0,"/home/claude/demo/engine")
import numpy as np, weightgen as wg, av
from av import ask,start,wav,img,D,C,W,pick1
Q="/tmp/mdl/Qwen3-4B-Instruct-2507-Q4_0.gguf"; VL="/tmp/av/qvl4.gguf"; VM="/tmp/av/qvl4-mm.gguf"; EAR="/tmp/av/ear4b-ds.gguf"; G="/tmp/mdl/generator"; O="/tmp/dir/"; RL="/home/claude/demo/engine/read_layers"
S=json.load(open(D+"s.json")); P=json.load(open(D+"p.json")); V=json.load(open(D+"v.json"))
SQ={0:("What must he have drawn?","gun"),1:("What were they both close to?","exhaust"),2:("Who writes with equal lucidity?","quilt"),3:("What did Irolg look amazed at?","attack|fury"),5:("What was the handler doing to his muscles?","knead|need|massag"),9:("How many of the little cubicles were occupied?",r"\btwo\b|\b2\b"),13:("Who heard the raps and opened the door?","girl"),14:("Who was begged long ago to send him away?","rug+[ei]d"),15:("Where on his body did the small sharp blow land?","chest"),17:("What did Kaliko pound on?","gong"),20:("Where is the Metal Forest?","cavern|cave"),22:("Beside which creature did Polychrome squeeze into the room?","dragon"),23:("Whom did the speaker offer to help escape?","brother")}
def pickn(J,per): 
    seen={}; r=[]
    for i,x in enumerate(J):
        c=x[1]; seen[c]=seen.get(c,0)+1
        if seen[c]<=per: r.append(i)
    return r
PI=pickn(P,2); VI=pickn(V,2)
if os.environ.get("BIG"):
    SQ.update({4:("When is this physically impossible?","conscious"),6:("What rolled out from Irolg?","despair"),7:("What does the speaker call luminous?","critic"),8:("What has Mister Quilter missed?","chance"),10:("What was the other voice used to doing?","command"),11:("Where was Shaggy?","forest"),12:("Who returned 'Not exactly'?","[kc]al+[iy][kc]+o"),16:("Whom must the speaker see now?","bran"),18:("What never does get good?","work"),19:("Who was once more asleep?","br[iy][oa]n"),21:("What does Shaggy hope he doesn't do too hard?","work")})
    PI=list(range(len(P))); VI=list(range(len(V)))
T0="<|im_start|>system\n<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"
_g=None
def gen():
    global _g
    if _g is None: _g=wg.Generator(G,wg.output_norm(Q,G))
    return _g
def see(tag,model,mm,files,prompt,maxt):
    out=O+tag+".gguf"
    if os.path.exists(out): return
    t=time.time(); b="/dev/shm/feat.bin"; r=subprocess.run(["/home/claude/media/read_media",model,mm,b,"2",str(maxt),T0%prompt,*files],capture_output=True,text=True)
    if r.returncode: raise RuntimeError(r.stderr[-400:])
    n=int(np.fromfile(b,np.int32,1)[0]); f=np.memmap(b,np.float32,"r",4,(36,n,2560)); A,B=gen().own([gen().chunk(f)]); wg.write_adapter(out,A,B,tag); os.remove(b); print(tag,n,"tokens",round(time.time()-t),"s",flush=True)
def text_mem(tag,text,srv=None):
    out=O+tag+".gguf"
    if os.path.exists(out): return
    ids=tok.encode(text).ids; wg.make(ids,gen(),RL,Q,out,tag,2)
def stage_hear():
    f=O+"hear.json"; r=json.load(open(f)) if os.path.exists(f) else {}
    p=start(Q,EAR)
    for i,(q,a) in SQ.items():
        if str(i) in r: continue
        t=ask(p,[{"type":"text","text":"Transcribe this audio exactly, word for word. Give only the transcript."},wav(S[i][0])],90); d=ask(p,[wav(S[i][0]),{"type":"text","text":q+" Answer in a few words."}],24); r[str(i)]=[t,d]; json.dump(r,open(f,"w")); print(i,round(100*(1-av.wer(t,S[i][1]))),"|",t,"|",d,flush=True)
    p.kill(); p.wait()
def stage_look():
    f=O+"look.json"; r=json.load(open(f)) if os.path.exists(f) else {}
    p=start(VL,VM,("--image-max-tokens","100"))
    for k,J,I in (("p",P,PI),("v",V,VI)):
        for i in I:
            if k+str(i) in r: continue
            fs=[J[i][0]] if k=="p" else J[i][0][::2]; what="this picture" if k=="p" else "these pictures, which are frames of one video,"
            n=ask(p,[*map(img,fs),{"type":"text","text":f"Describe what {what} show in two sentences. Name the main thing or action."}],80); r[k+str(i)]=n; json.dump(r,open(f,"w")); print(k,i,J[i][1],"|",n,flush=True)
    p.kill(); p.wait()
def stage_direct():
    for i in SQ: see(f"sd{i}",Q,EAR,[D+S[i][0]],"<__media__>",0)
    for i in PI: see(f"pd{i}",VL,VM,[D+P[i][0]],"<__media__>",100)
    for i in VI: fs=V[i][0][::2]; see(f"vd{i}",VL,VM,[D+x for x in fs],"<__media__>"*len(fs),100)
def stage_notes():
    global tok
    p=start(Q); import urllib.request
    T=lambda t:json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{p.port}/tokenize",data=json.dumps({"content":t}).encode(),headers={"Content-Type":"application/json"})))["tokens"]
    jobs={}
    for i,(t,_) in json.load(open(O+"hear.json")).items(): jobs["sn"+i]=T(t)
    for k,t in json.load(open(O+"look.json")).items(): jobs[k[0]+"n"+k[1:]]=T(t)
    p.kill(); p.wait()
    for k,ids in jobs.items():
        if not os.path.exists(O+k+".gguf"): wg.make(ids,gen(),RL,Q,O+k+".gguf",k,2); print(k,len(ids),flush=True)
def other(kind,L,j):
    """a different item; for pictures and video always one of another kind"""
    J=P if kind=="p" else V
    for s in range(len(L)//2+1,2*len(L)):
        k=L[(j+s)%len(L)][0]
        if k!=L[j][0] and (kind=="s" or J[k][1]!=J[L[j][0]][1]): return k
def stage_ask():
    A=sorted(f[:-5] for f in os.listdir(O) if f.endswith(".gguf")); ex=["--lora-init-without-apply","--lora",",".join(["/tmp/mdl/shared.gguf"]+[O+a+".gguf" for a in A])]
    p=start(Q,None,ex); rows=[]
    def go(a,q,n): return ask(p,q,n,lora=[{"id":0,"scale":1.0 if a else 0.0}]+[{"id":k+1,"scale":1.0} for k,x in enumerate(A) if x==a])
    qs=lambda kind:[(i,SQ[i][0]+" Answer in a few words.",(lambda x,i=i:bool(re.search(SQ[i][1],x.lower())))) for i in SQ] if kind=="s" else [(i,(f"Which one of these was in the picture: {C}? Answer with only one of them." if kind=="p" else f"What happened in the video: {W}? Answer with only one of them."),(lambda x,i=i:pick1(x,C if kind=="p" else W)==(P if kind=="p" else V)[i][1].lower())) for i in (PI if kind=="p" else VI)]
    for kind in "spv":
        L=qs(kind)
        for route in ("","d","n","x"):       # nothing, direct, notes, direct parameters of ANOTHER item (control)
            got=[]
            for j,(i,q,ok) in enumerate(L):
                a={"":"","d":f"{kind}d{i}","n":f"{kind}n{i}","x":f"{kind}d{other(kind,L,j)}"}[route]
                if a and a not in A: continue
                x=go(a,q,24); got.append(ok(x)); rows.append((kind,route,i,x,bool(got[-1])))
            if got: print(dict(s="speech",p="pictures",v="video")[kind],{"":"no memory","d":"direct","n":"through notes","x":"wrong item"}[route],sum(got),"/",len(got),[r[3][:28] for r in rows if r[0]==kind and r[1]==route][:7],flush=True)
            json.dump(rows,open(O+"answers.json","w"))
    p.kill(); p.wait()
def stage_mixed():
    """one sound + one picture + one video memory at once: how strongly should each be loaded?"""
    import random; random.seed(3); T=[(a,b,c) for a,b,c in zip(random.sample(sorted(SQ),12),random.sample(PI,12),random.sample(VI,12))]
    A=[x for a,b,c in T for x in (f"sd{a}",f"pd{b}",f"vd{c}")]; p=start(Q,None,["--lora-init-without-apply","--lora",",".join(["/tmp/mdl/shared.gguf"]+[O+a+".gguf" for a in A])]); keep=[]
    for name,own,rest in (("all at full strength",1,1),("all at 0.7",.7,.7),("all at 0.5",.5,.5),("the right one full, others 0.3",1,.3),("only the right one",1,0)):
        R=dict(s=0,p=0,v=0)
        for a,b,c in T:
            on=dict(s=f"sd{a}",p=f"pd{b}",v=f"vd{c}")
            for kind,q,ok in (("s",SQ[a][0]+" Answer in a few words.",lambda x:bool(re.search(SQ[a][1],x.lower()))),("p",f"Which one of these was in the picture: {C}? Answer with only one of them.",lambda x:pick1(x,C)==P[b][1].lower()),("v",f"What happened in the video: {W}? Answer with only one of them.",lambda x:pick1(x,W)==V[c][1].lower())):
                x=ask(p,q,24,lora=[{"id":0,"scale":1.0}]+[{"id":k+1,"scale":(own if y==on[kind] else rest) if y in on.values() else 0.0} for k,y in enumerate(A)]); R[kind]+=ok(x); keep.append((name,a,b,c,kind,x,bool(ok(x))))
        print(f"{name:32s} speech {R['s']}  pictures {R['p']}  video {R['v']}  of {len(T)} each",flush=True)
    json.dump(keep,open(O+"mixed.json","w")); p.kill(); p.wait()
for s in sys.argv[1:]: t=time.time(); globals()["stage_"+s](); print("==",s,round(time.time()-t),"s",flush=True)
