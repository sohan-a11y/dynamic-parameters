from av import *; import mix,json,sys,time
S="/dev/shm/"; MM=S+"mm-both.gguf"; OUT="/home/claude/av1.json"; R=json.load(open(OUT)) if os.path.exists(OUT) else {}
N=dict(t=12,p=10,v=8,e=8)
def score(lab,core,mm=MM,N=N,extra=("--image-max-tokens","100"),key=None,**k):
    key=key or lab
    if key in R: return
    t=time.time(); p=start(core,mm,extra)
    try: r=dict(text=t_text(p,N["t"],**k),pic=t_pic(p,N["p"],**k),vid=t_vid(p,N["v"],**k),ear=t_ear(p,N["e"],show=1,**k))
    finally: p.kill(); p.wait()
    R[key]=r; json.dump(R,open(OUT,"w")); print(f"{lab:34s} text {r['text'][0]}/{r['text'][1]}  pictures {r['pic'][0]}/{r['pic'][1]}  video {r['vid'][0]}/{r['vid'][1]}  speech {r['ear'][0]}%  {time.time()-t:.0f}s",flush=True)
if __name__=="__main__":
    score("core alone, both parts plugged in",S+"core-q8.gguf"); score("picture model",S+"see-q8.gguf"); score("audio model",S+"hear-q8.gguf")
    for a,b in ((1,1),(.8,.8),(.6,.6),(1,.6),(.6,1),(.5,.8),(1,.4)):
        k=f"mix see {a} hear {b}"
        if k not in R: mix.make(S+"mix.gguf",mix.add(a,b)); score(k,S+"mix.gguf")
