# same questions, exact check, different batch sizes: the answers must be the same as those of the whole model in memory
from suite import *; import urllib.request
Q=[q for q,_,_ in facts("live24.json")[:5]]+["Why is the sky blue? Two sentences.","Write a Python function that returns the n-th Fibonacci number. Only the code.","Translate into Hindi: The train arrives at nine."]; M=48; R={}
f="/tmp/mdl/q14.gguf"
if not os.path.exists(f): subprocess.run([sys.executable,"/home/claude/par.py",BIG["q14"],f],check=True)
p=subprocess.Popen(["/tmp/lc/src/bn/bin/llama-server","-m",f,"--port","8078","-t","2","-c","2048","-np","1","--no-webui"],stdout=open("/tmp/s.log","w"),stderr=subprocess.STDOUT)
while True:
    try: urllib.request.urlopen("http://127.0.0.1:8078/health",timeout=2); break
    except Exception: time.sleep(.5)
def post(q): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8078/completion",data=json.dumps(dict(prompt=wrap(q)[1],n_predict=M,temperature=0)).encode(),headers={"Content-Type":"application/json"}),timeout=600))["content"]
full=[post(q) for q in Q]; p.kill(); p.wait(); print("whole model in memory: done",flush=True); os.remove(f)
for gb,keep in ((1.0,0),(2.8,0),(5.6,0),(1.0,6)):
    T=Train(BIG["q14"],SMALL,gb=gb,ctx=2048,words=700,seqs=16,keep=keep,say=lambda *a:None); t=time.time(); A=T.run([wrap(q) for q in Q],most=M,draft=40); s=[a["text"].strip()==b.strip() for a,b in zip(A,full)]; g=max(T.par[i]+T.par[(i+1)%T.G] for i in range(T.G))/1e9
    R[f"{gb},{keep}"]=dict(at_once=round(g,2),groups=T.G,same=s,**T.stats); print(gb,keep,R[f"{gb},{keep}"],flush=True); [print("  differs:",repr(a["text"][:120]),"|",repr(b[:120])) for a,b,x in zip(A,full,s) if not x]; T.close()
json.dump(dict(R=R,full=full),open("r_dial.json","w"),ensure_ascii=False)
