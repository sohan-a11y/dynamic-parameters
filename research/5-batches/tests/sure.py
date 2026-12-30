# can the 4B tell when it needs help? its least certain word, against whether the answer was right
from suite import *; import urllib.request,math
p=subprocess.Popen(["/tmp/lc/src/bn/bin/llama-server","-m",SMALL,"--port","8077","-t","2","-c","2048","-np","1","--no-webui"],stdout=open("/tmp/s.log","w"),stderr=subprocess.STDOUT)
while True:
    try: urllib.request.urlopen("http://127.0.0.1:8077/health",timeout=2); break
    except Exception: time.sleep(.5)
R=[]
for n in ("new","hard","math"):
    for q,c,m in SETS[n]():
        d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8077/completion",data=json.dumps(dict(prompt=wrap(q)[0],n_predict=m,temperature=0,n_probs=1)).encode(),headers={"Content-Type":"application/json"}),timeout=600)); P=[x.get("logprob",0) for x in d.get("completion_probabilities",[])]
        R.append(dict(set=n,ok=c(d["content"]),low=math.exp(min(P)) if P else 0,first=math.exp(P[0]) if P else 0,mean=math.exp(sum(P)/len(P)) if P else 0,words=len(P)))
p.kill(); json.dump(R,open("r_sure.json","w"))
for n in ("new","hard","math"):
    X=[r for r in R if r["set"]==n]; print(n,"right",sum(r["ok"] for r in X),"of",len(X))
    for k in("low","mean"):
        a=[r[k] for r in X if r["ok"]]; b=[r[k] for r in X if not r["ok"]]; print("  ",k,"separates right from wrong:",round(sum((x>y)+.5*(x==y) for x in a for y in b)/max(1,len(a)*len(b)),2),"| skip help at .5:",sum(r[k]>=.5 for r in X),"of them wrong",sum(r[k]>=.5 and not r["ok"] for r in X))
