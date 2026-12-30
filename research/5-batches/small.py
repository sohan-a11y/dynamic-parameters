# the 4B alone, same questions
from suite import *
import urllib.request
p=subprocess.Popen(["/tmp/lc/src/bn/bin/llama-server","-m",SMALL,"--port","8077","-t","2","-c","2048","-np","1","--no-webui"],stdout=open("/tmp/s.log","w"),stderr=subprocess.STDOUT)
while True:
    try: urllib.request.urlopen("http://127.0.0.1:8077/health",timeout=2); break
    except Exception: time.sleep(.5)
out=json.load(open("small.json")) if os.path.exists("small.json") else {}
for n in sys.argv[1:]:
    r=[]
    for q,c,m in SETS[n](): t=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8077/completion",data=json.dumps(dict(prompt=wrap(q)[0],n_predict=m,temperature=0)).encode(),headers={"Content-Type":"application/json"}),timeout=600)); r.append(dict(q=q,text=t["content"],ok=c(t["content"]),words=t["tokens_predicted"]))
    out[n]=r; json.dump(out,open("small.json","w"),ensure_ascii=False); print(n,sum(x["ok"] for x in r),len(r),"words",sum(x["words"] for x in r),flush=True)
p.kill()
