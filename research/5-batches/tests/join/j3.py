# control: the big model corrects one time, the 4B model finishes alone from there
from suite import *; import requests
J=json.load(open("/home/claude/join/step1.json")); p=subprocess.Popen(["/tmp/lc/src/bn/bin/llama-server","-m",SMALL,"-t","2","-c","2048","--port","8093"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
for _ in range(90):
    try:
        if requests.get("http://127.0.0.1:8093/health",timeout=2).ok: break
    except Exception: pass
    time.sleep(1)
for name in ("new","code"):
    R=[]
    for x,(q,c,m) in zip(J[name],SETS[name]()):
        t=x["text"] if x["end"] else x["text"]+requests.post("http://127.0.0.1:8093/completion",json=dict(prompt=wrap(q,"q32")[0]+x["text"],n_predict=m-len(x["ids"]),temperature=0),timeout=300).json()["content"]; R.append(dict(q=q,text=t,ok=c(t),draft_ok=x["draft_ok"]))
        if name=="new": print("ok" if R[-1]["ok"] else "--",repr(t[:60]))
    print("==",name,"4B alone (first draft)",sum(r["draft_ok"] for r in R),"| one correction by the 32B, then the 4B alone",sum(r["ok"] for r in R),"of",len(R),flush=True); json.dump(R,open(f"/home/claude/join/r_{name}_onefix.json","w"),ensure_ascii=False)
p.kill()
