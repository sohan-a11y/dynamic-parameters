import sys,json; sys.argv=["x","0"]; sys.path.insert(0,"/home/claude"); import t6; from t6 import *
import threading
k="LiquidAI/LFM2.5-8B-A1B"; d=R.pop(k); m=dict(id=k,gguf=d["repo"],file=d["file"],gb=d["gb"],arch=d["arch"],think=True,path=MD+"s6_lfm.gguf",got=True); m["got"]=fetch(m["gguf"],m["file"],m["path"]); m["th"]=threading.Thread(target=lambda:0); m["th"].start(); one(m)
keep={a:dict(b) for a,b in R.items() if a!=k}
for a in keep: R[a]["status"]="skip"
if R[k]["status"]=="wrote notes": finish()
for a,b in keep.items(): R[a]=b
save(); print({x:str(R[k].get(x))[:150] for x in("status","tps","has","ok","answer","thought","notes")})
