# hard questions the fixed 4B got wrong: everything the router wants, then only the most important share
import sys,json,time; from models import load
sys.path.insert(0,"/home/claude/repo/app"); from agree import unknown
Q=json.load(open("/home/claude/repo/bench/questions.json")); A=json.load(open("/home/claude/repo/bench/answers.json"))[0]["answers"]
bad=[(q["question"],q["accept"],a) for q,a in zip(Q,A) if not any(s.lower() in a.lower() for s in q["accept"])]
n,lo,hi=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); V=[tuple(map(float,v.split(","))) for v in sys.argv[4:]]; L=load(n,cap=24,threads=2); out=f"hard_{n}.json"
try: R=json.load(open(out))
except OSError: R=[]
S=" Reply with only the name, place, year or word."
for q,acc,old in bad[lo:hi]:
    for k,m,tau in [(0,0,9)]+V:
        t=time.time(); r=L.ask(L.wrap(q+S),20,k=int(k),mode=int(m),tau=tau); ok=any(s.lower() in r["text"].lower() for s in acc); R.append(dict(q=q,k=k,mode=m,tau=tau,ok=ok,**r)); json.dump(R,open(out,"w"),ensure_ascii=False)
        print(("OK  " if ok else "MISS"),f"cover {k:.0f} mode {m:.0f} tau {tau}",f"used {r['used']/(len(L.exp)*L.n_exp):.1%} new {r['mb']} MB {time.time()-t:.0f}s |",q[:60],"|",r["text"][:70].replace("\n"," "),flush=True)
L.close()
