# the chosen rule on questions it was not chosen on; starts with nothing fetched
import sys,json,time; from models import load
n,part=sys.argv[1],sys.argv[2]; V=[tuple(map(float,v.split(","))) for v in sys.argv[3:]]
B="/home/claude/repo/bench/"; Q=json.load(open(B+"questions.json")); A=json.load(open(B+"answers.json"))[0]["answers"]
S1=[(q["question"],q["accept"]) for q,a in zip(Q,A) if any(s.lower() in a.lower() for s in q["accept"])]; S2=[(q["question"],q["accept"]) for q in json.load(open(B+"live24.json"))]; S0=[(q["question"],q["accept"]) for q in Q]
import unicodedata; f=lambda t:"".join(c for c in unicodedata.normalize("NFKD",t.lower()) if not unicodedata.combining(c))
L=load(n,cap=24); L.log=[]; R=[]; out=f"fair_{n}_{part}.json"
for q,acc in dict(new=S2,easy=S1,all=S0)[part]:
    for k,m,tau in V:
        t=time.time(); r=L.ask(L.wrap(q+" Reply with only the name, place, year or word."),20,k=int(k),mode=int(m),tau=tau); ok=any(f(s) in f(r["text"]) for s in acc); R.append(dict(q=q,k=k,mode=m,tau=tau,ok=ok,sec=round(time.time()-t,1),**r)); json.dump(R,open(out,"w"),ensure_ascii=False)
        print(("OK  " if ok else "MISS"),f"cover {k:.0f}",f"used {r['used']/(len(L.exp)*L.n_exp):.1%} new {r['mb']} MB {time.time()-t:.0f}s |",q[:58],"|",r["text"][:60].replace("\n"," "),flush=True)
L.close()
