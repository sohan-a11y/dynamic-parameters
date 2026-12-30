import sys,json,re,unicodedata,os,time,urllib.request; from train import *; sys.path.insert(0,"/home/claude/live")
B_="/home/claude/repo/bench/"; fl=lambda t:"".join(c for c in unicodedata.normalize("NFKD",t.lower()) if not unicodedata.combining(c))
def facts(f): return [(q["question"]+" Reply with only the name, place, year or word.",(lambda t,a=q["accept"]:any(fl(x) in fl(t) for x in a)),24) for q in json.load(open(B_+f))]
def code():
    from work import CODE,run_code
    return [(q+" Reply with only the code, without explanation.",(lambda t,k=k:run_code(t,k)[0]),330) for q,k in CODE]
def gsm(n=20):
    f="/tmp/hf/gsm.jsonl"
    if not os.path.exists(f): open(f,"wb").write(urllib.request.urlopen("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",timeout=60).read())
    R=[json.loads(l) for l in open(f)]; R=sorted(R,key=lambda r:-r["answer"].count("\n"))[:n]       # the ones with the most steps
    def ok(t,a): m=re.findall(r"-?\d[\d,]*\.?\d*",t.split("Answer:")[-1]); return bool(m) and m[0].replace(",","").rstrip(".")==a
    return [(r["question"]+" Solve it in at most 90 words. End with 'Answer: ' and the number.",(lambda t,a=r["answer"].split("####")[1].strip().replace(",",""):ok(t,a)),300) for r in R]
SETS=dict(new=lambda:facts("live24.json"),hard=lambda:facts("questions.json"),code=code,math=gsm)
def go(T,big,name,label,part=None,**k):
    Q=SETS[name](); Q=Q[part[0]:part[1]] if part else Q; k.setdefault("draft",48); A=T.run([wrap(q,big) for q,_,_ in Q],most=[m for *_,m in Q],**k); ok=[c(a["text"]) for a,(_,c,_) in zip(A,Q)]; d=[c(a.get("draft","")) for a,(_,c,_) in zip(A,Q)]; w=sum(a["words"] for a in A)
    r=dict(big=big,set=name,label=label,right=sum(ok),small_right=sum(d),n=len(Q),words=w,**T.stats,opts=k,rows=[dict(q=q,ok=o,small_ok=e,**a) for (q,_,_),o,e,a in zip(Q,ok,d,A)]); json.dump(r,open(f"r_{big}_{name}_{label}.json","w"),ensure_ascii=False)
    print(f"== {big} {name} {label}: big+small {sum(ok)}/{len(Q)}, small alone {sum(d)}/{len(Q)} | {T.stats['passes']} passes, {T.stats['gb']} GB, {T.stats['sec']} s, {w} words, {w/T.stats['passes']:.0f} words a pass, peak {T.stats['peak_b']} billion here, engine memory {T.stats['ram_peak']} GB",flush=True); return A
