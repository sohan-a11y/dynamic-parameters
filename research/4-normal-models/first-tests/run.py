import subprocess,sys,re,time,json; sys.path.insert(0,"/home/claude/moe"); from q import T
MODEL=dict(qwen4=("/tmp/mdl/Qwen3-4B-Instruct-2507-Q4_0.gguf","<|im_start|>user\x01","<|im_end|>\x01<|im_start|>assistant\x01",4.02,2.69),
 llama8=("/tmp/mdl/llama8.gguf","<|start_header_id|>user<|end_header_id|>\x01\x01","<|eot_id|><|start_header_id|>assistant<|end_header_id|>\x01\x01",8.03,5.64))
n,which=sys.argv[1],sys.argv[2]; f,a,b,ALL,FFN=MODEL[n]; p=subprocess.Popen(["./dense",f,n+".bin","2"],stdin=subprocess.PIPE,stdout=subprocess.PIPE); p.stdout.readline(); p.stdin.write(f"W{a}\t{b}\n".encode()); p.stdin.flush()
if which=="easy": QS=[(q+" Answer in a few words.",[x],True) for L in T.values() for q,x in L[6:11]]
else:
    B="/home/claude/repo/bench/"; QS=[(q["question"]+" Reply with only the name, place, year or word.",q["accept"],False) for k in (("live24.json",) if which=="new" else ("questions.json","live24.json")) for q in json.load(open(B+k))]
import unicodedata; fl=lambda t:"".join(c for c in unicodedata.normalize("NFKD",t.lower()) if not unicodedata.combining(c))
def ask(q,F,m,G,fi=1,orc=0,most=12): p.stdin.write(f"Q {most} {F} {m} {G} {fi} {orc} {a}{q}{b}\n".encode()); p.stdin.flush(); l=p.stdout.readline().decode(errors="ignore")[2:]; return float(l[:6]),l[7:].strip()
GEN=["Write one sentence about the sea.","How do I boil an egg?","Explain what a bank does.","Tell me a short story about a dog.","What is 12 times 7?","Translate 'thank you' into French.","Give me three tips for a job interview.","Why is the sky blue?","Write a Python function that adds two numbers.","Who won the football game and why do people like sport?","Name some famous buildings, rivers, kings and writers.","What happens in the heart when we run?"]
p.stdin.write(b"L1\n"); [ask(q,0,0,0,most=40) for q in GEN+[q for L in T.values() for q,_ in L[:6]]]; p.stdin.write(b"L0\n"); p.stdin.flush(); print("averages learned",flush=True)
R=[]
for c in sys.argv[3:]:
    F,m,G,fi,orc=(list(map(int,c.split(",")))+[1,0])[:5]; t=time.time(); r=[]
    for q,acc,rx in QS: u,o=ask(q,F,m,G,fi,orc); r.append((bool(re.search(acc[0],o.lower())) if rx else any(fl(s) in fl(o) for s in acc),u,q,o))
    ok=sum(x[0] for x in r); u=sum(x[1] for x in r)/len(r); R.append(dict(cfg=c,right=ok,n=len(r),share=u,rows=r)); json.dump(R,open(f"{n}_{which}.json","w"))
    print(f"{n} start {F/10:.0f}% mode {m} own {G/10:.1f}%/word {'average' if fi else 'zero'}{' ORACLE' if orc else ''}: right {ok}/{len(r)}  neurons used {u:.1%}  parameters used {ALL-FFN+FFN*u:.2f} of {ALL:.2f} B  {time.time()-t:.0f}s",flush=True)
