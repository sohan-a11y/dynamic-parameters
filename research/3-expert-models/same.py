import subprocess,sys; sys.path.insert(0,"/home/claude/moe"); from q import T; from models import load,M
r,f,p,a,b=M["granite"]; QS=[q for L in T.values() for q,_ in L[6:9]]
P=subprocess.Popen(["./engine","/tmp/mdl/granite-4.0-h-tiny-Q4_0.gguf","2","1024","full"],stdin=subprocess.PIPE,stdout=subprocess.PIPE); P.stdout.readline()
def full(q):
    P.stdin.write(f"Q 40 0 0 9 {(a+q+b)}".replace("\n","\x01").encode()+b"\n"); P.stdin.flush(); o=b""
    while True:
        l=P.stdout.readline()
        if l[:2]==b"T ": o+=l[2:-1].replace(b"\x01",b"\n")
        elif l[:1]==b"D": return o.decode(errors="ignore").strip()
F=[full(q) for q in QS]; P.stdin.close(); P.wait(); L=load("granite"); G=[L.ask(L.wrap(q),40)["text"] for q in QS]; print("identical answers:",sum(x==y for x,y in zip(F,G)),"of",len(QS),"| share fetched",f"{L.count()/2560:.0%}"); print(G[1][:90]); L.close()
