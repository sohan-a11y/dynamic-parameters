from suite import *
b=sys.argv[1]; T=Train(BIG[b],SMALL,gb=float(sys.argv[2]),ctx=int(os.environ.get("CTX",6144)),words=int(os.environ.get("WORDS",1536)),seqs=int(os.environ.get("SEQS",128)),keep=int(os.environ.get("KEEP",0)))
for x in sys.argv[3:]: n,l,k=x.split(":",2); go(T,b,n,l,**eval(f"dict({k})"))
T.close()
