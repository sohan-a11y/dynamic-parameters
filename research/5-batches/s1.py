from suite import *
b=sys.argv[1]; T=Train(BIG[b],SMALL,gb=float(sys.argv[2]),ctx=6144,words=1536,seqs=128)
for x in sys.argv[3:]: n,l,k=x.split(":",2); go(T,b,n,l,**eval(f"dict({k})"))
T.close()
