from go import *
nf,nc,nh,cal=map(int,sys.argv[2].split(",")); pre,it,cl=data(nf,nc,nh,cal); r=Run(Src(sys.argv[1],threads=32),pre,it,eval(sys.argv[3]),cl,log=int(sys.argv[5])); print("words",r.T,flush=True); o=r.go(); show(o); json.dump(dict(model=sys.argv[1],out=o,use=[(f,[sum(x)/len(x) for x in u]) for f,u in r.use]),open(f"out_{sys.argv[4]}.json","w"))
