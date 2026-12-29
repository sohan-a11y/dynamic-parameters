import sys,json; from lw import *
def data(nf=24,nc=8,nh=8,cal=6000):
    D=json.load(open("/home/claude/neurons/items_l3.json")); it=[]; n={"fact":nf,"code":nc,"chat":nh}
    for k,q,a,_,_ in D["items"]:
        if n[k]>0: it.append((k,q,a)); n[k]-=1
    w=D["wiki"][:int(cal*.7)]; c=D["code"][:int(cal*.3)]; b=D["pre"][0]; cl=[[b]+(w+c)[x:x+511] for x in range(0,len(w+c),511)]; return D["pre"],it,cl
if __name__=="__main__":
    pre,it,cl=data(cal=int(sys.argv[2])); V=eval(sys.argv[3]); t=time.time(); r=Run(Src(sys.argv[1]),pre,it,V,cl,log=int(sys.argv[4]) if len(sys.argv)>4 else 100); o=r.go(); show(o); print(round(time.time()-t),"s",r.T,"words tested"); json.dump(dict(model=sys.argv[1],out=o,use=[(f,[sum(x)/len(x) for x in u]) for f,u in r.use]),open("out_"+(sys.argv[5] if len(sys.argv)>5 else "last")+".json","w"))
