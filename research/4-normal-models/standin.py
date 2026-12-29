from go import *
n=int(sys.argv[2]); S0=Src(sys.argv[1]); pre,it,_=data(); cl=[];c=0
for x in [] if os.path.isdir('/tmp/st/'+sys.argv[6]) and len(os.listdir('/tmp/st/'+sys.argv[6]))>=S0.cfg['num_hidden_layers'] else json.load(open("chat_cal.json")):
    if c>n: break
    cl.append(x[:600]); c+=len(cl[-1])-30
S=Src(sys.argv[1]); S.cfg["_ridge"]=float(sys.argv[3]); r=Run(S,pre,it,eval(sys.argv[4]),cl,log=4); r.skip=30; r.cache="/tmp/st/"+sys.argv[6]; r.ctok=torch.tensor([t for c in cl for t in c[30:]] or [0]); print("calibration words",len(r.ctok),flush=True); o=r.go(); show(o); print("share by layer",[[round(sum(u[v])/len(u[v]),2) for _,u in r.use] for v in range(len(r.use[0][1]))][-1]); json.dump(dict(model=sys.argv[1],out=o),open(f"out_{sys.argv[5]}.json","w"))
