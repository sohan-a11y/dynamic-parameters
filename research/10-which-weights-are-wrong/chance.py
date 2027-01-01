"""fights between skills compared with pure chance"""
import torch; torch.set_num_threads(1); D=torch.load("out/votes_j1.pt"); KS=D["skills"]; V,W=D["vote"],D["size"]; g=torch.Generator().manual_seed(0); A={k:[] for k in KS}
for i in range(8,28):
    for n in ("q_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"):
        N=V[KS[0],0,i,n].numel(); j=torch.randperm(N,generator=g)[:N//3]
        for k in KS: A[k].append(V[k,0,i,n].flatten()[j].float()*W[k,0,i,n]+V[k,1,i,n].flatten()[j].float()*W[k,1,i,n])
M=torch.stack([torch.cat(A[k]) for k in KS]); M/=M.pow(2).mean(1,keepdim=True).sqrt(); u=(M>1).sum(0); d=(M<-1).sum(0); m=u+d; s=m>=3
print("one way",float(((u==0)|(d==0))[s].float().mean()),"by chance",float((2.0**(1-m[s].float())).mean()))
code=[KS.index(k) for k in ("sql","regex","cron","strftime","expression","pandas")]; oth=[x for x in range(15) if x not in code]
for nme,I in (("code skills",code),("other skills",oth)): u=(M[I]>1).sum(0); d=(M[I]<-1).sum(0); m=u+d; s=m>=3; print(nme,float(((u==0)|(d==0))[s].float().mean()),"chance",float((2.0**(1-m[s].float())).mean()),float(s.float().mean()))
