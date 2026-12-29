from work import *
L=load("qwen",cap=27,ctx=2048); T=len(L.exp)*L.n_exp

h=""
for q,_ in CHAT[2]: h+=L.wrap(q); r=L.ask(h,110,k=0,mode=0,tau=9); h+=r["text"]+"<|im_end|>\n"; print("uncut chat",f"{r['used']/T:.1%}",r["text"],flush=True)
L.close()
