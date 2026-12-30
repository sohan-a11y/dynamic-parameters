"""python3 ask.py "Who designed the Lotus Temple in Delhi?"          only the experts that carry most of the weight (default)
python3 ask.py --all "..."                                        every expert the router asks for
python3 ask.py --words 300 "Write a Python function that ..."     longer answers"""
import argparse
from live import Live
A=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); A.add_argument("question"); A.add_argument("--all",action="store_true"); A.add_argument("--words",type=int,default=80); A.add_argument("--version",default="UD-Q4_K_XL"); A.add_argument("--folder",default="model"); A.add_argument("--disk",type=float,default=18,help="GB of experts to keep on disk"); a=A.parse_args()
N=4 if a.version in("UD-Q4_K_XL","UD-Q2_K_XL","UD-IQ4_XS") else 3
L=Live("unsloth/Qwen3.8-Flash-Next-GGUF",[f"{a.version}/Qwen3.8-Flash-Next-{a.version}-{i:05d}-of-{N:05d}.gguf" for i in range(1,N+1)],a.folder,cap_gb=a.disk)
u,b="<|im_start|>user\n","<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; L.put("W"+u.replace("\n","\x01")+"\t"+b.replace("\n","\x01"))
seen=[0]
def show(t): print(t[seen[0]:],end="",flush=True); seen[0]=len(t)
r=L.ask(u+a.question+b,a.words,on=show,**({} if a.all else dict(k=80,mode=6,tau=.1)))
print(f"\n\n{r['wrote']} words in {r['total_s']:.0f} s, {r['wait_s']:.0f} s of it waiting for parameters. {r['mb']/1000:.1f} GB fetched. Experts used: {r['used']} of {len(L.exp)*L.n_exp} ({r['used']/(len(L.exp)*L.n_exp):.1%}). Table rows fetched: {r['rows']} of 320 million."); L.close()
