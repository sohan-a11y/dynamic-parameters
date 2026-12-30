import sys,time,json; sys.path.insert(0,"/tmp/lc/src/gguf-py"); from live import *
Q=sys.argv[1]; K={"UD-Q2_K_XL":4,"UD-Q4_K_XL":4,"UD-IQ4_XS":4}[Q]
def load(cap,**k): L=Live("unsloth/Qwen3.8-Flash-Next-GGUF",[f"{Q}/Qwen3.8-Flash-Next-{Q}-{i:05d}-of-{K:05d}.gguf" for i in range(1,K+1)],"/tmp/live_q38_"+Q,cap_gb=cap,**k); L.put("W<|im_start|>user\x01\t<|im_end|>\x01<|im_start|>assistant\x01<think>\x01\x01</think>\x01\x01"); L.wrap=lambda q:f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; return L
if __name__=="__main__":
    L=load(float(sys.argv[2]))
    for q in ("Who wrote the Malayalam novel Chemmeen? Reply with only the name, place, year or word.","Who wrote the Telugu play Kanyasulkam? Reply with only the name, place, year or word."):
        a=L.ask(L.wrap(q),24); print({k:v for k,v in a.items()},flush=True)
    m=[int(l.split()[1])/1e6 for l in open(f"/proc/{L.p.pid}/status") if l.startswith(("VmHWM","RssAnon","RssFile"))]; print("memory",m,"table reads",L.tcalls,L.tbytes,"bytes"); L.close()
