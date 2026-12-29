# core + a * (what seeing changed) + b * (what hearing changed)
import numpy as np,shutil,subprocess,sys,os
from gguf import GGUFReader
P="/tmp/av/"; F=dict(core="LFM2-1.2B-F16",see="LFM2-VL-1.6B-F16",hear="LFM2.5-Audio-1.5B-F16"); Q="/tmp/lc/src/b/bin/llama-quantize"
R={k:{t.name:t for t in GGUFReader(P+v+".gguf").tensors} for k,v in F.items()}
def quant(src,out,t="Q8_0"): subprocess.run([Q,src,out,t,"2"],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
def make(out,fn,meta="see"):
    """fn(name, core, d_see, d_hear) -> new values; the file keeps the settings and word list of `meta`"""
    tmp="/dev/shm/tmp_mix.gguf"; shutil.copy(P+F[meta]+".gguf",tmp); W=GGUFReader(tmp,"r+")
    for t in W.tensors:
        c,s,h=[np.asarray(R[k][t.name].data,np.float32) for k in("core","see","hear")]; x=fn(t.name,c,s-c,h-c); t.data[...]=x.astype(t.data.dtype)
    W.data.flush(); del W; quant(tmp,out); os.remove(tmp)
def add(a,b): return lambda n,c,s,h: c+a*s+b*h
if __name__=="__main__":
    quant(P+F["core"]+".gguf",P+"core-q8.gguf"); quant(P+F["see"]+".gguf",P+"see-q8.gguf"); quant(P+F["hear"]+".gguf",P+"hear-q8.gguf"); print(os.listdir(P))
