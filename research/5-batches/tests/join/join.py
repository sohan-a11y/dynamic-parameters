"""One full pass, then a small copy of the big model that holds only the neurons this question needs."""
import os,re,time,json,ctypes,subprocess,sys; import numpy as np
from train import *; import gguf
CUT=ctypes.CDLL(HERE+"/libcut.so"); P=ctypes.c_void_p; L=ctypes.c_long; CUT.rows.argtypes=[P,L,P,L,P]; CUT.cols.argtypes=[P,L,L,P,L,ctypes.c_int,ctypes.c_int,P]
class Slim(Train):
    """the question's own model: all of the attention, and `nf` neurons in every layer"""
    def __init__(s,full,small,nf,down=8,threads=2,ctx=4096,words=1024,seqs=2,say=print,mem="/dev/shm/slim.gguf"):
        t=time.time(); s.say=say; s.mem=mem; s.nf=nf; s.down=down; R=GGUFReader(full); s.R={x.name:x for x in R.tensors}; s.src=np.memmap(full,np.uint8,"r"); arch=R.fields["general.architecture"].contents(); os.path.exists(mem) and os.remove(mem)
        w=gguf.GGUFWriter(mem,arch,use_temp_file=False)
        for k,f in R.fields.items():
            if k.startswith("GGUF.") or k=="general.architecture": continue
            ty=f.types[0]; v=f.contents(); v=nf if k.endswith("feed_forward_length") else v; w.add_key_value(k,v,ty,f.types[-1] if ty==gguf.GGUFValueType.ARRAY else None)
        Q=gguf.GGMLQuantizationType; dt=Q.Q8_0 if down==8 else Q.Q4_0; s.at={}; off=0; al=32
        for x in R.tensors:
            sh=[int(v) for v in x.shape]; ty=x.tensor_type; m=re.search(r"ffn_(gate|up|down)\.weight",x.name)
            if m: sh=[nf,sh[1]] if m[1]=="down" else [sh[0],nf]; ty=dt if m[1]=="down" else ty; assert ty in(Q.Q4_0,Q.Q8_0) and x.tensor_type in(Q.Q4_0,Q.Q4_1)
            b,z=gguf.GGML_QUANT_SIZES[ty]; n=int(np.prod(sh))//b*z; w.add_tensor_info(x.name,sh[::-1] if ty in(Q.F32,Q.F16) else gguf.quant_shape_to_byte_shape(sh[::-1],ty),np.dtype(np.float32) if ty==Q.F32 else np.dtype(np.uint8),n,raw_dtype=ty); s.at[x.name]=[off,n,int(np.prod(sh))]; off+=(n+al-1)//al*al
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file(); f=w.fout[0]; base=(f.tell()+al-1)//al*al; w.close(); s.fd=os.open(mem,os.O_RDWR); os.ftruncate(s.fd,base+off); s.m=np.memmap(mem,np.uint8,"r+")
        for v in s.at.values(): v[0]+=base
        lay={}
        for x in R.tensors:
            m=re.match(r"blk\.(\d+)\.",x.name); big=x.n_elements>=70000
            if m and big: lay.setdefault(int(m[1]),[]).append(x.name)
            elif not big: a,n,_=s.at[x.name]; s.m[a:a+n]=s.src[int(x.data_offset):int(x.data_offset)+n]
        s.nl=len(lay); s.groups=[list(range(i,min(i+4,s.nl))) for i in range(0,s.nl,4)]; s.names=[[n for i in g for n in lay[i]] for g in s.groups]+[["output.weight"]]; s.G=len(s.names); s.first=True; s.passes=[]; s.idx=None; s.size=off; s.params=sum(v[2] for v in s.at.values())
        x=s.R["token_embd.weight"]; s.row=int(x.n_bytes)//int(x.shape[1]); s.m.flush(); s.stay=s.G; s.home=set(); s.cut=0
        s.p=subprocess.Popen([HERE+"/train",small,mem,str(threads),str(ctx),str(words),str(seqs)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open("/tmp/slim.err","w")); l=s.p.stdout.readline()
        if l.strip()!=b"R": raise RuntimeError(open("/tmp/slim.err").read()[-900:])
        s.put("L "+" ".join(str(g[-1]) for g in s.groups)); s.put(f"K {s.G}"); s.lock=threading.Lock(); s.inmem=s.peak=0; s.par=[0]*s.G; s.parts=[[] for _ in range(s.G)]; s.ready={}
        class Z: bytes=0
        s.r=Z(); say(f"question's own model: {nf} neurons a layer, {s.params/1e9:.1f} billion parameters, {off/1e9:.1f} GB; ready in {time.time()-t:.0f} s")
    def pick(s,idx):                                # idx: neurons to keep, [layer, nf]
        s.idx=np.sort(np.ascontiguousarray(idx,np.int32),1); s.idx.shape==(s.nl,s.nf) or 1/0; s.home=set()
        if not s.first: s.put("H")
    def fill(s,parts):                              # only the word rows are asked for this way
        a0=s.at["token_embd.weight"][0]; o=int(s.R["token_embd.weight"].data_offset)
        for a,z in parts: s.m[a:a+z]=s.src[o+a-a0:o+a-a0+z]
    @property
    def rows(s): return (s.at["token_embd.weight"][0],s.row)
    def ahead(s,g): pass
    def load(s,g):
        t=time.time()
        for n in s.names[g]:
            x=s.R[n]; o=int(x.data_offset); a,z,_=s.at[n]; m=re.match(r"blk\.(\d+)\.ffn_(gate|up|down)",n)
            if not m:
                if s.first or g==s.G-1: s.m[a:a+z]=s.src[o:o+z]
                continue
            i=s.idx[int(m[1])]; d=s.m.ctypes.data+a; q=s.src.ctypes.data+o
            if m[2]=="down": CUT.cols(q,int(x.shape[1]),int(x.shape[0]),i.ctypes.data,s.nf,s.down,int(x.tensor_type.name=="Q4_1"),d)
            else: CUT.rows(q,int(x.n_bytes)//int(x.shape[1]),i.ctypes.data,s.nf,d)
        s.cut+=time.time()-t
    class _R(dict):
        def __init__(q,s): q.s=s
        def __getitem__(q,g):
            class F: result=lambda _:q.s.load(g)
            return F()
    def run(s,*a,**k): s.ready=Slim._R(s); s.cut=0; r=super().run(*a,**k); s.first=False; return r
    def drop(s,g):
        a=min(s.at[n][0] for n in s.names[g]); e=max(s.at[n][0]+s.at[n][1] for n in s.names[g]); b=(a+4095)//4096*4096; e=e//4096*4096
        if e>b: LIBC.fallocate(s.fd,3,b,e-b)
def scores(path,n,nl,ff): return np.memmap(path,np.float32,"r",shape=(n,2,nl,ff))
def choose(sc,nf,w=(1,1)):                          # sc [2,layer,neuron]: question words, answer words
    a=sum(w[j]*sc[j]/max(sc[j].sum(1).mean(),1e-9) for j in range(2)); return np.argpartition(-a,nf-1,1)[:,:nf]
