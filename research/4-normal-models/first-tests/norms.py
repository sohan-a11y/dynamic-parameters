import sys,numpy as np,struct; from gguf import GGUFReader; from gguf.quants import dequantize
R={t.name:t for t in GGUFReader(sys.argv[1]).tensors}; L=len([k for k in R if k.endswith("ffn_up.weight")]); O=[]
for i in range(L):
    u=dequantize(R[f"blk.{i}.ffn_up.weight"].data,R[f"blk.{i}.ffn_up.weight"].tensor_type); d=dequantize(R[f"blk.{i}.ffn_down.weight"].data,R[f"blk.{i}.ffn_down.weight"].tensor_type)
    O.append(np.linalg.norm(d,axis=0))
O=np.stack(O).astype(np.float32); open(sys.argv[2],"wb").write(struct.pack("<ii",*O.shape)+O.tobytes()); print(O.shape,O.min(),O.max())
ffn=sum(int(t.n_elements) for k,t in R.items() if ".ffn_" in k and "norm" not in k); al=sum(int(t.n_elements) for t in R.values()); print("all",al/1e9,"feed-forward",ffn/1e9)
