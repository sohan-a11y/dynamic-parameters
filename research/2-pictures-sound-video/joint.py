# one file with the eye part and the ear part
from gguf import GGUFReader,GGUFWriter,GGUFValueType as T
import sys
V,A=GGUFReader(sys.argv[1]),GGUFReader(sys.argv[2]); w=GGUFWriter(sys.argv[3],"clip"); done=set()
def put(k,f):
    if k in done or k.startswith("GGUF.") or k=="general.architecture": return
    done.add(k); t=f.types
    if t[0]==T.ARRAY: w.add_array(k,f.contents())
    else: w.add_key_value(k,f.contents(),t[0])
w.add_bool("clip.has_vision_encoder",True); w.add_bool("clip.has_audio_encoder",True); done|={"clip.has_vision_encoder","clip.has_audio_encoder","clip.projector_type"}
g=lambda R,k:R.fields[k].contents()
w.add_string("clip.vision.projector_type",g(V,"clip.projector_type")); w.add_string("clip.audio.projector_type",g(A,"clip.projector_type"))
for R in (V,A):
    for k,f in R.fields.items(): put(k,f)
names=set()
for R in (V,A):
    for t in R.tensors:
        assert t.name not in names,t.name; names.add(t.name); w.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); print(len(names),"tensors",g(V,"clip.projector_type"),g(A,"clip.projector_type"))
