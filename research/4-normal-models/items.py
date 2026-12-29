from bench import *
import transformers; transformers.logging.set_verbosity_error()
b=Bench("/tmp/hf/l3"); E=b.build(n=(24,8,8),most=(12,40,40)); W=text("Salesforce/wikitext","wikitext-2-raw-v1/train-00000-of-00001.parquet","text",400000); C=text("google-research-datasets/mbpp","full/train-00000-of-00001.parquet","code",120000); w=b.tok(W)["input_ids"]; c=b.tok(C)["input_ids"]; json.dump(dict(pre=E[0][1][:b.pre],items=[(k,p[b.pre:],o,q,t) for k,p,o,q,t in E],wiki=w[:60000],code=c[:30000]),open("items_l3.json","w")); print(b.pre,len(E),sum(len(p)-b.pre+len(o) for _,p,o,_,_ in E))
