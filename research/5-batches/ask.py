"""python3 ask.py q32 "your question"      a big normal model answers, a few billion parameters at a time"""
import sys,time; from train import *
if __name__=="__main__":
    n,q=sys.argv[1],sys.argv[2]; gb=float(sys.argv[3]) if len(sys.argv)>3 else 2.8; T=Train(BIG[n],SMALL,gb=gb,ctx=2048,words=700,seqs=12)
    t=time.time(); a=T.run([wrap(q,n)],most=200,draft=60,branches=6,blen=8,tau=.3)[0]; print("\nThe small AI alone:",a.get("draft","").strip()); print("After the big AI's check:",a["text"].strip()); print(f"{T.stats['passes']} passes, {T.stats['gb']} GB read and dropped, {time.time()-t:.0f} s, at most {T.stats["peak_b"]} billion parameters here at once, {T.stats["ram_peak"]} GB of memory"); T.close()
