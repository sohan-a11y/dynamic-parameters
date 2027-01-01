"""What does a bank call on requests for which it holds nothing? usage: calls.py BANK=folder"""
from ask import *; from everyday2 import NOTHING
if __name__ == "__main__":
    b = ([a[5:] for a in sys.argv if a.startswith("BANK=")] + ["bank"])[0]; S = Small().slim(); B = Bank(S, b); F_ = json.load(open("data/free.json"))["nothing"]
    for n, Q in (("30 new requests", NOTHING), ("20 requests seen before", F_)): C = B.call(Q); print(f"{b}: {n}: something is called for {sum(c is not None for c in C)}", [(q, c[1]) for q, c in zip(Q, C) if c])
    print("DONE")
