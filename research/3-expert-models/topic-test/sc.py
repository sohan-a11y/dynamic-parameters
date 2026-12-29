import re,collections; from q import T
A={q:a for L in T.values() for q,a in L}; R=collections.OrderedDict()
for l in open("a.tsv",errors="replace"):
    c,t,q,x=l.rstrip("\n").split("\t"); R.setdefault(c,collections.OrderedDict()).setdefault(t,[]).append(bool(re.search(A[q],x.lower())))
for c,d in R.items():
    n=sum(map(len,d.values())); K=64 if c=="all" else int(re.sub(r"\D","",c)); print(f"{c:10s} {sum(map(sum,d.values()))}/{n}  parameters {0.899+6.040*K/64:.2f}B ",{t:f"{sum(v)}/{len(v)}" for t,v in d.items()})
