exec(open('sim5.py').read().split("ident={p:p")[0])
ident={p:p for p in pools}
nb=collections.Counter(bp.values())
acc=collections.Counter(bp[b] for d,b,x in seq if d)
for alpha in (1.0,1.5,2.0,2.5):
    fl={p:(80 if nb[p]==1 else 128) for p in pools}
    rest=A-sum(fl[p]*pools[p][1] for p in pools); w={p:acc[p]**alpha for p in pools}; W=sum(w.values())
    sl={p:min(512*nb[p], fl[p]+int(rest*w[p]/W/pools[p][1])) for p in pools}
    print("floor128/80 alpha",alpha,sl,"%.1f MB/cyc"%runpools(ident,sl)[0],flush=True)
