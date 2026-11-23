exec(open('sim5.py').read().split("ident={p:p")[0])
def best(merge, alphas=(1.5,2.0,2.5)):
    sz={q:max(pools[p][1] for p in pools if merge[p]==q) for q in set(merge.values())}
    acc=collections.Counter(merge[bp[b]] for d,b,x in seq if d)
    for alpha in alphas:
        rest=A-sum(320*sz[q] for q in sz); w={q:acc[q]**alpha for q in sz}; W=sum(w.values())
        sl={q:320+int(rest*w[q]/W/sz[q]) for q in sz}
        print(merge, "alpha",alpha,sl, "%.1f MB/cyc"%runpools(merge,sl)[0], flush=True)
best({0:0,1:1,2:2,3:3,4:4,5:0,6:4},(2.0,2.5))
best({0:0,1:1,2:2,3:2,4:4,5:0,6:4})
best({0:0,1:2,2:2,3:2,4:4,5:0,6:4})
