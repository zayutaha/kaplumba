exec(open('sim2.py').read().split("A=sum(")[0])
import collections, itertools
A=sum(n*s for n,s in pools.values())
def runpools(merge, slots, H=512, pc_gb=2.5):
    # merge: pool->newpool ; slot size of newpool = max member slot size
    np_size=collections.defaultdict(float)
    for p,(n,s) in pools.items(): np_size[merge[p]]=max(np_size[merge[p]],s)
    tot=sum(slots[q]*np_size[q] for q in slots)
    assert tot<=A+1, (tot/1e9, A/1e9)
    ar={q:LRFU(slots[q]*np_size[q]+1,H) for q in slots}
    # caps in bytes: each entry occupies a full slot -> use slot-size units
    pc=LRUB(pc_gb*1e9); ssd=0; prevb=None
    for dec,b,x in seq:
        k=(b,x); sz=size(b); q=merge[bp[b]]; a=ar[q]
        if b!=prevb: prevb=b; a.tick()
        a.vote(k)
        if a.has(k): continue
        if not pc.get(k):
            if dec: ssd+=sz
        pc.put(k,sz); a.put(k,np_size[q])
    return ssd/NC/1e6, tot/1e9
ident={p:p for p in pools}
print("baseline", runpools(ident,{p:pools[p][0] for p in pools}), flush=True)
merge={0:0,1:1,2:2,3:3,4:4,5:0,6:4}
sz={q:max(pools[p][1] for p in pools if merge[p]==q) for q in set(merge.values())}
acc=collections.Counter(merge[bp[b]] for d,b,x in seq if d)
# split: floor 320 each, rest proportional to access^alpha * size
for alpha in (0.5,1.0,1.5):
    base={q:320 for q in sz}; rest=A-sum(320*sz[q] for q in sz)
    w={q:acc[q]**alpha for q in sz}; W=sum(w.values())
    sl={q:320+int(rest*w[q]/W/sz[q]) for q in sz}
    print("merge5->0,6->4 alpha",alpha,sl, runpools(merge,sl), flush=True)
