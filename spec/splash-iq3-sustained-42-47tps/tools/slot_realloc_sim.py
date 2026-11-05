import json,gzip,collections,sys,math,heapq
path=sys.argv[1]; per=int(sys.argv[2])
steps=collections.defaultdict(list)
for l in gzip.open(path,'rt'):
    d=json.loads(l)
    if d.get('type')!='routes' or d['phase']!='decode': continue
    r=d['rows']; s=d['selected']; w=len(s)//r; v=min((d.get('verify_rows') or [r])[0],r)
    steps[d['block']].append(frozenset(e for e in s[:v*w] if e<512))
L=sorted(steps); T=min(len(steps[b]) for b in L); warm=T//10
def misses(b,cap,pol):
    seq=steps[b][:T]; cache={}; score=collections.defaultdict(float); m=0; q=0
    if pol=='belady':
        nxt=[dict() for _ in seq]; last={}
        for t in range(T-1,-1,-1):
            for e in seq[t]: nxt[t][e]=last.get(e,math.inf)
            for e in seq[t]: last[e]=t
    for t,s in enumerate(seq):
        for e in list(score): score[e]*=2**(-1/128)
        for e in s: score[e]+=1
        if t>=warm: q+=len(s); m+=sum(1 for e in s if e not in cache)
        for e in s: cache[e]=nxt[t][e] if pol=='belady' else 0
        over=len(cache)-cap
        if over>0:
            cand=[e for e in cache if e not in s]
            if pol=='belady': cand.sort(key=lambda e:-cache[e])
            else: cand.sort(key=lambda e:score[e])
            for e in cand[:over]: del cache[e]
    return m,q
for pol in ('lrfu','belady'):
    caps=list(range(per-40,per+81,10))
    tab={b:{c:misses(b,c,pol) for c in caps} for b in L}
    Q=sum(tab[b][per][1] for b in L)
    uni=sum(tab[b][per][0] for b in L)
    # greedy marginal reallocation in steps of 10 slots, total fixed
    alloc={b:per for b in L}
    for _ in range(400):
        gain=[(tab[b][alloc[b]][0]-tab[b][alloc[b]+10][0],b) for b in L if alloc[b]+10 in tab[b]]
        loss=[(tab[b][alloc[b]-10][0]-tab[b][alloc[b]][0],b) for b in L if alloc[b]-10 in tab[b]]
        if not gain or not loss: break
        g,bg=max(gain); l,bl=min(loss)
        if g<=l or bg==bl: break
        alloc[bg]+=10; alloc[bl]-=10
    opt=sum(tab[b][alloc[b]][0] for b in L)
    print(pol,'uniform hit',round(1-uni/Q,3),'reallocated hit',round(1-opt/Q,3),'alloc range',min(alloc.values()),max(alloc.values()))
