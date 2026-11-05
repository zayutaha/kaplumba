import sys,json,gzip,collections,heapq,math
path=sys.argv[1]
op=gzip.open if path.endswith('.gz') else open; caps=[int(x) for x in sys.argv[2].split(',')]
steps=collections.defaultdict(list)  # layer -> list of sets
rowsseen=collections.Counter()
for l in op(path,'rt'):
    d=json.loads(l)
    if d.get('type')!='routes': continue
    k=d['top_k']; r=d['rows']; sel=d['selected']; w=len(sel)//r
    if d['phase']!='decode': continue   # decode verify steps only (prefill chunks have far more locality)
    rowsseen[(d['phase'],r)]+=1
    v=(d.get('verify_rows') or [r])[0]; v=min(v,r)
    steps[d['block']].append(frozenset(e for e in sel[:v*w] if e<512))
print('records',dict(rowsseen))
L=sorted(steps); T=min(len(steps[b]) for b in L)
print('layers',len(L),'steps/layer',T, 'avg unique/step', sum(len(s) for b in L for s in steps[b][:T])/len(L)/T)
def run(cap,pol):
    req=mis=0; warm=T//10
    for b in L:
        seq=steps[b][:T]
        if pol=='belady':
            nxt=[dict() for _ in seq]; last={}
            for t in range(T-1,-1,-1):
                for e in seq[t]: nxt[t][e]=last.get(e,math.inf)
                for e in seq[t]: last[e]=t
        cache={}; score=collections.defaultdict(float)
        for t,s in enumerate(seq):
            if pol=='lrfu':
                for e in list(score): score[e]*=2**(-1/32)
                for e in s: score[e]+=1
            miss=[e for e in s if e not in cache]
            if t>=warm: req+=len(s); mis+=len(miss)
            for e in s:
                if pol=='belady': cache[e]=nxt[t][e]
                elif pol=='lru': cache[e]=t
                elif pol=='lrfu': cache[e]=0
            if pol=='lrfu':
                for e in cache: cache[e]=score[e]+ (1e6 if e in s else 0)
            over=len(cache)-cap
            if over>0:
                if pol=='belady':
                    # evict farthest next use, never current step
                    cand=[(v,e) for e,v in cache.items() if e not in s]
                    for v,e in heapq.nlargest(over,cand): del cache[e]
                else:
                    cand=[(v,e) for e,v in cache.items() if e not in s]
                    for v,e in heapq.nsmallest(over,cand): del cache[e]
    return 1-mis/req
for cap in caps:
    print(cap, ' '.join(f'{p} {run(cap,p):.3f}' for p in ('lru','lrfu','belady')),flush=True)
