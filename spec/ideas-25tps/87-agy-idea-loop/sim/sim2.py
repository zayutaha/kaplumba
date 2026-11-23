import json,sys,heapq,math
from collections import OrderedDict
d=json.load(open(sys.argv[1])); pools={int(k):v for k,v in d['pools'].items()}; bp={int(k):v for k,v in d['blockpool'].items()}
seq=d['seq']; NC=371
size=lambda b: pools[bp[b]][1]
class LRFU:
    """byte-capacity LRFU; epoch ticks once per load; potential = log2(score)+epoch/H"""
    def __init__(s,cap,H): s.cap=cap; s.H=H; s.pot={}; s.res={}; s.used=0; s.h=[]; s.ep=0; s.lastvote={}
    def tick(s): s.ep+=1
    def vote(s,k):
        if s.lastvote.get(k)==s.ep: return
        s.lastvote[k]=s.ep
        now=s.ep/s.H; p=s.pot.get(k,-math.inf)
        sc=(2**(p-now) if p>-math.inf else 0)+1.0
        s.pot[k]=math.log2(sc)+now
        if k in s.res: heapq.heappush(s.h,(s.pot[k],k))
    def has(s,k): return k in s.res
    def put(s,k,sz):
        s.res[k]=sz; s.used+=sz; heapq.heappush(s.h,(s.pot.get(k,-1e18),k))
        keep=[]
        while s.used>s.cap and s.h:
            p,v=heapq.heappop(s.h)
            if v==k: keep.append((p,v)); continue
            if v in s.res and s.pot.get(v,-1e18)==p:
                s.used-=s.res.pop(v)
        for e in keep: heapq.heappush(s.h,e)
class LRUB:
    def __init__(s,cap): s.cap=cap; s.d=OrderedDict(); s.used=0
    def get(s,k):
        if k in s.d: s.d.move_to_end(k); return True
        return False
    def put(s,k,sz):
        if k in s.d: s.d.move_to_end(k); return
        s.d[k]=sz; s.used+=sz
        while s.used>s.cap: _,v=s.d.popitem(last=False); s.used-=v
def run(mode,H,pc_gb=2.5,uni_gb=None):
    ssd=0; prevb=None
    if mode=='two':
        ar={p:LRFU(pools[p][0]*pools[p][1]+1,H) for p in pools}; pc=LRUB(pc_gb*1e9)
    else:
        c=LRFU(uni_gb*1e9,H)
    for dec,b,x in seq:
        k=(b,x); sz=size(b)
        if b!=prevb:
            prevb=b
            if mode=='two': ar[bp[b]].tick()
            else: c.tick()
        cc=ar[bp[b]] if mode=='two' else c
        cc.vote(k)
        if cc.has(k): continue
        if mode=='two':
            if not pc.get(k):
                if dec: ssd+=sz
            pc.put(k,sz)
        elif dec: ssd+=sz
        cc.put(k,sz)
    return ssd/NC/1e6
A=sum(n*s for n,s in pools.values())/1e9
for H in (128,512,2048):
    print(f"H={H}: two-tier LRFU arena + LRU pc2.5 = {run('two',H):.1f} MB/cyc", flush=True)
for H in (512*14, 512*48, 4096*48):
    print(f"Hglob={H}: unified LRFU {A+2.5:.2f} GB = {run('uni',H,uni_gb=A+2.5):.1f}   unified LRFU {A:.2f} GB = {run('uni',H,uni_gb=A):.1f}", flush=True)
