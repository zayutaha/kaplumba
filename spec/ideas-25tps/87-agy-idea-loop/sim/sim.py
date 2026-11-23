import json,sys
from collections import OrderedDict
d=json.load(open(sys.argv[1])); pools={int(k):v for k,v in d['pools'].items()}; bp={int(k):v for k,v in d['blockpool'].items()}
seq=d['seq']; NC=371
size=lambda b: pools[bp[b]][1]
class LRUB:
    def __init__(s,cap): s.cap=cap; s.d=OrderedDict(); s.used=0
    def get(s,k):
        if k in s.d: s.d.move_to_end(k); return True
        return False
    def put(s,k,sz):
        if k in s.d: s.d.move_to_end(k); return
        s.d[k]=sz; s.used+=sz
        while s.used>s.cap: _,v=s.d.popitem(last=False); s.used-=v
def two_tier(pc_gb):
    arena={p:LRUB(pools[p][0]*pools[p][1]+1) for p in pools}
    pc=LRUB(pc_gb*1e9); ssd=0
    for dec,b,x in seq:
        k=(b,x); sz=size(b); a=arena[bp[b]]
        if a.get(k): continue
        if not pc.get(k):
            if dec: ssd+=sz
        pc.put(k,sz); a.put(k,sz)
    return ssd/NC/1e6
def unified(gb):
    c=LRUB(gb*1e9); ssd=0
    for dec,b,x in seq:
        k=(b,x); sz=size(b)
        if not c.get(k):
            if dec: ssd+=sz
            c.put(k,sz)
    return ssd/NC/1e6
arena_gb=sum(n*s for n,s in pools.values())/1e9
tok=lambda mb: 2.4295*1000/(mb/4.25+25.3)
print(f"arena {arena_gb:.3f} GB")
for pc in (0,2.5,3.5,4.78):
    m=two_tier(pc); print(f"two-tier arena LRU + pc {pc} GB: demand SSD {m:.1f} MB/cycle")
for g in (arena_gb, arena_gb+2.5, arena_gb+3.5, arena_gb+4.78):
    m=unified(g); print(f"unified LRU {g:.2f} GB: demand SSD {m:.1f} MB/cycle")
