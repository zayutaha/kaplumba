exec(open('sim2.py').read().split("A=sum(")[0])
A=sum(n*s for n,s in pools.values())/1e9
def two_global(H,pc_gb=2.5):
    ar=LRFU(A*1e9,H); pc=LRUB(pc_gb*1e9); ssd=0; prevb=None
    for dec,b,x in seq:
        k=(b,x); sz=size(b)
        if b!=prevb: prevb=b; ar.tick()
        ar.vote(k)
        if ar.has(k): continue
        if not pc.get(k):
            if dec: ssd+=sz
        pc.put(k,sz); ar.put(k,sz)
    return ssd/NC/1e6
import sys
for H in [int(x) for x in sys.argv[2:]]:
    print(f"H={H}: two-tier GLOBAL LRFU arena {A:.2f} + pc 2.5 = {two_global(H):.1f}", flush=True)
