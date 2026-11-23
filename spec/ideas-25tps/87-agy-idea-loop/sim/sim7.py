exec(open('sim2.py').read().split("A=sum(")[0])
import collections,sys
A=sum(n*s for n,s in pools.values())
acc=collections.Counter(b for d,b,x in seq if d)
blocks=sorted(acc)
def perlayer(sl,H,pc_gb=2.5):
    ar={b:LRFU(sl[b]*size(b)+1,H) for b in blocks}; pc=LRUB(pc_gb*1e9); ssd=0; prevb=None
    for dec,b,x in seq:
        k=(b,x); sz=size(b); a=ar[b]
        if b!=prevb: prevb=b; a.tick()
        a.vote(k)
        if a.has(k): continue
        if not pc.get(k):
            if dec: ssd+=sz
        pc.put(k,sz); a.put(k,sz)
    return ssd/NC/1e6
for alpha in (1.0,):
  for H in (256,512,1024):
    rest=A-sum(40*size(b) for b in blocks); w={b:acc[b]**alpha for b in blocks}; W=sum(w.values())
    sl={b:min(512,40+int(rest*w[b]/W/size(b))) for b in blocks}
    used=sum(sl[b]*size(b) for b in blocks)/1e9
    print(f"per-layer alpha={alpha} H={H} used={used:.3f}GB min/max slots {min(sl.values())}/{max(sl.values())}: {perlayer(sl,H):.1f} MB/cyc",flush=True)
