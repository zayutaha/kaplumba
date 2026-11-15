import sys, numpy as np
sys.path.insert(0,'.')
import ptparse
c=ptparse.load(sys.argv[1],scores=False)
L={}
n=0
for cy,bl in c.items():
    for b,v in bl.items():
        if 'X' not in v: continue
        x=v['X']; sel=x['sel']; res=x['res']; rows=x['rows']
        if rows<2: continue
        n+=1
        seen=set(int(e) for e in sel[0] if e<512)
        for r in range(rows):
            m=0
            new=[int(e) for e in sel[r] if e<512 and int(e) not in seen]
            miss=sum(1 for e in new if not res[e])
            L.setdefault((b,r>0),[0,0]); L[(b,r>0)][0]+=miss
            if r>0: seen.update(new)
print(n)
tot1=sum(v[0] for (b,d),v in L.items() if d)
tot0=sum(v[0] for (b,d),v in L.items() if not d)
print('anchor misses',tot0,'draft misses',tot1)
for K in (1,2,3,4,8):
    print(K, sum(v[0] for (b,d),v in L.items() if d and b<K)/tot1)
print({b:L[(b,True)][0] for b in range(8)})
