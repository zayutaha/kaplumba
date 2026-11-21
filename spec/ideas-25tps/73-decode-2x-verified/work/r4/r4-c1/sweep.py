#!/usr/bin/env python3
"""F1 sweep: sign/lambda of cross-layer hotness vs physical MB (test cycles).
Also controls: pure-frequency, pure-hot, LRU, and LRU+hot hybrid (fair test)."""
import sys, pickle, bisect, heapq, time
import numpy as np
import csim, oracle

TRAIN_HI=183; NB,NE=48,512; C=2.5e9

def main():
    obj=pickle.load(open(sys.argv[1],"rb"))
    reads=obj["reads"]; cyc=obj["cyc"]; demand=obj["demand"]; rb=obj["rb"]; ncyc=obj["ncyc"]
    n=len(reads)
    rbd=[x for x in rb if x[3]=="decode"]; rs=[x[0] for x in rbd]; rblk=[x[2] for x in rbd]
    bcur=[]
    for r in reads:
        j=bisect.bisect_right(rs,r[0])-1; bcur.append(rblk[j] if j>=0 else 0)
    K={}
    for c in range(ncyc):
        acc=set()
        for b in range(NB):
            K[(c,b)]=np.fromiter(acc,np.int32); acc.update(demand.get((c,b),()))
    # train tables (cycles 0..182 only)
    freq=np.zeros((NB,NE),np.uint16); co16=np.zeros((NB,NE,NE),np.uint16)
    for c in range(TRAIN_HI):
        sets=[np.fromiter(demand.get((c,b),()),np.int32) for b in range(NB)]
        for b in range(NB):
            if len(sets[b]): freq[b,sets[b]]+=1
        acc=set(); pref=[]
        for b in range(NB):
            pref.append(np.fromiter(acc,np.int32)); acc.update(sets[b].tolist())
        for b in range(NB):
            eps,es=pref[b],sets[b]
            if len(eps) and len(es): co16[b,eps[:,None],es[None,:]]+=1
    cnt=freq.sum(0).astype(np.float32)
    P=co16.astype(np.float32)
    for b in range(NB):
        P[b]/=np.maximum(cnt[:,None],1.0)

    def hot(b,e,c,bc):
        eps=K.get((c,bc))
        if eps is None or len(eps)==0: return 0.0
        return float(P[b,eps,e].sum())

    base=10.0/(freq.astype(np.float32)+1.0)

    def phys(fast):
        dp=sp=0.0; nt=ncyc-TRAIN_HI
        for i in range(n):
            c=cyc[i]
            if c<TRAIN_HI or c<0 or fast[i]: continue
            if reads[i][4]: sp+=reads[i][3]
            else: dp+=reads[i][3]
        return (dp+sp)/nt/1e6

    def run(kind, lam=1.0):
        # priority = larger means "keep"; evict MIN priority.
        # cache[key]=[size, priority, ver] ; heap=(priority, ver, key)
        cache={}; heap=[]; ver=[0]; used=0; fast=[False]*n
        for i,r in enumerate(reads):
            c=cyc[i]
            if c<0: continue
            (seq,t0,t1,nb,spec,block,ef,ec,proj,piece,pool)=r
            keys=[(block,ef+x,proj,piece) for x in range(ec)]
            sz=max(1,nb//ec)
            fast[i]=all(kk in cache for kk in keys)
            bc=bcur[i]
            for kk in keys:
                bb,ee=kk[0],kk[1]
                h=hot(bb,ee,c,bc) if ("hot" in kind) else 0.0
                if kind=="lru": pr=float(i)
                elif kind=="freq": pr=float(base[bb,ee])
                elif kind=="hot": pr=-h
                elif kind=="base+hot": pr=float(base[bb,ee])+lam*h
                elif kind=="lru+hot": pr=float(i)+lam*1000.0*h
                elif kind=="lru-hot": pr=float(i)-lam*1000.0*h
                else: pr=float(i)
                cur=cache.get(kk)
                if cur is not None:
                    cur[1]=pr; ver[0]+=1; cur[2]=ver[0]; heapq.heappush(heap,(pr,ver[0],kk))
                else:
                    cache[kk]=[sz,pr,ver[0]]; used+=sz; heapq.heappush(heap,(pr,ver[0],kk))
            while used>C and cache:
                pr,vv,kk=heapq.heappop(heap); cur=cache.get(kk)
                if cur is None or cur[2]!=vv or cur[1]!=pr: continue
                used-=cur[0]; del cache[kk]
        return phys(fast)

    # Belady test reference
    occ=oracle.build_occ(reads); fb=oracle.belady_fast(reads,C,occ)
    print("BELADY test pc-only phys %.1f"%phys(fb))

    for kind,lam in [("lru",0),("freq",0),("hot",0),("base+hot",0.5),("base+hot",2.0),
                     ("lru+hot",0.01),("lru+hot",0.1),("lru+hot",1.0),
                     ("lru-hot",0.01),("lru-hot",0.1),("lru-hot",1.0)]:
        t=time.time(); p=run(kind,lam)
        print("%-9s lam=%-5s phys %.1f  [%.1fs]"%(kind,lam,p,time.time()-t))

if __name__=="__main__": main()
