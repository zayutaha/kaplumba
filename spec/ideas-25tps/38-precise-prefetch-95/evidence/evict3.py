"""Eviction next-use predictors using router softmax scores (cap4). Per layer cache CAP slots; victim among residents not in current batch."""
import sys, numpy as np, ptparse, collections
cap=sys.argv[1]; CAP=int(sys.argv[2]) if len(sys.argv)>2 else 87
c=ptparse.load(cap+'/precise.bin'); cycs=sorted(c); H=len(cycs)//2
def softmax(s):
    s=s.astype(np.float32); s=s-s.max(1,keepdims=True); e=np.exp(s); return e/e.sum(1,keepdims=True)
need={}; prob={}
for ci,cy in enumerate(cycs):
    for b,v in c[cy].items():
        if 'X' not in v: continue
        X=v['X']; lanes=X['lanes']
        act=np.array([(r%8)<lanes[r//8] if lanes else True for r in range(X['rows'])])
        sel=X['sel'][act][:, :10].astype(int)
        need[(ci,b)]=sorted({e for e in sel.ravel().tolist() if e<512})
        P=v.get('P',{}).get(1)
        if P is not None and P['sc'] is not None:
            pr=softmax(P['sc'][:, :512]); a2=act[:pr.shape[0]]
            prob[(ci,b)]=pr[a2].max(0) if a2.any() else pr[0]
def run(policy, par):
    res=[dict() for _ in range(48)]  # b -> {e: last_use_time}
    ew=np.zeros((48,512),np.float32); fr=np.zeros((48,512),np.float32)
    co=[collections.defaultdict(lambda: collections.Counter()) for _ in range(48)]
    hits=[0,0];tot=[0,0]; t=0
    for ci in range(len(cycs)):
        for b in range(48):
            N=need.get((ci,b))
            if N is None: continue
            t+=1; pl=res[b]; S=set(N)
            # update predictor state with this cycle's information BEFORE decisions (router prob of this cycle is known one layer early)
            p=prob.get((ci,b))
            if policy in('ewma','ewma+co') and p is not None: ew[b]=(1-par)*ew[b]+par*p
            if policy in('ewmaneed','ewmaneed+co'):
                ew[b]*=(1-par); 
                for e in N: ew[b][e]+=par
            if policy in('co','ewma+co','ewmaneed+co'):
                for a in N:
                    for d in N:
                        if a!=d: co[b][a][d]+=1
            h=0
            for e in N:
                if e in pl: h+=1; pl[e]=t
                else:
                    if len(pl)>=CAP:
                        cand=[x for x in pl if x not in S]
                        if not cand: cand=list(pl)
                        if policy=='lrup': v=min(cand,key=lambda x:pl[x])
                        elif policy in('ewma','ewmaneed'): v=min(cand,key=lambda x:(ew[b][x],pl[x]))
                        elif policy=='co': v=min(cand,key=lambda x:(sum(co[b][x][y] for y in S)/(1.0+fr[b][x]),pl[x]))
                        elif policy=='ewmaneed+co': v=min(cand,key=lambda x:(ew[b][x]+par2*sum(co[b][x][y] for y in S)/(1.0+fr[b][x]),pl[x]))
                        elif policy=='ewma+co': v=min(cand,key=lambda x:(ew[b][x]+par2*sum(co[b][x][y] for y in S)/(1.0+fr[b][x]),pl[x]))
                        del pl[v]
                    pl[e]=t
                fr[b][e]+=1
            k=1 if ci>=H else 0; tot[k]+=len(N); hits[k]+=h
    return hits[1]/tot[1], tot[1]

par2=float(sys.argv[3]) if len(sys.argv)>3 else 0.002
for pol,p in [('ewmaneed',0.03),('ewmaneed',0.05),('ewmaneed',0.15),('ewmaneed+co',0.1)]:
    print(pol,p,par2 if '+co' in pol else '','held-out kept-hit %.4f'%run(pol,p)[0],flush=True)
