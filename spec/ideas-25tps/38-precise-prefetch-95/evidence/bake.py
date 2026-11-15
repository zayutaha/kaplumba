"""R2 predictor bake-off. usage: bake.py capdir [depth]. Held-out: first half cycles = tune/train, second half = report."""
import sys, numpy as np, ptparse, collections
cap=sys.argv[1]; depth=int(sys.argv[2]) if len(sys.argv)>2 else 1
c=ptparse.load(cap+'/precise.bin')
cycs=sorted(c); H=len(cycs)//2
EXB=1.40; TPC=1.74
def active(X):
    rows=X['rows']; lanes=X['lanes']
    return np.array([ (r%8) < lanes[r//8] if lanes else True for r in range(rows)])
def softmax(s):
    s=s.astype(np.float32); s=s-s.max(1,keepdims=True); e=np.exp(s); return e/e.sum(1,keepdims=True)
recs=[]   # per (cyc,b): dict
last_route=collections.defaultdict(lambda: collections.deque(maxlen=8))  # b -> deque of sets of experts of previous cycles
coact=collections.defaultdict(lambda: np.zeros((512,512),np.float32))
for ci,cy in enumerate(cycs):
    for b in sorted(c[cy]):
        v=c[cy][b]
        if 'X' not in v or depth not in v.get('P',{}) or b==0: continue
        X=v['X']; P=v['P'][depth]; act=active(X)
        sel=X['sel'][:, :10].astype(int)
        need=set(sel[act].ravel().tolist())-{e for e in need_sh} if False else set(sel[act].ravel().tolist())
        need={e for e in need if e<512}
        T={e for e in need if not X['res'][e]}
        pr=softmax(P['sc'][:512*0+len(P['sc'])] if P['sc'].shape[1]==512 else P['sc'][:, :512])
        actp=act[:pr.shape[0]]
        recs.append(dict(ci=ci,b=b,T=T,need=need,pr=pr[actp] if actp.any() else pr[:1],ex=P['ex'][actp][:, :10] if actp.any() else P['ex'][:1,:10],w=P['w'][actp][:, :10] if actp.any() else P['w'][:1,:10],pres=P['res'],
                         prev=[set(s) for s in last_route[b]]))
        last_route[b].append(need)
print(len(recs),'records; mean |T| per (cyc,block) %.2f'%np.mean([len(r['T']) for r in recs]), ' needed %.2f'%np.mean([len(r['need']) for r in recs]))
def evalrank(score_fn, ks=(4,6,8,10,12,16,24), thr=None, split='held'):
    out=[]
    sub=[r for r in recs if (r['ci']>=H)==(split=='held')]
    ncyc=len({r['ci'] for r in sub})
    totT=sum(len(r['T']) for r in sub)
    for k in ks:
        tp=pred=0
        for r in sub:
            s=score_fn(r)           # array 512
            s=np.where(r['pres'],-1e9,s)  # only non-resident are read
            top=np.argpartition(-s,k)[:k]; top=[e for e in top if s[e]>-1e8]
            pred+=len(top); tp+=len(r['T'].intersection(top))
        out.append((k,tp/max(pred,1),tp/totT,pred/ncyc*EXB/TPC))
    return out
def s_current(r):
    s=np.full(512,-1.0,np.float32)
    for row in range(r['ex'].shape[0]):
        for e,w in zip(r['ex'][row],r['w'][row]):
            if e<512: s[e]=max(s[e],0)+w+100
    return s
def s_prob(r): return r['pr'].sum(0)
def s_probmax(r): return r['pr'].max(0)
def s_prev(lam):
    def f(r):
        s=r['pr'].sum(0).copy()
        for i,p in enumerate(reversed(r['prev'])):
            for e in p: s[e]+=lam*(0.7**i)
        return s
    return f
for name,fn in [('current(sum w+100)',s_current),('softmax-sum',s_prob),('softmax-max',s_probmax),('softmax+recent0.3',s_prev(0.3)),('softmax+recent1',s_prev(1.0)),('softmax+recent3',s_prev(3.0))]:
    print(name)
    for k,p,r_,mb in evalrank(fn): print('   K=%2d precision %.3f recall %.3f MB/token(spec) %.1f'%(k,p,r_,mb))
