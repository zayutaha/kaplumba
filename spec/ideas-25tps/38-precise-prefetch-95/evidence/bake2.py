import sys, numpy as np, ptparse, collections
from sklearn.ensemble import HistGradientBoostingClassifier
exec(open('bake.py').read().split("def evalrank")[0].replace("cap=sys.argv[1]; depth=int(sys.argv[2]) if len(sys.argv)>2 else 1","cap=sys.argv[1]; depth=int(sys.argv[2]) if len(sys.argv)>2 else 1"))
CAND=24
def feats(r):
    pr=r['pr']; nrow=pr.shape[0]
    mx=pr.max(0); sm=pr.sum(0); s=np.where(r['pres'],-1,mx)
    idx=np.argsort(-s)[:CAND]; idx=[e for e in idx if s[e]>=0]
    # per-row rank of expert (min over rows)
    rk=np.argsort(np.argsort(-pr,axis=1),axis=1).min(0)
    cw=np.zeros(512,np.float32)
    for row in range(r['ex'].shape[0]):
        for e,w in zip(r['ex'][row],r['w'][row]):
            if e<512: cw[e]+=w
    rows=[]
    for j,e in enumerate(idx):
        inprev=sum(e in p for p in r['prev'])
        rows.append([mx[e],sm[e],rk[e],j,nrow,r['b'],cw[e],mx[idx[0]],sm[idx].sum(),inprev,len(idx)])
    return idx,np.array(rows,np.float32)
Xtr=[];ytr=[];sub={'tr':[], 'te':[]}
for r in recs:
    idx,F=feats(r)
    if not idx: continue
    y=np.array([e in r['T'] for e in idx])
    (sub['tr'] if r['ci']<H else sub['te']).append((r,idx,F,y))
Xtr=np.vstack([f for _,_,f,_ in sub['tr']]); ytr=np.concatenate([y for *_,y in sub['tr']])
m=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.1,max_depth=5).fit(Xtr,ytr)
ncyc=len({r['ci'] for r,*_ in sub['te']}); totT=sum(len(r['T']) for r,*_ in sub['te'])
P=np.concatenate([m.predict_proba(f)[:,1] for _,_,f,_ in sub['te']]); Y=np.concatenate([y for *_,y in sub['te']])
print('held-out candidates',len(Y),'positives in cands',Y.sum(),'of T',totT,'(cand recall ceiling %.3f)'%(Y.sum()/totT))
print('GBM threshold sweep  (precision, recall, spec MB/token if all issued)')
for th in (0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6):
    sel=P>=th; tp=(Y&sel).sum()
    print(' th %.2f  issued/cyc %.0f precision %.3f recall %.3f  MB/token %.1f'%(th,sel.sum()/ncyc,tp/max(sel.sum(),1),tp/totT,sel.sum()/ncyc*EXB/TPC))
import pickle; pickle.dump(m,open('gbm_d%d.pkl'%depth,'wb'))
