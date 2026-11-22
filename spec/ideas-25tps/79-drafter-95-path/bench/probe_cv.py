#!/usr/bin/env python3
"""Spec 79 R3: leave-one-request-out information-bound probes.

Same data as probe.py.  Every reported alpha is out-of-sample: the test request
is never used for fitting or for choosing hyper-parameters (a second request is
held out as an inner validation set).  No model load / build / engine use.
"""
import sys, os, struct, json, time
sys.path.insert(0, '/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages')
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

def bf16(u): return (u.astype(np.uint32)<<16).view(np.float32)
def log(m): print('['+time.strftime('%H:%M:%S')+'] '+m, flush=True)

DUMP=os.path.expanduser('~/.kaplumba/data/draft-proofreader')
CH=DUMP+'/chunk-00000.bin'; DR=DUMP+'/draft_reference.bin'
HERE=os.path.dirname(__file__); REC=25880; DREC=1364
SEED=0; rng=np.random.default_rng(SEED)

# load draft reference
ND=(os.path.getsize(DR)-64)//DREC
dreq=np.empty(ND,dtype=np.int64); dapos=np.empty(ND,dtype=np.int64)
cand=np.empty((ND,16),dtype=np.int64); rawlogit=np.empty((ND,16),dtype=np.float32)
q_today=np.empty((ND,16),dtype=np.float32)
with open(DR,'rb') as g:
    g.read(64)
    for i in range(ND):
        rr=g.read(DREC)
        dreq[i],dapos[i],_=struct.unpack('<QQI',rr[:20])
        cand[i]=np.frombuffer(rr,dtype='<u4',count=16,offset=20)
        rawlogit[i]=np.frombuffer(rr,dtype='<f4',count=16,offset=468)
        q_today[i]=np.frombuffer(rr,dtype='<f4',count=16,offset=916)

reqs=np.load(HERE+'/idx_reqs.npy').astype(np.int64); poses=np.load(HERE+'/idx_poses.npy').astype(np.int64)
key={(int(a),int(b)):i for i,(a,b) in enumerate(zip(reqs,poses))}
N=ND
feat=np.empty((N,12800),dtype=np.float32); id32=np.empty((N,32),dtype=np.int64)
pv32=np.empty((N,32),dtype=np.float32)
with open(CH,'rb') as f:
    f.read(64)
    for i in range(ND):
        jn=key[(int(dreq[i]),int(dapos[i])+1)]
        f.seek(64+jn*REC); rr=f.read(REC)
        feat[i]=bf16(np.frombuffer(rr,dtype='<u2',count=12800,offset=24))
        id32[i]=np.frombuffer(rr,dtype='<u4',count=32,offset=25624)
        pv32[i]=np.frombuffer(rr,dtype='<f4',count=32,offset=25752)
p_cand=np.zeros((N,16),dtype=np.float32)
for i in range(N):
    mp={int(t):float(p) for t,p in zip(id32[i],pv32[i])}
    for c in range(16): p_cand[i,c]=mp.get(int(cand[i,c]),0.)
psum=p_cand.sum(1)
valid=psum>1e-6
log('loaded %d cycles, valid %d, support ceiling %.4f' % (N,valid.sum(),psum.mean()))

# seeded low-dimensional projection of features
D=128
P=rng.standard_normal((12800,D)).astype(np.float32)/np.sqrt(12800)
z=feat@P
zn=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-6)

def softmax(L):
    m=L.max(1,keepdims=True); e=np.exp(L-m); return e/e.sum(1,keepdims=True)
def alpha(q,p): return float(np.minimum(q,p).sum(1).mean())

def fit_temperature(L, p, grid):
    best=(-1,None)
    for T in grid:
        a=alpha(softmax(L/T),p)
        if a>best[0]: best=(a,T)
    return best[1]

def fit_logit_cal(L, p, lam=1e-3):
    """2-param score = beta*L + b, fitted by weighted least squares to p on logit scale."""
    # targets: log(p + eps) restricted to candidates
    t=np.log(p+1e-6)
    # solve for beta,b per candidate column then share: simple closed form on flattened
    A=np.stack([L.ravel(),np.ones(L.size)],axis=1)
    y=t.ravel()
    w=np.linalg.solve(A.T@A+lam*np.eye(2), A.T@y)
    return float(w[0]), float(w[1])

def ridge_fit(X, target, lam):
    G=X.T@X+lam*np.eye(X.shape[1])
    return np.linalg.solve(G, X.T@target)

ureq=np.unique(dreq)
folds={}
for test_req in ureq:
    te=(dreq==test_req)&valid
    tr=(dreq!=test_req)&valid
    # inner validation request: pick one from train requests (deterministic)
    other=ureq[ureq!=test_req]
    val_req=other[0]
    va=(dreq==val_req)&valid
    inner_tr=tr&(~va)
    res={}
    # --- A: temperature on drafter raw logits (fit on inner train) ---
    T=fit_temperature(rawlogit[inner_tr],p_cand[inner_tr],
                      [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1.0,1.5,2.0])
    res['A_logit_temp']=alpha(softmax(rawlogit[te]/T),p_cand[te])
    # --- B: 2-param logit calibration ---
    beta,b=fit_logit_cal(rawlogit[inner_tr],p_cand[inner_tr])
    res['B_logit_cal']=alpha(softmax(beta*rawlogit[te]+b),p_cand[te])
    # --- C: kNN on features, average neighbour p ---
    for k in [1,5,20,50]:
        sim=zn[te]@zn[inner_tr].T
        idx=np.argpartition(-sim,k,axis=1)[:,:k]
        pp=p_cand[np.where(inner_tr)[0][idx]].mean(1)
        qq=pp/np.maximum(pp.sum(1,keepdims=True),1e-9)
        res['C_knn_k%d'%k]=alpha(qq,p_cand[te])
    # --- D: ridge on [logits, features] -> log(p_cand) ---
    Xtr=np.concatenate([rawlogit[inner_tr],z[inner_tr]],axis=1).astype(np.float64)
    Xte=np.concatenate([rawlogit[te],z[te]],axis=1).astype(np.float64)
    ttr=np.log(p_cand[inner_tr]+1e-6).astype(np.float64)
    for lam in [1e-2,1e-1,1.0,10.0,100.0]:
        W=ridge_fit(Xtr,ttr,lam)
        L=Xte@W
        res['D_ridge_lam%g'%lam]=alpha(softmax(L.astype(np.float32)),p_cand[te])
    # --- E: ridge on features-only (no drafter logit) ---
    Xtr2=z[inner_tr].astype(np.float64); Xte2=z[te].astype(np.float64)
    for lam in [1e-2,1e-1,1.0,10.0]:
        W=ridge_fit(Xtr2,ttr,lam)
        res['E_ridge_feat_lam%g'%lam]=alpha(softmax((Xte2@W).astype(np.float32)),p_cand[te])
    res['_meta']={'test_req':int(test_req),'n_test':int(te.sum()),'n_train':int(inner_tr.sum()),
                  'support_ceiling':float(psum[te].mean()),
                  'today':alpha(q_today[te],p_cand[te])}
    folds[str(int(test_req))]=res
    log('fold req %d n=%d today=%.3f support=%.3f A=%.3f C20=%.3f D1=%.3f' % (
        test_req,te.sum(),res['_meta']['today'],res['_meta']['support_ceiling'],
        res['A_logit_temp'],res['C_knn_k20'],res['D_ridge_lam1']))

# aggregate weighted by fold size
keys=[k for k in folds[str(int(ureq[0]))] if not k.startswith('_')]
agg={}
for k in keys:
    num=sum(folds[r][k]*folds[r]['_meta']['n_test'] for r in folds)
    den=sum(folds[r]['_meta']['n_test'] for r in folds)
    agg[k]=num/den
meta={'today':sum(folds[r]['_meta']['today']*folds[r]['_meta']['n_test'] for r in folds)/sum(folds[r]['_meta']['n_test'] for r in folds),
      'support_ceiling':float(psum[valid].mean()),
      'mode_ceiling':float(p_cand[valid].max(1).mean()),
      'n_cycles':int(valid.sum()),'n_requests':len(ureq)}
out={'per_fold':folds,'aggregate':agg,'meta':meta,'labels':'MEASURED: all alpha values computed from dump q/p; DERIVED: weighted averages'}
json.dump(out,open(HERE+'/probe_cv_results.json','w'),indent=1)
log('aggregate: '+json.dumps(agg,indent=1))
log('meta: '+json.dumps(meta,indent=1))
