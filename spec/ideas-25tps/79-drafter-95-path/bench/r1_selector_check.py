#!/usr/bin/env python3
"""Spec 79 R1: how much does the engine's selector/edge table change q?

Reads the dump only.  Compares stored selector q with a sampler-filtered softmax
over the SAME 16 raw drafter logits (temperature 0.7, top-p 0.8).  If the two
agree, training the raw head is equivalent to training the engine q; if not,
the selector/edge table is a train/eval q mismatch.
"""
import sys, os, struct, json
sys.path.insert(0,'/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages')
import numpy as np
DUMP=os.path.expanduser('~/.kaplumba/data/draft-proofreader'); DR=DUMP+'/draft_reference.bin'
DREC=1364; ND=(os.path.getsize(DR)-64)//DREC
cand=np.empty((ND,16),dtype=np.int64); lg=np.empty((ND,16),dtype=np.float32)
q=np.empty((ND,16),dtype=np.float32)
with open(DR,'rb') as g:
    g.read(64)
    for i in range(ND):
        rr=g.read(DREC)
        cand[i]=np.frombuffer(rr,dtype='<u4',count=16,offset=20)
        lg[i]=np.frombuffer(rr,dtype='<f4',count=16,offset=468)
        q[i]=np.frombuffer(rr,dtype='<f4',count=16,offset=916)
# p on candidates (need chunk)
CH=DUMP+'/chunk-00000.bin'; REC=25880
reqs=np.load(os.path.join(os.path.dirname(__file__),'idx_reqs.npy'))
poses=np.load(os.path.join(os.path.dirname(__file__),'idx_poses.npy'))
dreq=np.empty(ND,dtype=np.int64); dapos=np.empty(ND,dtype=np.int64)
with open(DR,'rb') as g:
    g.read(64)
    for i in range(ND): dreq[i],dapos[i],_=struct.unpack('<QQI',g.read(DREC)[:20])
key={(int(a),int(b)):i for i,(a,b) in enumerate(zip(reqs,poses))}
pc=np.zeros((ND,16),dtype=np.float32)
with open(CH,'rb') as f:
    f.read(64)
    for i in range(ND):
        j=key[(int(dreq[i]),int(dapos[i])+1)]
        f.seek(64+j*REC); rr=f.read(REC)
        ids=np.frombuffer(rr,dtype='<u4',count=32,offset=25624)
        pv=np.frombuffer(rr,dtype='<f4',count=32,offset=25752)
        mp={int(t):float(x) for t,x in zip(ids,pv)}
        for c in range(16): pc[i,c]=mp.get(int(cand[i,c]),0.)
valid=pc.sum(1)>1e-6

def alpha(qq,pp): return float(np.minimum(qq,pp).sum(1).mean())
def top_p_filter(logits, p=0.8):
    o=np.argsort(-logits,axis=1); so=logits[np.arange(logits.shape[0])[:,None],o]
    pr=np.exp(so-so.max(1,keepdims=True)); pr/=pr.sum(1,keepdims=True)
    keep=np.cumsum(pr,axis=1)<=p
    keep=np.maximum(keep.sum(1),1)
    out=np.zeros_like(logits)
    for i in range(logits.shape[0]): out[i,o[i,:keep[i]]]=logits[i,o[i,:keep[i]]]
    return out
def filt_soft(logits,T):
    l=top_p_filter(logits/T,0.8)
    m=l.max(1,keepdims=True); e=np.exp(l-m); e[e<1e-30]=0
    return e/e.sum(1,keepdims=True)

out={
 'alpha_today':alpha(q[valid],pc[valid]),
 'alpha_raw_T07_topp08':alpha(filt_soft(lg,0.7)[valid],pc[valid]),
 'alpha_raw_T07_notopp':alpha(filt_soft(lg,0.7)[valid],pc[valid]) if False else None,
 'agree_argmax_today_vs_raw':float((np.argmax(q,1)==np.argmax(lg,1)).mean()),
 'frac_argmax_q_is_cand0':float((np.argmax(q,1)==0).mean()),
 'frac_argmax_logit_is_cand0':float((np.argmax(lg,1)==0).mean()),
 'n_valid':int(valid.sum()),'n_cycles':ND
}
# plain softmax with T=0.7 no top-p
L=lg/0.7; m=L.max(1,keepdims=True); e=np.exp(L-m); qq=e/e.sum(1,keepdims=True)
out['alpha_raw_T07_notopp']=alpha(qq[valid],pc[valid])
out['labels']='MEASURED: alpha_today and alpha_raw_* computed from dump q/p; DERIVED: fractions and means'
print(json.dumps(out,indent=1))
json.dump(out,open(os.path.join(os.path.dirname(__file__),'r1_selector_check.json'),'w'),indent=1)
