"""Simple-rule predictors on held-out half: issue nonresident experts with max-over-active-rows softmax prob >= th (optionally cap K). depth from P."""
import sys, numpy as np
exec(open('bake.py').read().split("def evalrank")[0])
sub=[r for r in recs if r['ci']>=H]; ncyc=len({r['ci'] for r in sub}); totT=sum(len(r['T']) for r in sub)
print('depth',depth,'records',len(sub),'|T|/cyc %.1f'%(totT/ncyc))
for temp in (1.0,):
  for th in (0.0005,0.001,0.002,0.004,0.008,0.012):
    for K in (8,16):
        tp=pred=0
        for r in sub:
            s=np.where(r['pres'],-1,r['pr'].max(0)); idx=np.argsort(-s)[:K]; idx=[e for e in idx if s[e]>=th]
            pred+=len(idx); tp+=len(r['T'].intersection(idx))
        print(' th %.2f K=%2d issued/cyc %5.0f precision %.3f recall %.3f MB/tok %.0f'%(th,K,pred/ncyc,tp/max(pred,1),tp/totT,pred/ncyc*EXB/TPC))
