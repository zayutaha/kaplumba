#!/usr/bin/env python3
"""Spec 79 R4: tok/s ledger and implied effective alpha from published tau."""
import json, os
HERE=os.path.dirname(__file__)
def tau(a, K):
    if isinstance(a,(int,float)): a=[a]*8
    s=1.0; prod=1.0
    for j in range(K-1):
        prod*=a[j]; s+=prod
    return s
def toks(a,K):
    return tau(a,K)*1000/((222+196*K)/4.25+25.3)
def implied_alpha(t, k):
    """constant-alpha chain with k proposal rows (tau=(1-a^k)/(1-a)); bisection"""
    lo,hi=0.0,0.999999
    for _ in range(200):
        mid=(lo+hi)/2
        v=(1-mid**(k+1))/(1-mid) if mid<1 else k+1
        if v<t: lo=mid
        else: hi=mid
    return (lo+hi)/2

out={}
scenarios={
 'today (spec78 alpha1-4)': [0.7132,0.6433,0.6972,0.7760],
 'plan expected low':       [0.82,0.79,0.79,0.81],
 'plan expected mid':       [0.86,0.83,0.83,0.85],
 'plan expected high':      [0.90,0.88,0.88,0.89],
 'support ceiling (spec78)':[0.9599,0.9128,0.9340,0.9384],
 'constant 0.95':           [0.95]*8,
 'constant 0.96':           [0.96]*8,
}
for name,a in scenarios.items():
    bestK=max(range(2,min(9,len(a)+2)), key=lambda K: toks(a,K))
    out[name]={'tau_K%d'%bestK:round(tau(a,bestK),4),'best_K':bestK,
               'tok_s':round(toks(a,bestK),3),
               'tok_s_K5':round(toks(a,5),3) if len(a)>=4 else None}
# published chat tau -> implied constant alpha (k=16 proposals for DFlash/EAGLE)
pub={'EAGLE3 V13B MTbench T=1 tau=5.42':(5.42,16),
     'EAGLE3 L31-8B MTbench T=1 tau=4.24':(4.24,16),
     'DFlash Q3-8B MTbench T=1 tau=3.80':(3.80,16),
     'DFlash Q3-8B MTbench T=0 tau=4.24':(4.24,16),
     'DFlash Q3-8B MTbench 5-L tau=3.37':(3.37,8),
     'our dump today tau1':(1.7132,1)}
out['published_implied_alpha']={k:round(implied_alpha(*v),4) for k,v in pub.items()}
out['labels']='DERIVED: tok/s from shipped ledger; implied alpha solves tau=(1-a^(k+1))/(1-a) for a constant-alpha chain (caveat: tree/block drafts, not a chain)'
print(json.dumps(out,indent=1))
json.dump(out,open(HERE+'/ledger_results.json','w'),indent=1)
