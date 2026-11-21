#!/usr/bin/env python3
"""Policy agreement in a mid-trace window (claims 50000-60000)."""
import csim, collections, math
ev, sp, st, meta = csim.load()
owner={}; lru={p:[] for p in meta['pools']}; pot={}; leased=collections.Counter(); lastload={}
epoch=0; phase='prefill'; gen={}; cnt=0
agree=collections.Counter(); nreal=0; examples=[]
WIN0, WIN1 = 50000, 60000
def vote(key):
    if phase!='decode': return
    now=epoch/csim.HALF_LIFE; p=pot.get(key,-math.inf)
    pot[key]=now if p==-math.inf else math.log2(2.0**(p-now)+1.0)+now
def touch(pool,slot):
    lastload[(pool,slot)]=epoch
    try: lru[pool].remove(slot)
    except ValueError: pass
    lru[pool].append(slot)
    k=owner.get((pool,slot))
    if k: vote((pool,)+k)
for e in ev:
    if e[0]=='rb': epoch=e[1]; phase=e[4]
    elif e[0]=='lacq': leased[(e[1],e[2])]+=1
    elif e[0]=='lrel': leased[(e[1],e[2])]-=1
    elif e[0]=='hit': touch(e[3],e[5])
    elif e[0]=='miss':
        r,b,p,s,evb,eve=e[1],e[2],e[3],e[5],e[6],e[7]
        cands=[x for x in lru[p] if leased.get((p,x),0)==0 and lastload.get((p,x))!=epoch]
        if WIN0<=cnt<WIN1 and evb!=csim.SENTINEL and cands:
            nreal+=1
            pos={x:i for i,x in enumerate(lru[p])}
            preds={
              'lrfu': min(cands,key=lambda x:(pot.get((p,)+owner[(p,x)],-math.inf),pos[x])),
              'lru': min(cands,key=lambda x:pos[x]),
              'minslot': min(cands),
              'oldestgen': min(cands,key=lambda x:gen.get((p,x),0)),
              'minpotstric': min(cands,key=lambda x:pot.get((p,)+owner[(p,x)],-math.inf)),
            }
            for nm,pr in preds.items():
                if owner.get((p,pr))==(evb,eve): agree[nm]+=1
            if len(examples)<6:
                ap=owner.get((p,preds['lrfu']))
                examples.append((cnt,phase,p,s,(evb,eve),'predLRFU',ap,
                                 'pot_pred',pot.get((p,)+ap) if ap else None,
                                 'pot_act',pot.get((p,evb,eve)), 'ncand',len(cands)))
        old=owner.pop((p,s),None)
        if old: lru[p].remove(s) if s in lru[p] else None
        owner[(p,s)]=(b,e[4]); cnt+=1; gen[(p,s)]=cnt
        vote((p,b,e[4])); lastload[(p,s)]=epoch
        lru[p].append(s)
        if cnt>WIN1: break
print('nreal',nreal)
for nm in ['lrfu','lru','minslot','oldestgen','minpotstric']:
    print(f'  {nm:12s} {agree[nm]/max(1,nreal):.4f}')
for ex in examples: print(' ',ex)
