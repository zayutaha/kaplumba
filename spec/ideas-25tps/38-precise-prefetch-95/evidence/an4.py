import csv, collections, numpy as np, ptparse, sys
cap=sys.argv[1]
c=ptparse.load(cap+'/precise.bin', scores=False); cycs=sorted(c)
RD=collections.defaultdict(list); RS=collections.defaultdict(list)
for r in csv.DictReader(open(cap+'/ssd.csv')):
    if r['kind']=='R':
        row=(int(r['t0_ns']),int(r['t1_ns']),int(r['bytes']),int(r['expert']),int(r['aux']))
        (RD if r['cls']=='D' else RS)[int(r['block'])].append(row)
for d in (RD,RS):
    for b in d: d[b].sort()
T0={b:np.array([x[0] for x in RS[b]]) for b in RS}; D0={b:np.array([x[0] for x in RD[b]]) for b in RD}
cnt=collections.Counter(); late_after=[]; byt=collections.Counter()
for cy in cycs:
    for b in range(2,46):
        v=c[cy].get(b)
        if not v or 'Ens' not in v: continue
        tr=v['Ens']; tn=c[cy].get(b+1,{}).get('Ens',tr+5e6)
        ts=c[cy].get(b-1,{}).get('Ens',tr-5e6)
        S=[x for x in RS[b][np.searchsorted(T0[b],ts):np.searchsorted(T0[b],tr+3e6)]]   # spec reads issued after previous layer's route
        D=[x for x in RD[b][np.searchsorted(D0[b],tr-1e5):np.searchsorted(D0[b],tn)]]
        for e,k in v['E']:
            if k==0: continue
            s=[x for x in S if x[3]<=e<x[3]+max(x[4],1)]; d=[x for x in D if x[3]<=e<x[3]+max(x[4],1)]
            cnt[(k,bool(s),bool(d))]+=1
            if k==2 and s and d:
                byt['s']+=sum(x[2] for x in s); byt['d']+=sum(x[2] for x in d)
for k,v in sorted(cnt.items()): print('class %d spec_row=%s demand_row=%s: %d'%(k[0],k[1],k[2],v))
print(byt)
