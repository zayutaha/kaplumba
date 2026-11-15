import csv, collections, numpy as np, ptparse, sys
cap=sys.argv[1]
c=ptparse.load(cap+'/precise.bin', scores=False); cycs=sorted(c)
tstart=min(v['X']['ns'] for v in c[cycs[0]].values() if 'X' in v)
RD=collections.defaultdict(list); RS=collections.defaultdict(list)
tot=collections.Counter()
for r in csv.DictReader(open(cap+'/ssd.csv')):
    if r['kind']=='R' and int(r['t0_ns'])>=tstart:
        row=(int(r['t0_ns']),int(r['t1_ns']),int(r['bytes']),int(r['expert']),int(r['aux']))
        (RD if r['cls']=='D' else RS)[int(r['block'])].append(row); tot[r['cls']]+=int(r['bytes'])
print('decode-window bytes D %.1f GB S %.1f GB'%(tot['D']/1e9,tot['S']/1e9))
for d in (RD,RS):
    for b in d: d[b].sort()
D0={b:np.array([x[0] for x in RD[b]]) for b in RD}; S0={b:np.array([x[0] for x in RS[b]]) for b in RS}
att=collections.Counter(); un=collections.Counter(); rows=0
for b in range(1,47):
    Ts=[]
    for cy in cycs:
        v=c[cy].get(b)
        if v and 'Ens' in v: Ts.append((v['Ens'],cy))
    Ts.sort()
    for x in RD[b]:
        i=np.searchsorted([t for t,_ in Ts],x[0])-1
        if i<0: un['D_before']+=x[2]; continue
        cy=Ts[i][1]; v=c[cy][b]
        need={e for e,k in v['E'] if k>0}
        if any(x[3]<=e<x[3]+max(x[4],1) for e in need): att['D_needed']+=x[2]
        else: att['D_not_needed']+=x[2]
print(att, un)
import random
random.seed(1); shown=0; offs=[]; cls=collections.Counter()
for b in (5,20,30):
    Ts=sorted((c[cy][b]['Ens'],cy) for cy in cycs if b in c[cy] and 'Ens' in c[cy][b])
    tl=[t for t,_ in Ts]
    for x in RD[b]:
        i=np.searchsorted(tl,x[0])-1
        if i<0: continue
        cy=Ts[i][1]; v=c[cy][b]; need={e for e,k in v['E'] if k>0}
        if any(x[3]<=e<x[3]+max(x[4],1) for e in need): continue
        allx={e for e,k in v['E']}
        nxt=set(e for e,k in c[cycs[min(cycs.index(cy)+1,len(cycs)-1)]].get(b,{}).get('E',[]))
        rng=set(range(x[3],x[3]+max(x[4],1)))
        cls[( 'in_E_resident' if rng&allx else 'not_in_E', 'in_next_cycle_E' if rng&nxt else '-')]+=1
        offs.append((x[0]-Ts[i][0])/1e6)
        if shown<5: print('b',b,'cyc',cy,'off_ms %.2f'%((x[0]-Ts[i][0])/1e6),'grp',x[3],x[4],'bytes',x[2],'need',sorted(need)[:8]); shown+=1
print(cls); print('offset ms pcts',np.percentile(offs,[10,50,90]))
