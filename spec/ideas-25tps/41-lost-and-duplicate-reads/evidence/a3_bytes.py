# usage: PYTHONPATH=~/.kaplumba/scratch/r38 python3 a3_bytes.py capN   (h3: unattributed demand bytes)
import csv, collections, numpy as np, ptparse, sys
cap=sys.argv[1]; NTOK=1024
c=ptparse.load(cap+'/precise.bin', scores=False); cycs=sorted(c)
# cycle windows per block: [Ens(cy,b), Ens(cy,b+1)) ; layer 1.. ; last block ends at next cycle's first route
Ens={(cy,b):v['Ens'] for cy in cycs for b,v in c[cy].items() if 'Ens' in v}
cstart={cy:min(v['Ens'] for v in c[cy].values() if 'Ens' in v) for cy in cycs}
cend={cy:max(v['Ens'] for v in c[cy].values() if 'Ens' in v) for cy in cycs}
tot=collections.Counter(); cnt=collections.Counter(); tstart=cstart[cycs[0]]
bl={}  # per block sorted list of (Ens,cy)
for b in range(0,48): bl[b]=sorted((Ens[(cy,b)],cy) for cy in cycs if (cy,b) in Ens)
tls={b:[t for t,_ in bl[b]] for b in bl}
for r in csv.DictReader(open(cap+'/ssd.csv')):
    if r['kind']!='R' or r['cls']!='D': continue
    t=int(r['t0_ns']); b=int(r['block']); by=int(r['bytes']); e=int(r['expert']); n=max(int(r['aux']),1)
    if t<tstart: tot['prefill_before_cycle1']+=by; continue
    i=np.searchsorted(tls[b],t)-1
    cy=bl[b][i][1] if i>=0 else None
    # inside a decode cycle? time within [cstart,cend+gap]
    if t>cend[cycs[-1]]+5e8: tot['after_last']+=by; continue
    if cy is None or t>cend[cy]+3e8:  # >300ms after the cycle's last route: not in a decode step
        tot['gap_(prefill/other)']+=by; continue
    need={x for x,k in c[cy][b]['E'] if k>0}
    if any(e<=x<e+n for x in need): tot['needed']+=by
    else: tot['NOT_needed_in_cycle']+=by; cnt['nn_reads']+=1
for k,v in tot.items(): print('%-26s %8.1f GB  %7.1f MB/token'%(k,v/1e9,v/1e6/NTOK))
print(cnt)
