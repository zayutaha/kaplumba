# usage: PYTHONPATH=~/.kaplumba/scratch/r38 python3 a12_dups.py capN
# per needed non-resident expert (cycle,block,expert): spec bytes (issued after route(b-1)) / demand bytes; duplicate = S+D - full size.
import csv, collections, numpy as np, ptparse, sys
cap=sys.argv[1]; NTOK=1024
c=ptparse.load(cap+'/precise.bin', scores=False); cycs=sorted(c); NC=len(cycs)-2
RD=collections.defaultdict(list); RS=collections.defaultdict(list)
for r in csv.DictReader(open(cap+'/ssd.csv')):
    if r['kind']=='R':
        row=(int(r['t0_ns']),int(r['t1_ns']),int(r['bytes']),int(r['expert']),max(int(r['aux']),1))
        (RD if r['cls']=='D' else RS)[int(r['block'])].append(row)
for d in (RD,RS):
    for b in d: d[b].sort()
T0={b:np.array([x[0] for x in RS[b]]) for b in RS}; D0={b:np.array([x[0] for x in RD[b]]) for b in RD}
# expert size: median D bytes per expert in class3 (unpredicted) cases
full=[]; rec=[]
for cy in cycs[3:]:
    for b in range(2,46):
        v=c[cy].get(b)
        if not v or 'Ens' not in v: continue
        tr=v['Ens']; tn=c[cy].get(b+1,{}).get('Ens',tr+5e6); ts=c[cy].get(b-1,{}).get('Ens',tr-5e6)
        S=RS[b][np.searchsorted(T0[b],ts):np.searchsorted(T0[b],tr+3e6)]
        D=RD[b][np.searchsorted(D0[b],tr-1e5):np.searchsorted(D0[b],tn)]
        for e,k in v['E']:
            if k==0: continue
            s=[x for x in S if x[3]<=e<x[3]+x[4]]; d=[x for x in D if x[3]<=e<x[3]+x[4]]
            # grouped reads cover x[4] experts; apportion bytes evenly
            sb=sum(x[2]/x[4] for x in s); db=sum(x[2]/x[4] for x in d)
            rec.append((cy,b,e,k,sb,db,len(s),len(d),
                        max([x[1] for x in s],default=0)-tr, max([x[1] for x in d],default=0)-tr))
            if k==3 and not s and len(d)>0: full.append(db)
F=np.median(full); print('expert full size (median class3 demand-only bytes) %.0f  (p10 %.0f p90 %.0f) n=%d'%(F,*np.percentile(full,[10,90]),len(full)))
cl=collections.defaultdict(lambda:[0,0.0,0.0,0.0])
for cy,b,e,k,sb,db,ns,nd,_,_ in rec:
    key=(k,'S' if ns else '-','D' if nd else '-'); a=cl[key]; a[0]+=1; a[1]+=sb; a[2]+=db; a[3]+=max(0,sb+db-F)
print('class(1 src-ready,2 pred-late,3 unpred) S D: n  Sbytes Dbytes  dup(S+D-full) MB/token  [MB/cycle]')
for k,a in sorted(cl.items()):
    print(k,'n=%d S=%.2f D=%.2f dup=%.2f MB/tok (%.2f MB/cyc)'%(a[0],a[1]/1e6/NTOK,a[2]/1e6/NTOK,a[3]/1e6/NTOK,a[3]/1e6/NC))
tot=sum(a[3] for a in cl.values()); print('TOTAL dup %.2f MB/token'%(tot/1e6/NTOK))
# duplication test: for each case with S and D rows, ratio (S+D)/F
r=np.array([ (sb+db)/F for cy,b,e,k,sb,db,ns,nd,_,_ in rec if k==2 and ns and nd])
print('class2 S&D: (S+D)/F pcts 10/50/90/99', np.percentile(r,[10,50,90,99]), 'frac>1.25: %.3f'%(r>1.25).mean())
r1=np.array([ (sb)/F for cy,b,e,k,sb,db,ns,nd,_,_ in rec if k==2 and ns and not nd]); print('class2 S only S/F pcts', np.percentile(r1,[10,50,90]))
# ms: critical lateness: end of last read of that expert relative to route(b), by sub-class
for key,(ki,hs,hd) in {'2 never-started(D only)':(2,0,1),'2 inflight(S only)':(2,1,0),'2 both':(2,1,1),'3 unpredicted':(3,0,1)}.items():
    x=[ (max(rt1,rt2) ) for cy,b,e,k,sb,db,ns,nd,rt1,rt2 in rec if k==ki and bool(ns)==bool(hs) and bool(nd)==bool(hd)]
    print(key,'n=%d  ready-after-route ms p50/p90 %.2f/%.2f'%(len(x),*np.percentile(np.array(x)/1e6,[50,90])))
# ms/cycle counterfactual: wait(cy,b)=max ready-after-route over needed nonresident experts. Cap never-started class2 ('D only') at 0.25 ms.
bl=collections.defaultdict(list)
for cy,b,e,k,sb,db,ns,nd,rs,rd in rec: bl[(cy,b)].append((k,bool(ns),bool(nd),max(rs,rd)))
cur=0; cf=0; cf_all2=0
for (cy,b),L in bl.items():
    cur+=max(0,max(x[3] for x in L)); 
    cf+=max(0,max(0.25e6 if (x[0]==2 and not x[1] and x[2]) else x[3] for x in L))
    cf_all2+=max(0,max(0.25e6 if x[0]==2 else x[3] for x in L))   # every predicted-late as good as in-flight
print('sum over blocks of per-block max ready-after-route: now %.1f ms/cycle; if never-started became in-flight-like %.1f (saves %.1f); all class2 in-flight-like %.1f (saves %.1f)'%(cur/1e6/NC,cf/1e6/NC,(cur-cf)/1e6/NC,cf_all2/1e6/NC,(cur-cf_all2)/1e6/NC))
# was the never-started expert in the issued plan I (spec flag, list) of that cycle/block?
inI=collections.Counter()
for cy,b,e,k,sb,db,ns,nd,rs,rd in rec:
    if k!=2: continue
    sub='never' if (not ns and nd) else ('inflight' if ns and not nd else 'both' if ns and nd else 'none')
    pl=c[cy][b].get('I',[]); planned=any(e in lst for sp,lst in pl)
    inI[(sub,planned)]+=1
print('class2 sub-class x in-issued-plan:',dict(inI))
