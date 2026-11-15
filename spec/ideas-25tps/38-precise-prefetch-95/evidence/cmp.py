import sys, numpy as np
sys.argv=['x','cap4','1']
exec(open('bake.py').read().split("def evalrank")[0])
# engine's own plan from I records: need I lists -> reload with parser
cI={cy:{b:v.get('I',[]) for b,v in c[cy].items()} for cy in cycs}
sub=[r for r in recs if r['ci']>=H]; ncyc=len({r['ci'] for r in sub}); totT=sum(len(r['T']) for r in sub)
tp=pred=0; byrank=collections.Counter(); tot_rank=collections.Counter()
for r in sub:
    cy=cycs[r['ci']]; lst=[]
    for spec,l in cI[cy].get(r['b'],[]):
        if spec: lst=l; break
    pred+=len(lst); tp+=len(r['T'].intersection(lst))
    for i,e in enumerate(lst):
        tot_rank[min(i,15)]+=1; byrank[min(i,15)]+= e in r['T']
print('engine I: issued/cyc %.0f precision %.3f recall %.3f'%(pred/ncyc,tp/pred,tp/totT))
print('precision by plan position',[round(byrank[i]/max(tot_rank[i],1),2) for i in range(16)])
print('count by position',[tot_rank[i] for i in range(16)])
