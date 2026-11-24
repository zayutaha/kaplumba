"""Inspect score arrays at first differing tier_victims call."""
import sys, importlib.util
import numpy as np
sys.path.insert(0, '/Users/zayaantaha/.kaplumba/dev/r96/score')
import score2t
R='/Users/zayaantaha/.kaplumba/dev/r96/policies/'
def lp(n):
    sp=importlib.util.spec_from_file_location('q_'+n,R+n+'.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
sc1,sc2=score2t.load('sc1'),score2t.load('sc2')
train={L:list(c) for L,c in sc1.items()}
names=['T05-w03-s4-sw-ctrl','T05-w03-s4-sw-g12-p025-d','T05-w03-s4-sw-g12-p025-p']
mods={n:lp(n) for n in names}; P={n:mods[n].Policy(40,30) for n in names}
for n in names: P[n].fit(train)
A={n:{} for n in names}; B={n:{} for n in names}
cuts={L:score2t.cut_of(sc2[L]) for L in sc2}
for t in range(5):
    for L in sorted(sc2):
        cyc=sc2[L]
        if t>=len(cyc): continue
        sel,dec,stats=cyc[t]; s=set(sel)
        for n in names:
            a,b,pol=A[n].setdefault(L,set()),B[n].setdefault(L,set()),P[n]
            b-=s; a|=s; pol.observe(L,t,sel,dec,stats)
            if len(a)>40:
                cands=sorted(a-s); k=min(len(a)-40,len(cands))
                for e in pol.arena_victims(L,t,cands,k):
                    a.discard(e)
                    if pol.tier_keep(L,t,e): b.add(e)
        if len(B[names[0]].get(L,set()))>30:
            for n in names:
                pol=P[n]; cands=sorted(B[n][L]); k=len(cands)-30
                a=np.asarray(cands,dtype=np.int32); x=pol.cur.get(L)
                score=np.zeros(len(cands),dtype=np.float64)
                if mods[n].W_KNN and x is not None and len(x) and L in pol.S:
                    S0,N,ss=pol.S[L],pol.N[L],pol.SS[L]
                    y=np.zeros(512,dtype=np.float32); y[x]=1.0
                    ov=S0@y; sim=ov/np.maximum(ss+len(x)-ov,1.0)
                    top=np.argsort(-sim)[:min(mods[n].K,len(sim))]
                    d=(sim[top]**mods[n].POW)@N[top][:,a]
                    score+=mods[n].W_KNN*mods[n].ranks(d)
                print(n,'L',L,'t',t,'k',k,'n',len(cands))
                print('  gaps tail>=12:',[(e,pol.gap.get((L,e))) for e in cands if pol.gap.get((L,e)) is not None and pol.gap[(L,e)]>=12][:12])
                print('  score[:12]',np.round(score[:12],3))
                if mods[n].PEN:
                    for i,e in enumerate(cands):
                        ge=pol.gap.get((L,e))
                        if ge is not None and ge>=mods[n].G: score[i]+=mods[n].SIGN*mods[n].PEN
                order=sorted(range(len(cands)),key=lambda i:(float(score[i]),-pol.tl.get((L,cands[i]),0)))
                print('  victims',[cands[i] for i in order[:min(k,10)]])
            sys.exit()
