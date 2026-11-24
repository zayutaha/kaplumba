"""Offline diagnostic for T05-w03-s4 (not a scored policy).
Loads traces via the official scorer's loader and counts, per (L,t) tier_victims
call, how many candidates are in the learned long-horizon tail.
"""
import sys, importlib.util
import numpy as np
sys.path.insert(0, '/Users/zayaantaha/.kaplumba/dev/r96/score')
import score2t

R = '/Users/zayaantaha/.kaplumba/dev/r96/policies/'

def load_pol(name):
    spec = importlib.util.spec_from_file_location('pol_'+name, R+name+'.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

sc1, sc2 = score2t.load('sc1'), score2t.load('sc2')
train = {L: list(c) for L, c in sc1.items()}

def diag(mod, S=40, T=30, test=None, cm=True):
    test = test or sc2
    P = mod.Policy(S, T); P.fit(train)
    A, B = {}, {}
    tailcounts, totcounts, kcounts, frac = [], [], [], []
    free = acc = 0
    cuts = {L: (score2t.cut_of(test[L]) if cm else 0) for L in test}
    Ls = sorted(test)
    for t in range(max(len(c) for c in test.values())):
        for L in Ls:
            cyc = test[L]
            if t >= len(cyc): continue
            sel, dec, stats = cyc[t]; s = set(sel)
            a, ti = A.setdefault(L, set()), B.setdefault(L, set())
            if dec and t >= cuts[L]:
                free += len(s & a) + len(s & ti); acc += len(s)
            ti -= s; a |= s
            P.observe(L, t, sel, dec, stats)
            if len(a) > S:
                cands = sorted(a - s); k = min(len(a)-S, len(cands))
                v = P.arena_victims(L, t, cands, k)
                for e in v:
                    a.discard(e)
                    if T and P.tier_keep(L, t, e): ti.add(e)
            if len(ti) > T:
                cands = sorted(ti); k = len(ti)-T
                ng = sum(1 for e in cands if P.gap.get((L,e)) is not None and P.gap[(L,e)] >= mod.G)
                tailcounts.append(ng); totcounts.append(len(cands)); kcounts.append(k)
                frac.append(ng/max(1,len(cands)))
                v = P.tier_victims(L, t, cands, k)
                ti -= set(v)
    return dict(calls=len(tailcounts), score=round(100.0*free/max(1,acc),2),
                tail_mean=round(float(np.mean(tailcounts)),2),
                tail_med=float(np.median(tailcounts)),
                tail_p90=float(np.percentile(tailcounts,90)),
                tail_max=int(np.max(tailcounts)),
                cand_mean=round(float(np.mean(totcounts)),2),
                frac_mean=round(float(np.mean(frac)),3),
                frac_p90=round(float(np.percentile(frac,90)),3),
                frac_zero=round(float(np.mean(np.array(tailcounts)==0)),3),
                frac_all=round(float(np.mean(np.array(tailcounts)==np.array(totcounts))),3))

for G in (5, 8, 12):
    mod = load_pol('T05-w03-s4-sw-g%d-p050-d' % G)
    print('G=%d' % G, diag(mod))

# verify sign-invariance of victim SETS at a representative variant
md = load_pol('T05-w03-s4-sw-g5-p050-d')
mp = load_pol('T05-w03-s4-sw-g5-p050-p')
for mod in (md, mp):
    mod.Policy  # noqa
# compare victim sets in lockstep
Pd, Pp = md.Policy(40,30), mp.Policy(40,30)
Pd.fit(train); Pp.fit(train)
A, B = {}, {}
diffcalls = totcalls = 0
free = acc = 0
cuts = {L: score2t.cut_of(sc2[L]) for L in sc2}
for t in range(max(len(c) for c in sc2.values())):
    for L in sorted(sc2):
        cyc = sc2[L]
        if t >= len(cyc): continue
        sel, dec, stats = cyc[t]; s = set(sel)
        ad, bd = A.setdefault((L,'d'),set()), B.setdefault((L,'d'),set())
        ap, bp = A.setdefault((L,'p'),set()), B.setdefault((L,'p'),set())
        for (a,b,ti,ta) in ((ad,bd,'d','d'),):
            pass
        # duplicate state
        pairs = [(ad,bd,Pd),(ap,bp,Pp)]
        for a,b,P in pairs:
            if dec and t >= cuts[L]:
                free += len(s & a) + len(s & b); acc += len(s)
            b -= s; a |= s
            P.observe(L,t,sel,dec,stats)
            if len(a) > 40:
                cands = sorted(a-s); k = min(len(a)-40,len(cands))
                v = P.arena_victims(L,t,cands,k)
                for e in v:
                    a.discard(e)
                    if P.tier_keep(L,t,e): b.add(e)
        if len(bd) > 30:
            cd, kd = sorted(bd), len(bd)-30
            cp, kp = sorted(bp), len(bp)-30
            vd = Pd.tier_victims(L,t,cd,kd); vp = Pp.tier_victims(L,t,cp,kp)
            totcalls += 1
            if set(vd) != set(vp): diffcalls += 1
            bd -= set(vd); bp -= set(vp)
print('sign-compare G5 P050: tier_victims calls=%d, victim-set differs=%d' % (totcalls, diffcalls))
