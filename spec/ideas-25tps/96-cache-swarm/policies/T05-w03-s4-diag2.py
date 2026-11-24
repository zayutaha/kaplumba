"""T05-w03-s4: compare tier-victim SETS of control vs +/-sign at same (L,t)."""
import sys, importlib.util
sys.path.insert(0, '/Users/zayaantaha/.kaplumba/dev/r96/score')
import score2t
R = '/Users/zayaantaha/.kaplumba/dev/r96/policies/'
def load_pol(n):
    sp = importlib.util.spec_from_file_location('p_'+n, R+n+'.py')
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
sc1, sc2 = score2t.load('sc1'), score2t.load('sc2')
train = {L: list(c) for L,c in sc1.items()}
names = ['T05-w03-s4-sw-ctrl','T05-w03-s4-sw-g12-p025-d','T05-w03-s4-sw-g12-p025-p',
         'T05-w03-s4-sw-g5-p050-d','T05-w03-s4-sw-g5-p050-p']
mods = {n: load_pol(n) for n in names}
P = {n: mods[n].Policy(40,30) for n in names}
for n in names: P[n].fit(train)
A = {n: {} for n in names}; B = {n: {} for n in names}
cuts = {L: score2t.cut_of(sc2[L]) for L in sc2}
cnt = {n:0 for n in names}; total=0; example=None
for t in range(max(len(c) for c in sc2.values())):
    for L in sorted(sc2):
        cyc = sc2[L]
        if t >= len(cyc): continue
        sel, dec, stats = cyc[t]; s=set(sel)
        for n in names:
            a,b,pol = A[n].setdefault(L,set()), B[n].setdefault(L,set()), P[n]
            b -= s; a |= s; pol.observe(L,t,sel,dec,stats)
            if len(a)>40:
                cands=sorted(a-s); k=min(len(a)-40,len(cands))
                for e in pol.arena_victims(L,t,cands,k):
                    a.discard(e)
                    if pol.tier_keep(L,t,e): b.add(e)
        if len(B[names[0]].get(L,set()))>30:
            cd = sorted(B[names[0]][L]); kd=len(cd)-30
            vs = {}
            for n in names:
                cp = sorted(B[n][L]); kp=len(cp)-30
                vs[n] = P[n].tier_victims(L,t,cp,kp)
                B[n][L] -= set(vs[n])
            total += 1
            for n in names[1:]:
                if set(vs[n]) != set(vs[names[0]]): cnt[n]+=1
            if example is None and len(vs[names[0]])>0 and set(vs[names[1]])!=set(vs[names[0]]):
                example=(L,t,vs[names[0]],vs[names[1]],vs[names[2]])
print('total tier_victims calls:', total)
for n in names[1:]:
    print(n, 'differs from ctrl in', cnt[n], 'calls (%.1f%%)' % (100*cnt[n]/total))
print('example (L,t,ctrl,d,p):', example)
