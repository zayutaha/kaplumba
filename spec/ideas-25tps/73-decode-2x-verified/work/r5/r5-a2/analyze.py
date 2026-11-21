#!/usr/bin/env python3
import json,sys
D=json.load(open('/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2/part2.json'))
P=json.load(open('/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/r5/r5-a2/part1.json'))
g=D['grid']; R=D['results']['H2']
print('=== H2 joint tok/s grid (rows=p, cols=r) ===')
print('p\\r  '+' '.join('%6.1f'%r for r in g))
for p in g:
    print('%3.1f '%p+' '.join('%6.2f'%R['%.1f_%.1f'%(p,r)]['tok_j'] for r in g))
print('\n=== H2 joint MB/cycle grid ===')
print('p\\r  '+' '.join('%7.1f'%r for r in g))
for p in g:
    print('%3.1f '%p+' '.join('%7.1f'%R['%.1f_%.1f'%(p,r)]['joint_med'] for r in g))

BASE=739.528
# gain retention vs perfect, H2
perfect=R['1.0_1.0']['joint_med']
gain_perfect=BASE-perfect
print('\nH2 perfect joint MB %.2f, gain %.2f'%(perfect,gain_perfect))
print('=== retention (fraction of H2 perfect gain) diagonal p=r ===')
for p in g:
    j=R['%.1f_%.1f'%(p,p)]['joint_med']
    print('p=r=%.1f joint %7.2f  retention %.3f  tok %.2f'%(p,j,(BASE-j)/gain_perfect,R['%.1f_%.1f'%(p,p)]['tok_j']))

# Part1 perfect gains by H
print('\n=== Part1 joint MB / tok and gain ===')
for row in P['rows']:
    j=row['full_joint']
    print('H=%-4s joint %7.2f tok %5.2f gain %6.2f share %.3f arena_ratio %.3f'%(
        row['H'],j,2.4295*1000/(j/4.25+25.3),BASE-j,(BASE-j)/(BASE-361.669),row['ratio']))

# required p=r via retention model: joint(H,p)=BASE-ret(p)*gain_perfect(H)
ret={p:(BASE-R['%.1f_%.1f'%(p,p)]['joint_med'])/gain_perfect for p in g}
def tok(mb): return 2.4295*1000/(mb/4.25+25.3)
print('\n=== accuracy needed (p=r) via H2 retention model, by H ===')
targets=[16,19,22]
reqret_all={}
for t in targets:
    mb_need=((2.4295*1000/t)-25.3)*4.25
    reqret_all[t]=mb_need
for row in P['rows']:
    H=row['H']
    if H in ('0',): continue
    gp=BASE-row['full_joint']
    need={}
    for t in targets:
        reqret=(BASE-reqret_all[t])/gp if gp>0 else 99
        cand=[p for p in g if ret[p]>=reqret]
        need[t]=min(cand) if cand else None
    print('H=%-4s need p=r for 16:%s 19:%s 22:%s (reqret %.2f %.2f %.2f)'%(
        H,need[16],need[19],need[22],
        *[((BASE-reqret_all[t])/gp if gp>0 else 99) for t in targets]))
