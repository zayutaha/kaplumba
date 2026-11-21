#!/usr/bin/env python3
"""Targeted noisy points at larger H: what accuracy/horizon reaches 16/19/22 tok/s."""
import json, time
import csim, r5, part2

data=csim.load(part2.TRACE);spans,_=csim.decode_spans(data['rb'])
reads=data['reads'];cyc=csim.assign_cycles(reads,spans,seq_idx=0);spec=[r[4] for r in reads]
occ=r5.build_pc_occ(reads,cyc);A=r5.build_arena_occ(data,spans)
part2.R=reads;part2.AR=A['routes'];S=part2.build_structs(reads,cyc,A)
ncycles=len(spans);tmf=158178
print('thresholds MB:', {t:round(r5.mb_for_tok(t),1) for t in (16,19,22)})
out={}
for H in [2,4,8,16,32]:
    for p,r in [(1.0,1.0),(0.88,0.88),(0.79,0.79),(0.76,0.31),(0.5,0.5)]:
        knpc={};knar={}
        for c in range(-1,ncycles):
            a,b=part2.noisy_known(S,c,H,p,r,11,ncycles)
            if a: knpc[c]=a
            if b: knar[c]=b
        fast=r5.horizon_pagecache(reads,r5.C_PC,cyc,occ,H,known=knpc)
        dp,sp=r5.phys_split(fast,reads,cyc,spec)
        mf,hf=part2.arena_fast(A,H,known=knar)
        j=dp*(mf/tmf)+sp
        out['%d_%.2f_%.2f'%(H,p,r)]=dict(H=H,p=p,r=r,joint=j,pc=dp+sp,tok=r5.tok(j),arena_miss=mf)
        print('H=%-3d p=%.2f r=%.2f joint %7.1f pc %7.1f tok %.2f' % (H,p,r,j,dp+sp,r5.tok(j)),flush=True)
json.dump(out,open('target_H.json','w'),indent=1)
print('DONE')
