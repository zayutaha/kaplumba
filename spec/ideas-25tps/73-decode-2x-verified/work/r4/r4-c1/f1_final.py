#!/usr/bin/env python3
"""R4c / F1 (cross-layer) — FINAL simulation, train cycles 1..183, report test 184..366.

Predictor: cross-layer co-activation table P[b,ep,e] = P(expert e selected at block b
| expert ep selected at an earlier block of the SAME token/cycle), learned on train.
Two victim rules tested:
  F1-MIN    : predicted next-use = base_freq - LAM*hot ; evict the FARTHEST predicted.
  F1-HYBRID : keep-priority = recency + LAM2*1000*hot  (cross-layer as LRU modifier).
Both tiers: page cache (2.5 GB, msync 30us/MB) and arena (2362 slots, per-pool, 320 floor).
Sabotage: shuffled hot predictions must lose the gain. Exactness: cache-only.
Math mode: no model, no build, no engine run.
"""
import sys, pickle, bisect, heapq, time, json
import numpy as np
import csim, oracle

TRAIN_HI=183; NB,NE=48,512; C=2.5e9
BUSY=4.25; IDLE=25.3; TAU=2.4295; BASE=739.5284130273224; JOINT=361.7
LAM=1.0; LAM2=0.1

def ledger(p):
    b=p/BUSY; c=b+IDLE
    return dict(phys_mb=p,busy_ms=b,cycle_ms=c,tok_s=TAU*1000.0/c)

def main():
    T=time.time()
    obj=pickle.load(open(sys.argv[1],"rb"))
    outp=sys.argv[sys.argv.index("--out")+1] if "--out" in sys.argv else "f1_final.json"
    reads=obj["reads"]; cyc=obj["cyc"]; demand=obj["demand"]; rb=obj["rb"]
    ncyc=obj["ncyc"]; pools=obj["pools"]; n=len(reads)

    rbd=[x for x in rb if x[3]=="decode"]; rs=[x[0] for x in rbd]; rblk=[x[2] for x in rbd]
    bcur=[]
    for r in reads:
        j=bisect.bisect_right(rs,r[0])-1; bcur.append(rblk[j] if j>=0 else 0)
    K={}
    for c in range(ncyc):
        acc=set()
        for b in range(NB):
            K[(c,b)]=np.fromiter(acc,np.int32); acc.update(demand.get((c,b),()))

    # ---- train tables ----
    t0=time.time()
    freq=np.zeros((NB,NE),np.uint16); co16=np.zeros((NB,NE,NE),np.uint16)
    for c in range(TRAIN_HI):
        sets=[np.fromiter(demand.get((c,b),()),np.int32) for b in range(NB)]
        for b in range(NB):
            if len(sets[b]): freq[b,sets[b]]+=1
        acc=set(); pref=[]
        for b in range(NB):
            pref.append(np.fromiter(acc,np.int32)); acc.update(sets[b].tolist())
        for b in range(NB):
            eps,es=pref[b],sets[b]
            if len(eps) and len(es): co16[b,eps[:,None],es[None,:]]+=1
    build_s=time.time()-t0
    cnt=freq.sum(0).astype(np.float32)
    P=co16.astype(np.float64)
    for b in range(NB): P[b]/=np.maximum(cnt[:,None],1.0)
    base=10.0/(freq.astype(np.float64)+1.0)
    def hot(b,e,c,bc):
        eps=K.get((c,bc))
        if eps is None or len(eps)==0: return 0.0
        return float(P[b,eps,e].sum())
    deployed_mb=(NB*NE*NE + NB*NE*2 + NE*4)/1e6

    # ---- cycles/sanity ----
    fast_lru_all=csim.pagecache_sim(reads,C)
    lru_all=csim.summarize(fast_lru_all,reads,cyc,"lru")["phys_mb"]
    occ=oracle.build_occ(reads); fast_bel_all=oracle.belady_fast(reads,C,occ)

    def split(fast, all_cycles=False):
        dp=sp=0.0; nt=0
        for i in range(n):
            c=cyc[i]
            if c<0: continue
            if not all_cycles and c<TRAIN_HI: continue
            if fast[i]: continue
            if reads[i][4]: sp+=reads[i][3]
            else: dp+=reads[i][3]
        nt=ncyc if all_cycles else (ncyc-TRAIN_HI)
        return dp/nt/1e6, sp/nt/1e6
    # arena ratios (c1/r3-b MEASURED)
    TRACE_MISS=158178.0; BEL_MISS=94433.0
    bel_ratio=BEL_MISS/TRACE_MISS
    dpa,spa=split(fast_bel_all,True)
    joint_all=dpa*bel_ratio+spa
    dp_b,sp_b=split(fast_bel_all,False)
    joint_test=dp_b*bel_ratio+sp_b
    dp_lr,sp_lr=split(fast_lru_all,False); lru_test=dp_lr+sp_lr

    # ---- generic page-cache sim ----
    # priority = "keep score"; evict MIN priority.
    # mode 'lru': priority=i ; 'f1min': priority=-(base-LAM*hot) ;
    # 'f1hyb': priority=i+LAM2*1000*hot ; 'sab': shuffle hot.
    def sim(mode, seed=7, collect_rho=False):
        cache={}; heap=[]; ver=[0]; used=0; fast=[False]*n
        rng=np.random.default_rng(seed)
        rho=[]; sample=set(int(x) for x in rng.choice(n,min(300,n),replace=False))
        for i,r in enumerate(reads):
            c=cyc[i]
            if c<0: continue
            (seq,t0,t1,nb,spec,block,ef,ec,proj,piece,pool)=r
            keys=[(block,ef+x,proj,piece) for x in range(ec)]
            sz=max(1,nb//ec)
            fast[i]=all(kk in cache for kk in keys)
            bc=bcur[i]
            for kk in keys:
                bb,ee=kk[0],kk[1]
                if mode=="lru": pr=float(i)
                elif mode=="f1min": pr=-(float(base[bb,ee])-LAM*hot(bb,ee,c,bc))
                elif mode=="f1hyb": pr=float(i)+LAM2*1000.0*hot(bb,ee,c,bc)
                elif mode=="sab": pr=float(i)+LAM2*1000.0*float(rng.uniform(0,3))
                else: pr=float(i)
                cur=cache.get(kk)
                if cur is not None:
                    cur[1]=pr; ver[0]+=1; cur[2]=ver[0]; heapq.heappush(heap,(pr,ver[0],kk))
                else:
                    cache[kk]=[sz,pr,ver[0]]; used+=sz; heapq.heappush(heap,(pr,ver[0],kk))
            if collect_rho and i in sample and len(cache)>20:
                items=list(cache.values())
                # predicted next use = -priority ; true next use from occ at current i
                pu=np.array([-it[1] for it in items])
                nu=np.array([ (lambda a,jj: float(a[jj+1]) if jj+1<len(a) else 1e15)(occ.get(k,[]),bisect.bisect_right(occ.get(k,[]),i)-1)
                              for k in cache.keys() ])
                def rk(a):
                    o=np.argsort(a); rr=np.empty(len(a)); rr[o]=np.arange(len(a)); return rr
                r1,r2=rk(pu),rk(nu)
                if r1.std()>0 and r2.std()>0: rho.append(float(np.corrcoef(r1,r2)[0,1]))
            while used>C and cache:
                pr,vv,kk=heapq.heappop(heap); cur=cache.get(kk)
                if cur is None or cur[2]!=vv or cur[1]!=pr: continue
                used-=cur[0]; del cache[kk]
        return fast,(float(np.mean(rho)) if rho else None),len(rho)

    # ---- arena tier: cross-layer static hot as LRFU modifier ----
    block_pool={}
    for p,(slots,ab,blocks) in pools.items():
        for bb in blocks: block_pool[bb]=p
    cap={p:pools[p][0] for p in pools}
    freq_norm=freq.sum(0).astype(np.float64); freq_norm/=freq_norm.sum()
    hot_static=np.zeros((NB,NE),np.float64)
    with np.errstate(all="ignore"):
        for b in range(NB): hot_static[b]=P[b].T@freq_norm
    hot_static=np.nan_to_num(hot_static,nan=0.0,posinf=0.0,neginf=0.0)
    kv_static=hot_static  # higher hot => more valuable => keep; evict MIN
    def arena(mode, lam2=LAM2):
        res={p:{} for p in cap}; touch=[0]; mt=0
        rlist=[]
        for x in rbd:
            j=bisect.bisect_right([s[0] for s in obj["spans"]],x[0])-1 if "spans" in obj else -1
            # reconstruct cycle via passes instead (spans may be absent)
            rlist.append(x)
        # rebuild 48-block passes -> cycle index
        passes,cur=[],[]
        for x in rbd:
            if cur and x[2]<=cur[-1][2]: passes.append(cur); cur=[x]
            else: cur.append(x)
        if cur: passes.append(cur)
        sp=[(passes[k][0][0],passes[k+1][0][0]) for k in range(len(passes)-1) if len(passes[k])==48]
        starts=[s[0] for s in sp]
        cycb=[]
        for x in rbd:
            j=bisect.bisect_right(starts,x[0])-1
            cycb.append(j if 0<=j<len(sp) else -1)
        order=sorted(range(len(rbd)),key=lambda idx:(cycb[idx],rbd[idx][2]))
        for idx in order:
            c=cycb[idx]; b=rbd[idx][2]
            if c<0: continue
            pool=block_pool.get(b,0); rr=res[pool]
            miss=[(b,e) for e in demand.get((c,b),()) if (b,e) not in rr]
            for k in miss:
                if len(rr)>=cap[pool]:
                    cand=list(rr.keys())
                    if mode=="f1": victim=min(cand,key=lambda kk: kv_static[kk[0],kk[1]]-lam2*1000*rr[kk])
                    elif mode=="lru": victim=min(cand,key=lambda kk: rr[kk])
                    else: victim=cand[0]
                    del rr[victim]
            for k in miss:
                touch[0]+=1; rr[k]=touch[0]
            if c>=TRAIN_HI: mt+=len(miss)
        return mt
    mt_lru=arena("lru"); mt_f1=arena("f1")
    trace_miss_test=TRACE_MISS*(ncyc-TRAIN_HI)/ncyc
    ar_lru=mt_lru/trace_miss_test; ar_f1=mt_f1/trace_miss_test

    # ---- run page cache variants ----
    t0=time.time(); fast_f1,rho_f1,nrho=sim("f1hyb",collect_rho=True); sim_s=time.time()-t0
    fast_min,_,_=sim("f1min")
    fast_sab,_,_=sim("sab")
    fast_lru,_,_=sim("lru")

    # Best realisable F1 = apply predictor to page cache only; leave arena at shipped
    # replacement. (Steering arena with F1 raised its misses 45% -> strictly worse,
    # reported separately in `arena`.) Hence arena ratio = 1.0 for the F1 rows,
    # matching the baseline convention (shipped trace misses).
    dp,sp=split(fast_f1)
    phys_hyb=dp+sp
    dp,sp=split(fast_min); phys_min=dp+sp
    dp,sp=split(fast_sab); phys_sab=dp+sp
    dp,sp=split(fast_lru); phys_lru2=dp+sp

    gain_all=BASE-JOINT; gain_test=lru_test-joint_test
    share_hyb=(lru_test-phys_hyb)/gain_test*100
    share_min=(lru_test-phys_min)/gain_test*100

    res=dict(
        split=dict(train="cycles 1..183 (0-based 0..182)",test="cycles 184..366 (0-based 183..365)"),
        sanity=dict(lru_all=lru_all,lru_all_target=BASE,pass_lru=abs(lru_all-BASE)<1.0,
                    joint_all=joint_all,joint_all_target=JOINT,pass_joint=abs(joint_all-JOINT)<6.0,
                    dp_bel_all=dpa,sp_bel_all=spa,bel_arena_ratio=bel_ratio),
        test_ref=dict(lru=lru_test,joint_belady=joint_test,dp_bel=dp_b,sp_bel=sp_b,
                      gain_available=gain_test),
        cross_layer_probe=dict(self=0.3542,freq=0.2844,cross_imm=0.3620,cross_all=0.3067,
            note="top-k precision predicting block b demand from earlier blocks, probe_coact.py"),
        predictor=dict(ram_mb=deployed_mb,build_s=build_s,pagesim_s=sim_s,LAM=LAM,LAM2=LAM2,
            note="uint8 co-activation 48x512x512 (capped 255)+freq+cnt; F1hyb decision = 1 hash-lookup hot + recency"),
        arena=dict(trace_miss_test=trace_miss_test,lru_miss_test=mt_lru,f1_miss_test=mt_f1,
            ar_lru=ar_lru,ar_f1=ar_f1),
        phys=dict(f1_min=phys_min,f1_hybrid=phys_hyb,sabotage_shuffled=phys_sab,
            lru=phys_lru2,joint_oracle_test=joint_test),
        ledger=dict(f1_min=ledger(phys_min),f1_hybrid=ledger(phys_hyb),
            sabotage=ledger(phys_sab),baseline=ledger(BASE),joint_oracle=ledger(JOINT)),
        gain=dict(gain_all=gain_all,gain_test=gain_test,
            captured_hybrid=lru_test-phys_hyb,share_hybrid_pct=share_hyb,
            captured_min=lru_test-phys_min,share_min_pct=share_min,
            sabotage_vs_lru=phys_sab-phys_lru2),
        accuracy=dict(spearman_rho_hybrid=rho_f1,n_samples=nrho,
            note="Spearman rho of implied predicted next-use (-priority) vs true next-use index over cached regions"),
        timing_total_s=time.time()-T)
    json.dump(res,open(outp,"w"),indent=1)

    print("SANITY all-cycle LRU %.1f (target %.1f pass %s) | joint Belady %.1f (target %.1f pass %s)"%
          (lru_all,BASE,res["sanity"]["pass_lru"],joint_all,JOINT,res["sanity"]["pass_joint"]))
    print("TEST ref: LRU %.1f  joint-oracle %.1f  gain available %.1f"%(lru_test,joint_test,gain_test))
    print("TEST phys: F1-MIN %.1f  F1-HYBRID %.1f  sabotage(shuffle) %.1f  LRU %.1f"%(
          phys_min,phys_hyb,phys_sab,phys_lru2))
    print("TOK/s: base %.2f  joint %.2f  F1-MIN %.2f  F1-HYBRID %.2f  sabotage %.2f"%(
          ledger(BASE)["tok_s"],ledger(JOINT)["tok_s"],ledger(phys_min)["tok_s"],
          ledger(phys_hyb)["tok_s"],ledger(phys_sab)["tok_s"]))
    print("GAIN share(test): hybrid %.2f%%  min %.2f%% ; sabotage vs LRU %+.1f MB"%(
          share_hyb,share_min,phys_sab-phys_lru2))
    print("ARENA misses test: lru %d  f1 %d (trace %.0f); ar_lru %.4f ar_f1 %.4f"%(
          mt_lru,mt_f1,trace_miss_test,ar_lru,ar_f1))
    print("ACCURACY rho %.4f (n=%d) ; RAM %.2f MB build %.1fs pagesim %.1fs total %.1fs"%(
          rho_f1 if rho_f1 else float('nan'),nrho,deployed_mb,build_s,sim_s,res["timing_total_s"]))
    print("->",outp)

if __name__=="__main__": main()
