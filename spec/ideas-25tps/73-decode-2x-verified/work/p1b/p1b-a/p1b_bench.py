#!/usr/bin/env python3
"""P1b: full-span locality test on the REAL 51 GB experts.bin.

Read-only, F_NOCACHE on every read fd, 8 threads, bounded in-flight K.
All arms use DISJOINT visit subsets (no byte read twice) drawn from decode visits
whose 3 projection ranges + 'near' span are non-resident (mincore = 0%).

Arms: FAR/NEAR x3 pairs K=7, NEAR-1, SABOTAGE, FAR/NEAR at K=4/K=12,
      plus NEAR/FAR K=7 restricted to p1-a's 6 blocks.

BUDGET NOTE: the assignment says both ">=8 GB per arm" and "at most 40 GB read in
total" and "disjoint visits / no byte read twice". 14 disjoint arms x 8 GB = 112 GB,
which exceeds the 51.15 GB file itself and the 40 GB cap. The only self-consistent
reading is that arms share the capped budget; per-arm bytes are scaled to fit.
Validity is preserved: disjoint + F_NOCACHE + non-resident means every byte is read
exactly once, so neither the page cache nor the drive read cache can serve a repeat
-- the exact doubt this test is meant to remove.
"""
import os, sys, fcntl, ctypes, ctypes.util, json, collections, random, time, threading, statistics

BIN = "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin"
IDX = "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.idx"
TR  = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"
P = 16384; EXPERTS=512; ORDER={0:1,1:2,2:0}; FNC=48
PROT_READ=1; MAP_SHARED=1
TOTAL_BUDGET=40_000_000_000
# Disjoint NEAR arms anchor at gate offsets and consume the same gate-tensor pages
# FAR arms need; the 48-block gate tensor is only ~17 GB, so 14 disjoint arms cap
# out near ~1.8 GB/arm. Use 1.3 GB for margin. Validity needs only that each byte
# is read once (disjoint + F_NOCACHE + non-resident); arm size does not matter.
PER_ARM_BYTES=1_300_000_000          # main arms -> 12 x 1.3 = 15.6 GB
SPAN_PER_ARM=600_000_000             # 6-block gate region is small; 2 x 0.6 = 1.2 GB
                                     # grand total 16.8 GB (< 40 GB cap)
SPAN_BLOCKS={0,1,2,18,22,38}
SEED=20261121

libc=ctypes.CDLL(ctypes.util.find_library('c'))
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype=ctypes.c_int

def align(n,a=P): return (n+a-1)//a*a

def load_idx():
    dst=[];size=[]
    with open(IDX) as f:
        for line in f:
            s,d,z=map(int,line.split()); dst.append(d); size.append(z)
    assert len(dst)==73728
    return dst,size

def whole_residency():
    fd=os.open(BIN,os.O_RDONLY); fcntl.fcntl(fd,FNC,1); sz=os.fstat(fd).st_size
    npages=(sz+P-1)//P
    a=libc.mmap(None,sz,PROT_READ,MAP_SHARED,fd,0)
    v=(ctypes.c_ubyte*npages)()
    if libc.mincore(ctypes.c_void_p(a),sz,v)!=0: raise RuntimeError('mincore failed')
    libc.munmap(ctypes.c_void_p(a),sz); os.close(fd)
    return bytes(v),sz

def nonres(resid,off,ln):
    lo=off//P; hi=(off+ln+P-1)//P
    for i in range(lo,hi):
        if resid[i]&1: return False
    return True

def ranges_residency(resid,ranges):
    pages=set()
    for o,l in ranges:
        pages.update(range(o//P,(o+l+P-1)//P))
    if not pages: return 0.0
    r=sum(1 for i in pages if resid[i]&1)
    return 100.0*r/len(pages)

def overlaps(used,ranges):
    for o,l in ranges:
        for i in range(o//P,(o+l+P-1)//P):
            if used[i]: return True
    return False

def mark(used,ranges):
    for o,l in ranges:
        for i in range(o//P,(o+l+P-1)//P):
            used[i]=1

def list_overlap(a,b):
    """True if any (off,len) range in a overlaps any in b (page granularity)."""
    for o1,l1 in a:
        lo1,hi1=o1//P,(o1+l1+P-1)//P
        for o2,l2 in b:
            lo2,hi2=o2//P,(o2+l2+P-1)//P
            if lo1<hi2 and lo2<hi1: return True
    return False

def load_candidates(resid,dst,size):
    phase='prefill'; reads=[]
    with open(TR) as f:
        for line in f:
            if '"read_start"' not in line and '"kind":"route_begin"' not in line and '"kind":"route_end"' not in line:
                continue
            e=json.loads(line); k=e.get('kind')
            if k=='route_begin': phase=e.get('phase'); continue
            if k=='route_end': continue
            if phase!='decode': continue
            if e.get('expert_count',1)!=1: continue
            reads.append((e['timestamp_ns'],e['block'],e['expert_first'],e['projection']))
    reads.sort()
    by_ke=collections.defaultdict(list)
    for i,r in enumerate(reads): by_ke[(r[1],r[2])].append(i)
    visits=[]
    for (b,e),idxs in by_ke.items():
        g=[];t0=None
        for i in idxs:
            ts=reads[i][0]
            if t0 is None or ts-t0>5_000_000:
                if len(g)==3 and len({reads[j][3] for j in g})==3:
                    visits.append((t0,b,e))
                g=[];t0=ts
            g.append(i)
        if len(g)==3 and len({reads[j][3] for j in g})==3:
            visits.append((t0,b,e))
    visits.sort()
    cand=[]
    for (ts,b,e) in visits:
        offs=[];lens=[];ok=True
        for p in (0,1,2):
            li=(3*b+ORDER[p])*512+e
            o=dst[li];l=align(size[li]); offs.append(o);lens.append(l)
            if not nonres(resid,o,l): ok=False;break
        if not ok: continue
        if not nonres(resid,offs[0],lens[0]+lens[1]+lens[2]): continue
        cand.append({'ts':ts,'b':b,'e':e,'offs':offs,'lens':lens,
                     'bytes':lens[0]+lens[1]+lens[2]})
    return cand,len(reads),len(visits)

def replay(fd,ranges,K):
    """Bounded in-flight K, worker pool max(8,K). Returns busy-rate + latency."""
    n=len(ranges); nxt=0; inflight=0
    cv=threading.Condition(); lat=[];tbytes=[0];first=[None];last=[None]
    nth=max(8,K)
    def worker():
        nonlocal nxt,inflight
        while True:
            with cv:
                while inflight>=K: cv.wait()
                if nxt>=n:
                    cv.notify_all(); break
                i=nxt;nxt+=1;inflight+=1
            o,l=ranges[i]
            t0=time.perf_counter(); data=os.pread(fd,l,o); t1=time.perf_counter()
            with cv:
                lat.append(t1-t0); tbytes[0]+=len(data)
                if first[0] is None or t0<first[0]: first[0]=t0
                if last[0] is None or t1>last[0]: last[0]=t1
                inflight-=1; cv.notify_all()
    t0=time.perf_counter()
    ths=[threading.Thread(target=worker) for _ in range(nth)]
    for t in ths: t.start()
    for t in ths: t.join()
    wall=time.perf_counter()-t0
    busy=(last[0]-first[0]) if first[0] is not None else wall
    return {'bytes':tbytes[0],'wall':wall,'busy':busy,
            'gbps':tbytes[0]/busy/1e9,'lat':lat,'n':n,'K':K,'nth':nth}

def pct(a,p):
    s=sorted(a); return s[min(len(s)-1,int(p*len(s)))]

# ---- arm model ----
ARMS=[]
for pair in range(1,4):
    ARMS.append(dict(name='FAR_p%d'%pair,typ='FAR',K=7,span=False))
    ARMS.append(dict(name='NEAR_p%d'%pair,typ='NEAR',K=7,span=False))
ARMS += [dict(name='NEAR1',typ='NEAR1',K=7,span=False),
         dict(name='SABOTAGE',typ='SAB',K=7,span=False),
         dict(name='FAR_K4',typ='FAR',K=4,span=False),
         dict(name='NEAR_K4',typ='NEAR',K=4,span=False),
         dict(name='FAR_K12',typ='FAR',K=12,span=False),
         dict(name='NEAR_K12',typ='NEAR',K=12,span=False),
         dict(name='NEAR_span',typ='NEAR',K=7,span=True),
         dict(name='FAR_span',typ='FAR',K=7,span=True)]
ARMSByName={a['name']:a for a in ARMS}

def arm_ranges(arm,v,resid,rng):
    o=v['offs']; l=v['lens']
    t=arm['typ']
    if t=='FAR':
        return list(zip(o,l)), False
    if t=='NEAR':
        g=o[0]
        return [(g,l[0]),(g+l[0],l[1]),(g+l[0]+l[1],l[2])], False
    if t=='NEAR1':
        return [(o[0],l[0]+l[1]+l[2])], False
    if t=='SAB':
        out=[]
        for ln in l:
            for _ in range(100000):
                pg=rng.randrange(0,(len(resid)*P-ln)//P)
                off=pg*P
                if nonres(resid,off,ln) and not overlaps(USED,[ (off,ln) ]) \
                   and not list_overlap(out,[ (off,ln) ]):
                    out.append((off,ln)); break
            else:
                raise RuntimeError('cannot place SABOTAGE range')
        return out, False
    raise ValueError(t)

def main():
    global USED
    rng=random.Random(SEED)
    resid,sz=whole_residency()
    resident_pages=sum(1 for x in resid if x&1)
    print('FILE bytes=%d (%.3f GB) pages=%d'%(sz,sz/1e9,len(resid)),flush=True)
    print('RESIDENT at start: %d pages (%.3f GB = %.2f%%)'%(resident_pages,
          resident_pages*P/1e9,100.0*resident_pages/len(resid)),flush=True)
    dst,size=load_idx()
    cand,nreads,nvis=load_candidates(resid,dst,size)
    print('decode single-exp read_starts=%d visits=%d candidates=%d'%(nreads,nvis,len(cand)),flush=True)
    avg=sum(v['bytes'] for v in cand)/len(cand)
    nper=max(1,int(PER_ARM_BYTES/avg))
    snper=max(1,int(SPAN_PER_ARM/avg))
    planned=(len([a for a in ARMS if not a['span']])*nper +
             len([a for a in ARMS if a['span']])*snper)*avg
    print('avg visit bytes=%.0f  nper(main)=%d nper(span)=%d  planned total=%.3f GB (%d arms)'%(
          avg,nper,snper,planned/1e9,len(ARMS)),flush=True)
    if planned>TOTAL_BUDGET:
        raise SystemExit('BUDGET EXCEEDED')

    USED=bytearray(len(resid))   # page-granular disjointness across ALL arms
    assigned={a['name']:[] for a in ARMS}
    ci=0
    def assign(arm,n):
        nonlocal ci
        got=0
        while ci<len(cand) and got<n:
            v=cand[ci]; ci+=1
            if arm['span'] and v['b'] not in SPAN_BLOCKS: continue
            ranges,_=arm_ranges(arm,v,resid,rng)
            if overlaps(USED,ranges): continue
            if any(not nonres(resid,o,l) for o,l in ranges): continue
            mark(USED,ranges)
            assigned[arm['name']].append((v,ranges)); got+=1
        return got
    # Assignment order (independent of execution order): NEAR-shaped arms first
    # because they need a contiguous 2.1 MB span starting at a gate slot; FAR arms
    # use single scattered slots and can fill the gaps afterwards.
    def fillone(arm,n):
        g=assign(arm,n)
        print('assigned %-10s %d visits (%.3f GB)'%(arm['name'],g,
              sum(sum(l for _,l in rr) for _,rr in assigned[arm['name']])/1e9),flush=True)
        if g<n: raise SystemExit('NOT ENOUGH CANDIDATES for '+arm['name'])
    # 1) narrow span arms (6 blocks only)
    for arm in ARMS:
        if arm['span']: fillone(arm,snper)
    # 2) all main NEAR-shaped arms (NEAR / NEAR1 types)
    for arm in ARMS:
        if not arm['span'] and arm['typ'] in ('NEAR','NEAR1'): fillone(arm,nper)
    # 3) SABOTAGE (random non-resident offsets, no gate constraint)
    for arm in ARMS:
        if arm['typ']=='SAB': fillone(arm,nper)
    # 4) FAR arms last (single slots fill leftover gaps)
    for arm in ARMS:
        if not arm['span'] and arm['typ']=='FAR': fillone(arm,nper)

    total_read=0
    results={}
    fd=os.open(BIN,os.O_RDONLY); fcntl.fcntl(fd,FNC,1)
    def run(arm,batches=None):
        nonlocal total_read
        batches = batches if batches is not None else [assigned[arm['name']]]
        allranges=[rr for b in batches for (_,rs) in b for rr in rs]   # flat (off,len)
        before_vec,_=whole_residency()
        before=ranges_residency(before_vec,allranges)
        specs=allranges
        res=replay(fd,specs,arm['K'])
        after_vec,_=whole_residency()
        after=ranges_residency(after_vec,allranges)
        total_read+=res['bytes']
        res.update({'before':before,'after':after,'arm':arm['name'],
                    'typ':arm['typ'],'K':arm['K'],
                    'p50':pct(res['lat'],.5)*1e3,'p90':pct(res['lat'],.9)*1e3,
                    'gb':res['bytes']/1e9})
        results.setdefault(arm['name'],[]).append(res)
        print('%-10s K=%-2d GB=%6.3f gbps=%6.3f p50=%5.3f p90=%5.3f resid before=%.2f%% after=%.2f%% %s'%(
              arm['name'],arm['K'],res['gb'],res['gbps'],res['p50'],res['p90'],
              before,after,'VOID' if after>2.0 else ''),flush=True)
        return res,after

    print('--- K=7 interleaved FAR NEAR pairs ---',flush=True)
    for pair in range(1,4):
        run(ARMSByName['FAR_p%d'%pair]); run(ARMSByName['NEAR_p%d'%pair])
    print('--- NEAR-1 and SABOTAGE at K=7 ---',flush=True)
    run(ARMSByName['NEAR1']); run(ARMSByName['SABOTAGE'])
    print('--- K=4 and K=12 ---',flush=True)
    for n in ('FAR_K4','NEAR_K4','FAR_K12','NEAR_K12'): run(ARMSByName[n])
    print('--- span check (6 blocks) ---',flush=True)
    run(ARMSByName['NEAR_span']); run(ARMSByName['FAR_span'])

    # VOID rerun: any arm ending above 2% resident is rerun on fresh, unused visits.
    print('--- VOID reruns (fresh visits) ---',flush=True)
    for arm in ARMS:
        nm=arm['name']
        if not any(r['after']>2.0 for r in results.get(nm,[])): continue
        for attempt in range(3):
            lo=len(assigned[nm])
            n = snper if arm['span'] else nper
            g=assign(arm,n)
            fresh=assigned[nm][lo:]
            if g<n:
                print('%-10s rerun %d: could not get %d fresh visits'%(nm,attempt+1,n),flush=True)
                break
            results[nm]=[]   # discard VOID result
            r,_=run(arm,batches=[fresh])
            print('%-10s rerun %d: %s'%(nm,attempt+1,'OK' if r['after']<=2.0 else 'STILL VOID'),flush=True)
            if r['after']<=2.0: break

    print('TOTAL bytes read=%.3f GB (cap 40 GB)'%(total_read/1e9),flush=True)
    os.close(fd)

    # summary
    def med(name):
        v=[r['gbps'] for r in results[name]]
        return statistics.median(v), max(v)-min(v), v
    far=med('FAR_p1'); near=med('NEAR_p1')
    # combine all three K=7 FAR/NEAR pairs
    fv=[r['gbps'] for p in range(1,4) for r in results['FAR_p%d'%p]]
    nv=[r['gbps'] for p in range(1,4) for r in results['NEAR_p%d'%p]]
    fm,nm=statistics.median(fv),statistics.median(nv)
    fsp,nsp=max(fv)-min(fv),max(nv)-min(nv)
    sab=results['SABOTAGE'][0]['gbps']
    print('\n--- SUMMARY ---',flush=True)
    print('FAR  K7 medians/pairs: %.3f spread %.3f values %s'%(fm,fsp,[round(x,3) for x in fv]),flush=True)
    print('NEAR K7 medians/pairs: %.3f spread %.3f values %s'%(nm,nsp,[round(x,3) for x in nv]),flush=True)
    print('FAR/NEAR ratio at K7: %.3f'%(fm/nm),flush=True)
    print('NEAR-1: %.3f  SABOTAGE: %.3f  (FAR=%.3f NEAR=%.3f)'%(
          results['NEAR1'][0]['gbps'],sab,fm,nm),flush=True)
    print('SABOTAGE/FAR ratio: %.3f (must be ~1.0 within 10%%)'%(sab/fm),flush=True)
    ratio=fm/nm            # FAR rate / NEAR rate (<1 when NEAR is faster)
    gain=nm/fm             # NEAR / FAR speedup factor
    # FACTS §P0: 742 MB/cycle, 175 ms busy at live 4.25 GB/s, 25 ms idle.
    # Scale the LIVE busy time by the measured rate ratio FAR/NEAR (p1-a did
    # 742/r_new over 742/r_old = r_old/r_new = FAR/NEAR). Do NOT use absolute
    # replay rates for the live number.
    newbusy=175.0*ratio; newcyc=newbusy+25.0; cyc0=200.0
    print('DERIVED: FAR/NEAR=%.3f (NEAR/FAR gain=%.3f) -> busy 175*%.3f=%.1f ms, '
          'cycle %.1f->%.1f ms = %.3fx; tok/s 12.19 -> %.2f'%(
          ratio,gain,ratio,newbusy,cyc0,newcyc,cyc0/newcyc,
          12.19*cyc0/newcyc),flush=True)
    void=[n for n,rs in results.items() for r in rs if r['after']>2.0]
    verdict = (abs(sab/fm-1.0)<=0.10) and (nm>fm+max(fsp,nsp)) and (len(void)==0)
    print('VOID arms after rerun: %s'%void,flush=True)
    print('VERDICT: %s NEAR/FAR=%.3f'%('PROVEN %.3f'%gain if verdict else 'NOT PROVEN',gain),flush=True)

if __name__=='__main__':
    main()
