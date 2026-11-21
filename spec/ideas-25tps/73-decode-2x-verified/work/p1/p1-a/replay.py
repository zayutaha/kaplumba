#!/usr/bin/env python3
"""Closed-loop SSD replay: tensor-major A' vs expert-major B.

Reads the decode-phase read_start events for the 6 chosen blocks, pairs with
read_finish, groups gate/up/down of one expert within 5 ms, and replays with
F_NOCACHE preads at bounded in-flight K.  Reports GB/s (wall and busy) and
per-read latency p50/p90 for each arm.
"""
import os, sys, json, pickle, fcntl, time, threading, queue, statistics, collections, random

CACHE="/Users/zayaantaha/Library/Caches/k73-p1"
AP=os.path.join(CACHE,'k73-Aprime.bin'); BP=os.path.join(CACHE,'k73-B.bin')
TR="/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"
FNC=48
ORDER={0:1,1:2,2:0}

def open_nc(p):
    fd=os.open(p,os.O_RDONLY); fcntl.fcntl(fd,FNC,1); return fd

def load_trace(blocks):
    """Return decode read events (dict) in start order, with orig latency."""
    phase='prefill'
    starts=[]; finishes=collections.defaultdict(collections.deque)
    with open(TR) as f:
        for line in f:
            if '"kind":"read_start"' not in line and '"read_finish"' not in line and '"kind":"route_begin"' not in line:
                continue
            e=json.loads(line); k=e.get('kind')
            if k=='route_begin':
                phase=e.get('phase'); continue
            if e['block'] not in blocks: continue
            key=(e['block'],e['expert_first'],e['projection'],e['piece_from'],e['bytes'],e['expert_count'])
            if k=='read_start':
                if phase=='decode':
                    starts.append({'b':e['block'],'p':e['projection'],'e':e['expert_first'],
                                   'c':e['expert_count'],'ts':e['timestamp_ns'],'key':key})
            elif k=='read_finish':
                if phase=='decode':
                    finishes[key].append(e['timestamp_ns'])
    # attach original latency (FIFO pairing)
    for s in starts:
        q=finishes[s['key']]
        s['lt_ns']=(q.popleft()-s['ts']) if q else None
    starts.sort(key=lambda x:x['ts'])
    return starts

def group_visits(starts):
    """Group reads of one expert within 5 ms; return list of member lists."""
    by_ke=collections.defaultdict(list)
    for i,s in enumerate(starts): by_ke[(s['b'],s['e'])].append(i)
    consumed=set(); groups=[]
    for idxs in by_ke.values():
        for i in idxs:
            if i in consumed: continue
            s=starts[i]; grp=[i]; consumed.add(i)
            for j in idxs:
                if j in consumed or j==i: continue
                if starts[j]['p']==s['p']: continue
                if 0 <= starts[j]['ts']-s['ts'] <= 5_000_000:
                    grp.append(j); consumed.add(j)
            groups.append(grp)
    groups.sort(key=lambda g: starts[g[0]]['ts'])
    return groups

def pct(a,p):
    if not a: return float('nan')
    s=sorted(a); return s[min(len(s)-1,int(p*len(s)))]

def replay(specs,K,nthreads=None):
    """specs: list of (fd,offset,length). Bounded in-flight concurrency."""
    nthreads=nthreads or max(8,K)
    n=len(specs); nxt=0; inflight=0
    cv=threading.Condition(); lat=[]; tbytes=0; first=[None]; last=[None]
    def worker():
        nonlocal nxt,inflight,tbytes
        while True:
            with cv:
                while inflight>=K: cv.wait()
                if nxt>=n:
                    cv.notify_all(); break
                i=nxt; nxt+=1; inflight+=1
            fd,off,ln=specs[i]
            t0=time.perf_counter(); data=os.pread(fd,ln,off); t1=time.perf_counter()
            with cv:
                lat.append(t1-t0); tbytes+=len(data)
                if first[0] is None or t0<first[0]: first[0]=t0
                if last[0] is None or t1>last[0]: last[0]=t1
                inflight-=1; cv.notify_all()
    t0=time.perf_counter()
    ths=[threading.Thread(target=worker) for _ in range(nthreads)]
    for t in ths: t.start()
    for t in ths: t.join()
    wall=time.perf_counter()-t0
    busy=(last[0]-first[0]) if (first[0] is not None) else wall
    return {'wall':wall,'busy':busy,'bytes':tbytes,'lat':lat,
            'gbps_wall':tbytes/wall/1e9,'gbps_busy':tbytes/busy/1e9,
            'n':n,'K':K,'nthreads':nthreads}

def main():
    d=pickle.load(open(os.path.join(CACHE,'k73-offsets.pkl'),'rb'))
    geom,aoff,boff=d['geom'],d['aoff'],d['boff']
    blocks=d['BLOCKS']
    print('blocks:',blocks,flush=True)
    starts=load_trace(blocks)
    print(f'decode read_start events for 6 blocks: {len(starts)}',flush=True)
    orig_lats=[s['lt_ns']/1e6 for s in starts if s['lt_ns'] is not None]
    print(f'orig per-read latency ms: p50={pct(orig_lats,.5):.3f} p90={pct(orig_lats,.9):.3f} '
          f'(n={len(orig_lats)})',flush=True)
    groups=group_visits(starts)
    if os.environ.get('K73_QUICK'):
        groups=groups[:300]   # smoke test only
    merged=[g for g in groups if len(g)==3]
    print(f'groups={len(groups)}  merged(all 3)={len(merged)} ({100*len(merged)/len(groups):.1f}%)  '
          f'size dist={collections.Counter(len(g) for g in groups)}',flush=True)

    afd=open_nc(AP); bfd=open_nc(BP)
    # canonical lengths from packed idx (geom stores the same ln per proj)
    def specs_for(arm,K):
        out=[]
        for g in groups:
            members=[starts[i] for i in g]
            members.sort(key=lambda x:x['p'])
            if arm=='B' and len(members)==3:
                # one read spanning gate|up|down in expert-major file
                off=min(boff[(m['b'],m['p'],m['e'])] for m in members)
                ln=sum(geom[(m['b'],m['p'],m['e'])][1] for m in members)
                assert off%16384==0
                out.append((bfd,off,ln))
            elif arm=='Bsplit' and len(members)==3:
                for m in members:
                    off,ln=boff[(m['b'],m['p'],m['e'])],geom[(m['b'],m['p'],m['e'])][1]
                    out.append((bfd,off,ln))
            else:  # A' (tensor-major, one read per projection) or unmerged B
                fd = afd if arm=='A' else bfd
                for m in members:
                    off = aoff[(m['b'],m['p'],m['e'])] if arm=='A' else boff[(m['b'],m['p'],m['e'])]
                    ln=geom[(m['b'],m['p'],m['e'])][1]
                    out.append((fd,off,ln))
        return out

    results={}
    def run(label,arm,K):
        sp=specs_for(arm,K)
        r=replay(sp,K)
        r['label']=label; r['arm']=arm
        results[label]=r
        print(f'{label:12s} bytes={r["bytes"]/1e9:7.3f} GB  K={K:2d} th={r["nthreads"]:2d} '
              f'reads={r["n"]:6d}  wall={r["wall"]*1000:8.1f} ms  busy={r["busy"]*1000:8.1f} ms  '
              f'GB/s wall={r["gbps_wall"]:.3f} busy={r["gbps_busy"]:.3f}  '
              f'lat p50={pct(r["lat"],.5)*1e3:.3f} ms p90={pct(r["lat"],.9)*1e3:.3f} ms',flush=True)

    print('--- interleaved A\' B A\' B A\' B at K=7 ---',flush=True)
    for pair in range(3):
        run(f"A{pair+1}",'A',7)
        run(f"B{pair+1}",'B',7)
    print('--- extra concurrency arms ---',flush=True)
    run('B_K4','B',4)
    run('B_K12','B',12)
    run('A_K12','A',12)
    print('--- sabotage: B file but 3 separate reads/expert ---',flush=True)
    run('Bsplit','Bsplit',7)

    with open(os.path.join(CACHE,'k73-results.pkl'),'wb') as f: pickle.dump(results,f)
    os.close(afd); os.close(bfd)
    # summary
    import statistics as st
    a=[results[f'A{i+1}']['gbps_busy'] for i in range(3)]
    b=[results[f'B{i+1}']['gbps_busy'] for i in range(3)]
    print('\n--- SUMMARY rate while busy (GB/s) ---',flush=True)
    print('A\' K7:',[round(x,3) for x in a],'median',round(st.median(a),3),
          'spread',round(max(a)-min(a),3),flush=True)
    print('B  K7:',[round(x,3) for x in b],'median',round(st.median(b),3),
          'spread',round(max(b)-min(b),3),flush=True)
    ab=results['A1']['bytes']; bb=results['B1']['bytes']
    print(f'bytes A={ab} B={bb}  B/A={bb/ab:.6f}  extra={(bb/ab-1)*100:.4f}%',flush=True)
    ra=st.median(a); rb=st.median(b)
    busy_old=742/ra; busy_new=742/rb
    cyc_old=busy_old+25; cyc_new=busy_new+25
    print(f'DERIVED: busy 742MB/{ra:.3f}={busy_old:.1f}ms -> /{rb:.3f}={busy_new:.1f}ms; '
          f'cycle {cyc_old:.1f}->{cyc_new:.1f}ms = {cyc_old/cyc_new:.3f}x; '
          f'tok/s 12.19 -> {12.19*cyc_old/cyc_new:.2f} (idle unchanged)',flush=True)

if __name__=='__main__': main()
