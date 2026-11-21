#!/usr/bin/env python3
"""P1b step 1: residency map of the real experts.bin + build non-resident decode visit candidates.

- mmap experts.bin READ-ONLY via F_NOCACHE fd; do NOT touch pages; mincore whole file.
- Stream trace.slots.jsonl, group decode read_starts into (block,expert) visits of 3 projections.
- A visit is a candidate iff all 3 true projection ranges are non-resident AND its
  'near' span [gate, gate+sg+su+sd) is non-resident.
Prints measured numbers. Writes NO data files (log via stdout only).
"""
import os, sys, fcntl, ctypes, ctypes.util, json, collections

BIN = "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin"
IDX = "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.idx"
TR  = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"
P = 16384
EXPERTS = 512
ORDER = {0: 1, 1: 2, 2: 0}   # engine proj -> GGUF tensor slot within block
FNC = 48  # F_NOCACHE on macOS
PROT_READ = 1
MAP_SHARED = 1  # macOS

libc = ctypes.CDLL(ctypes.util.find_library('c'))
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype = ctypes.c_int

def align(n, a=P):
    return (n + a - 1) // a * a

def load_idx():
    dst=[]; size=[]
    with open(IDX) as f:
        for line in f:
            s,d,z = map(int, line.split())
            dst.append(d); size.append(z)
    assert len(dst)==73728
    return dst, size

def map_residency():
    fd = os.open(BIN, os.O_RDONLY)
    fcntl.fcntl(fd, FNC, 1)
    sz = os.fstat(fd).st_size
    npages = (sz + P - 1)//P
    a = libc.mmap(None, sz, PROT_READ, MAP_SHARED, fd, 0)
    if a in (None, ctypes.c_void_p(-1).value):
        raise RuntimeError('mmap failed')
    vec = (ctypes.c_ubyte * npages)()
    r = libc.mincore(ctypes.c_void_p(a), sz, vec)
    if r != 0:
        raise RuntimeError('mincore failed %d' % r)
    libc.munmap(ctypes.c_void_p(a), sz)
    os.close(fd)
    resid = bytes(vec)
    return sz, resid

def range_nonresident(resid, off, ln):
    lo = off//P; hi = (off+ln+P-1)//P
    for i in range(lo, hi):
        if resid[i] & 1:
            return False
    return True

def main():
    sz, resid = map_residency()
    resident_pages = sum(1 for x in resid if x & 1)
    print('FILE bytes=%d (%.3f GB) pages=%d' % (sz, sz/1e9, len(resid)), flush=True)
    print('RESIDENT pages=%d (%.3f GB = %.2f%%)' % (resident_pages, resident_pages*P/1e9,
          100.0*resident_pages/len(resid)), flush=True)
    print('NONRESIDENT pages=%d (%.3f GB)' % (len(resid)-resident_pages,
          (len(resid)-resident_pages)*P/1e9), flush=True)

    dst, size = load_idx()
    # stream trace -> decode visits grouped by (block,expert) with 3 distinct projs in 5ms
    phase='prefill'
    reads=[]   # (ts, b, e, p)
    with open(TR) as f:
        for line in f:
            if '"read_start"' not in line and '"kind":"route_begin"' not in line and '"kind":"route_end"' not in line:
                continue
            e=json.loads(line); k=e.get('kind')
            if k=='route_begin':
                phase=e.get('phase'); continue
            if k=='route_end':
                continue
            if phase!='decode': continue
            if e.get('expert_count',1)!=1: continue   # only single-expert reads
            reads.append((e['timestamp_ns'], e['block'], e['expert_first'], e['projection']))
    print('decode single-expert read_starts=%d' % len(reads), flush=True)
    reads.sort()
    # group: consecutive reads of same (b,e) within 5ms, 3 distinct projs
    by_ke = collections.defaultdict(list)
    for i,r in enumerate(reads):
        by_ke[(r[1],r[2])].append(i)
    visits=[]
    for (b,e),idxs in by_ke.items():
        # greedily form one 3-projection group within 5ms
        g=[]; t0=None
        for i in idxs:
            ts,r = reads[i][0], reads[i]
            if t0 is None or ts - t0 > 5_000_000:
                if len(g)==3 and len({reads[j][3] for j in g})==3:
                    visits.append((t0,b,e,tuple(reads[j][3] for j in g)))
                g=[]; t0=ts
            g.append(i)
        if len(g)==3 and len({reads[j][3] for j in g})==3:
            visits.append((t0,b,e,tuple(reads[j][3] for j in g)))
    visits.sort()
    print('decode 3-projection visits=%d' % len(visits), flush=True)

    cand=[]
    for (ts,b,e,projs) in visits:
        offs=[]; lens=[]
        ok=True
        for p in (0,1,2):
            t=3*b+ORDER[p]; li=t*512+e
            off=dst[li]; ln=align(size[li])
            offs.append(off); lens.append(ln)
            if not range_nonresident(resid, off, ln):
                ok=False; break
        if not ok: continue
        near_off=offs[0]; near_len=lens[0]+lens[1]+lens[2]
        if not range_nonresident(resid, near_off, near_len):
            continue
        cand.append((ts,b,e,offs,lens,near_len))
    print('CANDIDATE visits (3 projs + near all non-resident)=%d' % len(cand), flush=True)
    if cand:
        tot=sum(sum(x[4]) for x in cand)
        print('candidate total bytes across 3 projs=%.3f GB' % (tot/1e9), flush=True)
        cb=collections.Counter(x[1] for x in cand)
        print('candidates per block (top 12):', cb.most_common(12), flush=True)
        print('candidate near_len distinct:', collections.Counter(x[5] for x in cand).most_common(), flush=True)

if __name__=='__main__':
    main()
