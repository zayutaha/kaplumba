#!/usr/bin/env python3
"""Build A' (tensor-major control) and B (expert-major) from 6 blocks of experts.bin.
All reads/writes use F_NOCACHE. Offsets saved to offsets.pkl for the replay script.
"""
import os, sys, fcntl, ctypes, ctypes.util, threading, queue, time, pickle

CACHE="/Users/zayaantaha/Library/Caches/k73-p1"
BIN="/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin"
IDX="/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.idx"
PAGE=16384; F_NOCACHE=48; NTH=8
BLOCKS=[0,1,2,22,18,38]           # top-6 by decode read count (see analyze_decode.out)
ORDER={0:1,1:2,2:0}               # engine proj -> GGUF order (gate=1,up=2,down=0)

def align(n): return (n+PAGE-1)//PAGE*PAGE

def open_nc(path, flags):
    fd=os.open(path,flags)
    fcntl.fcntl(fd,F_NOCACHE,1)
    return fd

# ---- mincore residency ----
libc=ctypes.CDLL(ctypes.util.find_library('c'))
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype=ctypes.c_int
def residency(path):
    fd=os.open(path,os.O_RDONLY); fcntl.fcntl(fd,F_NOCACHE,1)
    sz=os.fstat(fd).st_size
    addr=libc.mmap(None,sz,1,1,fd,0)   # PROT_READ, MAP_SHARED
    if not addr or addr==2**64-1:
        os.close(fd); return None
    np=(sz+PAGE-1)//PAGE
    vec=(ctypes.c_ubyte*np)()
    r=libc.mincore(ctypes.c_void_p(addr),sz,vec)
    libc.munmap(ctypes.c_void_p(addr),sz); os.close(fd)
    if r: return ('err',r)
    n=sum(1 for x in vec if x&1)
    return (n/np*100.0, n, np)

def main():
    os.makedirs(CACHE,exist_ok=True)
    ap=os.path.join(CACHE,'k73-Aprime.bin')
    bp=os.path.join(CACHE,'k73-B.bin')
    idx=[list(map(int,l.split())) for l in open(IDX)]
    assert len(idx)==73728

    # slot geometry: (offset in experts.bin, length) for (b,p,e)
    geom={}
    for b in BLOCKS:
        for p in range(3):
            t=3*b+ORDER[p]; base=t*512; ln=align(idx[base][2])
            for e in range(512):
                geom[(b,p,e)]=(idx[base+e][1], ln)

    # ---------- build A' : concatenate per-tensor contiguous regions ----------
    print('building Aprime ...',flush=True)
    rfd=open_nc(BIN,os.O_RDONLY); wfd=open_nc(ap,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,)
    aoff={}; a_running=0
    CH=8<<20
    for b in BLOCKS:
        for p in range(3):
            t=3*b+ORDER[p]; base=t*512; ln=align(idx[base][2])
            src0=idx[base][1]; span=idx[base+511][1]+ln-src0
            for e in range(512):
                aoff[(b,p,e)]=a_running+(idx[base+e][1]-src0)
            pos=0
            while pos<span:
                n=min(CH,span-pos); data=os.pread(rfd,n,src0+pos)
                assert len(data)==n,(len(data),n)
                off=0
                while off<n:
                    off+=os.pwrite(wfd,data[off:],a_running+pos+off)
                pos+=n
            a_running+=span
    os.close(rfd); os.close(wfd)
    print(f'  Aprime size {a_running} bytes = {a_running/1e9:.3f} GB',flush=True)

    # ---------- build B : gate|up|down back-to-back per expert ----------
    print('building B ...',flush=True)
    rfd=open_nc(BIN,os.O_RDONLY); wfd=open_nc(bp,os.O_WRONLY|os.O_CREAT|os.O_TRUNC)
    span_b={}; boff={}
    for b in BLOCKS:
        lns=[align(idx[(3*b+ORDER[p])*512][2]) for p in range(3)]
        span_b[b]=sum(lns)      # each ln is a multiple of PAGE => expert start page aligned
    b_running=0
    block_base={}
    for b in BLOCKS:
        block_base[b]=b_running
        b_running+=512*span_b[b]
    items=[(b,e) for b in BLOCKS for e in range(512)]
    q=queue.Queue()
    for it in items: q.put(it)
    lock=threading.Lock(); progress=[0]
    def bw():
        while True:
            try: b,e=q.get_nowait()
            except queue.Empty: break
            at=block_base[b]+e*span_b[b]
            for p in range(3):
                off,ln=geom[(b,p,e)]
                data=os.pread(rfd,ln,off); assert len(data)==ln
                o=0
                while o<ln: o+=os.pwrite(wfd,data[o:],at+o)
                boff[(b,p,e)]=at
                at+=ln
            with lock:
                progress[0]+=1
                if progress[0]%1024==0: print(f'  B {progress[0]}/{len(items)}',flush=True)
    ths=[threading.Thread(target=bw) for _ in range(NTH)]
    t0=time.perf_counter()
    for t in ths: t.start()
    for t in ths: t.join()
    os.close(rfd); os.close(wfd)
    print(f'  B size {b_running} bytes = {b_running/1e9:.3f} GB  ({time.perf_counter()-t0:.1f}s)',flush=True)

    # ---------- residency ----------
    print('residency Aprime:',residency(ap),flush=True)
    print('residency B     :',residency(bp),flush=True)
    # original 6-block ranges: sample mincore on each tensor region
    orig_fd=os.open(BIN,os.O_RDONLY); fcntl.fcntl(orig_fd,F_NOCACHE,1)
    tot=npages=0
    for b in BLOCKS:
        for p in range(3):
            t=3*b+ORDER[p]; base=t*512; ln=align(idx[base][2])
            src0=idx[base][1]; span=idx[base+511][1]+ln-src0
            a0=src0//PAGE*PAGE; a1=align(src0+span)
            np=(a1-a0)//PAGE
            vec=(ctypes.c_ubyte*np)()
            addr=libc.mmap(None,np*PAGE,1,1,orig_fd,a0)
            if addr and addr!=2**64-1:
                r=libc.mincore(ctypes.c_void_p(addr),np*PAGE,vec)
                libc.munmap(ctypes.c_void_p(addr),np*PAGE)
                if not r: tot+=sum(1 for x in vec if x&1); npages+=np
    os.close(orig_fd)
    print(f'residency original 6-block ranges: {100.0*tot/npages:.4f}% ({tot}/{npages})',flush=True)

    with open(os.path.join(CACHE,'k73-offsets.pkl'),'wb') as f:
        pickle.dump({'geom':geom,'aoff':aoff,'boff':boff,'span_b':span_b,
                     'block_base':block_base,'BLOCKS':BLOCKS},f)
    print('saved offsets.pkl',flush=True)

if __name__=='__main__': main()
