#!/usr/bin/env python3
"""Pilot: F_NOCACHE pread throughput with threads + mincore residency via ctypes."""
import os, time, ctypes, threading, queue, fcntl

BIN="/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin"
F_NOCACHE=48
PAGE=16384

# --- mincore via ctypes (macOS: int mincore(void*, size_t, char*) ) ---
libc=ctypes.CDLL(ctypes.util.find_library('c') if hasattr(ctypes,'util') else None)
import ctypes.util
libc=ctypes.CDLL(ctypes.util.find_library('c'))
libc.mincore.argtypes=[ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype=ctypes.c_int
def residency(path):
    fd=os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    sz=os.fstat(fd).st_size
    m=ctypes.c_void_p(libc.mmap.argtypes and 0 or 0)
    libc.mmap.restype=ctypes.c_void_p
    libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
    MAP_SHARED=1; PROT_READ=1
    addr=libc.mmap(None, sz, PROT_READ, MAP_SHARED, fd, 0)
    if addr in (None, 0) or addr == 2**64-1:
        os.close(fd); return None
    npages=(sz+PAGE-1)//PAGE
    vec=(ctypes.c_ubyte*npages)()
    r=libc.mincore(ctypes.c_void_p(addr), sz, vec)
    libc.munmap(ctypes.c_void_p(addr), sz)
    os.close(fd)
    if r!=0: return ('err',r)
    n=sum(1 for x in vec if x&1)
    return n/npages, npages, n

print('residency experts.bin:', residency(BIN))

# --- threaded F_NOCACHE pread throughput on a 1 GiB region ---
fd=os.open(BIN, os.O_RDONLY); fcntl.fcntl(fd,F_NOCACHE,1)
REGION=1<<30
CHUNK=640*1024
nchunks=REGION//CHUNK
q=queue.Queue()
for i in range(nchunks): q.put(i)
lock=threading.Lock(); done=[0]; bytes_done=[0]
def worker():
    while True:
        try: i=q.get_nowait()
        except queue.Empty: break
        off=(i*CHUNK)%(REGION-CHUNK)
        b=os.pread(fd,CHUNK,off)
        with lock:
            done[0]+=1; bytes_done[0]+=len(b)
t0=time.perf_counter()
ths=[threading.Thread(target=worker) for _ in range(8)]
for t in ths: t.start()
for t in ths: t.join()
dt=time.perf_counter()-t0
os.close(fd)
print(f'pread {bytes_done[0]/1e9:.3f} GB in {dt:.3f}s = {bytes_done[0]/dt/1e9:.3f} GB/s ({done[0]} reads of {CHUNK})')
