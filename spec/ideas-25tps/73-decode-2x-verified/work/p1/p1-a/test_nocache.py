#!/usr/bin/env python3
"""Does F_NOCACHE read populate cache? Write+read a 256MB file, check residency."""
import os, fcntl, ctypes, ctypes.util, time, threading, queue
P=16384; FNC=48; F_RDAHEAD=42; F_GLOBAL_NOCACHE=0x8000
CACHE="/Users/zayaantaha/Library/Caches/k73-p1"
path=os.path.join(CACHE,'k73-nocache-test.bin')
libc=ctypes.CDLL(ctypes.util.find_library('c'))
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype=ctypes.c_int
def residency(path,fd=None):
    own=fd is None
    if own: fd=os.open(path,os.O_RDONLY); fcntl.fcntl(fd,FNC,1)
    sz=os.fstat(fd).st_size
    addr=libc.mmap(None,sz,1,1,fd,0)
    v=(ctypes.c_ubyte*((sz+P-1)//P))()
    r=libc.mincore(ctypes.c_void_p(addr),sz,v)
    libc.munmap(ctypes.c_void_p(addr),sz)
    if own: os.close(fd)
    return None if r else 100.0*sum(x&1 for x in v)/len(v)

N=256<<20
wfd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_TRUNC); fcntl.fcntl(wfd,FNC,1)
chunk=b'\x5a'*(1<<20)
for i in range(256): os.pwrite(wfd,chunk,i<<20)
os.close(wfd)
print('after write residency %:',residency(path))

# read with F_NOCACHE, 8 threads, 0.7MB pieces
fd=os.open(path,os.O_RDONLY); fcntl.fcntl(fd,FNC,1)
q=queue.Queue(); [q.put(i) for i in range(N//655360)]
lock=threading.Lock(); tot=[0]
def rd():
    while True:
        try: i=q.get_nowait()
        except queue.Empty: break
        b=os.pread(fd,655360,(i*655360)%N)
        with lock: tot[0]+=len(b)
t0=time.perf_counter(); ths=[threading.Thread(target=rd) for _ in range(8)]
for t in ths:t.start()
for t in ths:t.join()
dt=time.perf_counter()-t0
print(f'read {tot[0]/1e9:.3f} GB in {dt:.3f}s = {tot[0]/dt/1e9:.2f} GB/s')
print('after F_NOCACHE read residency %:',residency(path,fd))
os.close(fd)
# try global nocache on original
o=os.open(path,os.O_RDONLY)
try:
    fcntl.fcntl(o,F_GLOBAL_NOCACHE,1)
    print('F_GLOBAL_NOCACHE supported')
except OSError as e:
    print('F_GLOBAL_NOCACHE unsupported',e)
os.close(o)
