#!/usr/bin/env python3
"""Diagnose NEAR1 49% residency: real page-cache population, or an artifact of
mmap-ing with an F_NOCACHE fd? Compare mincore via normal fd vs F_NOCACHE fd,
after one 2.1 MB F_NOCACHE pread vs three 0.7 MB F_NOCACHE preads."""
import os, fcntl, ctypes, ctypes.util
BIN="/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin"
P=16384; FNC=48; PROT_READ=1; MAP_SHARED=1
libc=ctypes.CDLL(ctypes.util.find_library('c'))
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype=ctypes.c_int

def mincore_fd(fd,off,ln):
    a=libc.mmap(None,ln,PROT_READ,MAP_SHARED,fd,off-(off%P))
    np=(ln+P-1)//P
    v=(ctypes.c_ubyte*np)()
    r=libc.mincore(ctypes.c_void_p(a),ln,v)
    libc.munmap(ctypes.c_void_p(a),ln)
    return None if r else 100.0*sum(x&1 for x in v)/np

def residency_at(off,ln,use_nocache_fd):
    fd=os.open(BIN,os.O_RDONLY)
    if use_nocache_fd: fcntl.fcntl(fd,FNC,1)
    r=mincore_fd(fd,off,ln); os.close(fd); return r

def main():
    sz=os.path.getsize(BIN)
    # pick two fresh 2.1 MB regions far apart, page aligned
    o1=10_000_000_000//P*P; o2=40_000_000_000//P*P; ln=2211840
    fd=os.open(BIN,os.O_RDONLY); fcntl.fcntl(fd,FNC,1)
    print('before: o1 normal=%.1f%% nocache_fd=%.1f%%  o2 normal=%.1f%%'%(
        residency_at(o1,ln,False),residency_at(o1,ln,True),residency_at(o2,ln,False)),flush=True)
    # one 2.1 MB read at o1
    d=os.pread(fd,ln,o1); print('one 2.1MB pread got %d bytes'%len(d),flush=True)
    print('after 2.1MB read o1: normal=%.1f%% nocache_fd=%.1f%%'%(
        residency_at(o1,ln,False),residency_at(o1,ln,True)),flush=True)
    # three 0.7 MB reads at o2
    for k in range(3):
        d=os.pread(fd,ln//3,o2+k*(ln//3))
    print('after 3x0.7MB reads o2: normal=%.1f%% nocache_fd=%.1f%%'%(
        residency_at(o2,ln,False),residency_at(o2,ln,True)),flush=True)
    os.close(fd)

if __name__=='__main__': main()
