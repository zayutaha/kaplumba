#!/usr/bin/env python3
"""Sanity check: confirm mincore() reports a resident page after an in-page write,
and 0 for an untouched page. Uses a tiny scratch file in this job dir only."""
import os, ctypes, ctypes.util
P=4096
libc=ctypes.CDLL(ctypes.util.find_library('c'))
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype=ctypes.c_int
PROT_READ=1; PROT_WRITE=2; MAP_SHARED=1
path=os.path.join(os.path.dirname(__file__),'_mincore_scratch.bin')
fd=os.open(path,os.O_RDWR|os.O_CREAT,0o600); os.ftruncate(fd,4*P)
a=libc.mmap(None,4*P,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0)
v=(ctypes.c_ubyte*4)()
print('before touch:', list(v) if False else '', end='')
libc.mincore(ctypes.c_void_p(a),4*P,v)
print(list(v))
# touch page 1 only
ctypes.memmove(ctypes.c_void_p(a+P), b'X', 1)
libc.mincore(ctypes.c_void_p(a),4*P,v)
print('after touch page 1:', list(v))
libc.munmap(ctypes.c_void_p(a),4*P); os.close(fd); os.unlink(path)
