#!/usr/bin/env python3
"""R3c: prove msync(MS_INVALIDATE) on a never-faulted mmap evicts pages that
were loaded by pread through a DIFFERENT fd (the engine's real read path).
Scratch file only.
"""
import ctypes, fcntl, json, os

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                      ctypes.c_int, ctypes.c_int, ctypes.c_int64]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
PAGE = os.sysconf("SC_PAGE_SIZE")
MAP_SHARED, PROT_READ, MS_INVALIDATE, F_NOCACHE = 1, 1, 0x2, 48
path = "/Users/zayaantaha/Library/Caches/k73-r3c/big.bin"
size = 896 * 1024
fd_file = os.open(path, os.O_RDONLY)   # pread fd, engine-like
fd_pread = os.open(path, os.O_RDONLY)  # cached fd
fd_nc = os.open(path, os.O_RDONLY)    # will set F_NOCACHE
fcntl.fcntl(fd_nc, F_NOCACHE, 1)
# This mapping is NEVER read through; it exists only as an msync/mincore handle.
a = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd_file, 4 * 1024 * 1024)
assert a not in (None, 0, -1, 2**64 - 1)


def inc():
    v = (ctypes.c_char * (size // PAGE))()
    assert libc.mincore(a, size, v) == 0
    return sum(1 for i in range(size // PAGE) if v[i][0] & 1), size // PAGE


steps = []
steps.append(("initial (never touched)",) + inc())
os.pread(fd_pread, size, 4 * 1024 * 1024)         # cached pread, NOT via mapping
steps.append(("after cached pread via other fd",) + inc())
rc = libc.msync(a, size, MS_INVALIDATE)
steps.append(("after msync(MS_INVALIDATE) on unused mapping",) + inc())
os.pread(fd_nc, size, 4 * 1024 * 1024)            # F_NOCACHE pread
steps.append(("after F_NOCACHE pread via other fd",) + inc())
os.pread(fd_pread, size, 4 * 1024 * 1024)         # cached pread again
steps.append(("after cached pread again",) + inc())
rc2 = libc.msync(a, size, MS_INVALIDATE)
steps.append(("after second msync(MS_INVALIDATE)",) + inc())

libc.munmap(a, size)
for f in (fd_file, fd_pread, fd_nc):
    os.close(f)
print(json.dumps(dict(rc=[rc, rc2], steps=steps), indent=2))
