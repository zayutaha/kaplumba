import ctypes, mmap, os, sys
libc = ctypes.CDLL(None, use_errno=True)
libc.mincore.argtypes=[ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
PG=16384
def resident(path):
    sz=os.path.getsize(path); fd=os.open(path,os.O_RDONLY)
    a=libc.mmap(None,sz,1,1,fd,0)  # PROT_READ, MAP_SHARED
    n=(sz+PG-1)//PG; v=ctypes.create_string_buffer(n)
    libc.mincore(a,sz,v); libc.munmap(a,sz); os.close(fd)
    b=v.raw; c=sum(1 for x in b if x&1)
    return sz, c*PG, b
for p in sys.argv[1:]:
    sz,r,_=resident(p); print(f"{r/1e9:8.3f} GB resident of {sz/1e9:7.2f} GB  {os.path.basename(p)}")
