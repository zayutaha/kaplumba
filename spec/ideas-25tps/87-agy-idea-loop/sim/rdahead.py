import ctypes, os, random, sys, time, subprocess, fcntl
F_RDAHEAD=45
libc=ctypes.CDLL(None,use_errno=True)
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_char_p]
PG=16384
path=sys.argv[1]; arm=sys.argv[2]; seed=int(sys.argv[3]); N=int(sys.argv[4]); piece=int(sys.argv[5])
sz=os.path.getsize(path)
def resident():
    fd=os.open(path,os.O_RDONLY); a=libc.mmap(None,sz,1,1,fd,0); n=(sz+PG-1)//PG
    v=ctypes.create_string_buffer(n); libc.mincore(a,sz,v); libc.munmap(a,sz); os.close(fd)
    return sum(1 for x in v.raw if x&1)*PG
def diskmb():
    out=subprocess.run(['iostat','-Id','-c','1','disk0'],capture_output=True,text=True).stdout.split()
    return float(out[-1])  # MB transferred total
rng=random.Random(seed)
offs=[rng.randrange(0,(sz-piece)//PG)*PG for _ in range(N)]
fd=os.open(path,os.O_RDONLY)
fcntl.fcntl(fd,F_RDAHEAD,1 if arm=='on' else 0)
r0=resident(); d0=diskmb(); t=time.time()
buf=bytearray(piece)
for o in offs: os.preadv(fd,[buf],o)
dt=time.time()-t; d1=diskmb(); r1=resident()
req=N*piece/1e6
print(f"arm={arm} req={req:.1f}MB resident_grew={(r1-r0)/1e6:.1f}MB disk_read={d1-d0:.1f}MB time={dt:.2f}s rate={req/dt/1000:.2f}GB/s")
