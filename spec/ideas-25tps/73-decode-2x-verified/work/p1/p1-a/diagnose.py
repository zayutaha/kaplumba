#!/usr/bin/env python3
"""Diagnose WHY B is faster: locality vs read size vs page-cache residency."""
import os,pickle,fcntl,ctypes,ctypes.util,sys
sys.path.insert(0,os.path.dirname(__file__))
from replay import load_trace,group_visits,replay,pct,open_nc

CACHE="/Users/zayaantaha/Library/Caches/k73-p1"
AP=os.path.join(CACHE,'k73-Aprime.bin'); BP=os.path.join(CACHE,'k73-B.bin')
P=16384
libc=ctypes.CDLL(ctypes.util.find_library('c'))
libc.mmap.restype=ctypes.c_void_p
libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_long]
libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte)]
libc.mincore.restype=ctypes.c_int
def residency(path):
    fd=os.open(path,os.O_RDONLY); fcntl.fcntl(fd,48,1); sz=os.fstat(fd).st_size
    a=libc.mmap(None,sz,1,1,fd,0); v=(ctypes.c_ubyte*((sz+P-1)//P))()
    r=libc.mincore(ctypes.c_void_p(a),sz,v); libc.munmap(ctypes.c_void_p(a),sz); os.close(fd)
    return None if r else 100.0*sum(x&1 for x in v)/len(v)

def main():
    d=pickle.load(open(os.path.join(CACHE,'k73-offsets.pkl'),'rb'))
    geom,aoff,boff=d['geom'],d['aoff'],d['boff']; blocks=d['BLOCKS']
    starts=load_trace(blocks); groups=group_visits(starts)
    merged=[g for g in groups if len(g)==3]
    print('Aprime residency %:',round(residency(AP),3))
    print('B      residency %:',round(residency(BP),3))
    afd=open_nc(AP); bfd=open_nc(BP)
    other={b:blocks[(blocks.index(b)+1)%len(blocks)] for b in blocks}
    far2={b:blocks[(blocks.index(b)+2)%len(blocks)] for b in blocks}

    sub = merged[:6000]
    def specs(mode):
        out=[]
        for g in sub:
            ms=sorted([starts[i] for i in g],key=lambda x:x['p'])
            if mode=='B_one':
                off=min(boff[(m['b'],m['p'],m['e'])] for m in ms)
                ln=sum(geom[(m['b'],m['p'],m['e'])][1] for m in ms)
                out.append((bfd,off,ln))
            elif mode=='B_adjacent3':
                for m in ms:
                    out.append((bfd,boff[(m['b'],m['p'],m['e'])],geom[(m['b'],m['p'],m['e'])][1]))
            elif mode=='B_far3':
                # same 3 projected piece sizes, but gate/up/down pulled from 3
                # different blocks -> ~2 GB apart (tensor-major-like scattering)
                for m in ms:
                    bb = m['b'] if m['p']==0 else (other[m['b']] if m['p']==1 else far2[m['b']])
                    out.append((bfd,boff[(bb,m['p'],m['e'])],geom[(bb,m['p'],m['e'])][1]))
            elif mode=='A3':
                for m in ms:
                    out.append((afd,aoff[(m['b'],m['p'],m['e'])],geom[(m['b'],m['p'],m['e'])][1]))
        return out
    # one full pass is ~80 GB; use first 6000 merged groups (~12 GB) for speed
    for mode in ['A3','B_one','B_adjacent3','B_far3','A3','B_one']:
        r=replay(specs(mode),7)
        print(f'{mode:12s} bytes={r["bytes"]/1e9:7.3f} GB reads={r["n"]:6d} '
              f'GB/s={r["gbps_busy"]:.3f} lat_p50={pct(r["lat"],.5)*1e3:.3f}ms')
    os.close(afd);os.close(bfd)

if __name__=='__main__': main()
