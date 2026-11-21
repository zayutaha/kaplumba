#!/usr/bin/env python3
"""Overwrite A' using the SAME 8-thread scattered 0.7MB write pattern as B,
so A' and B are equally fresh and equally fragmented. Controls the
'fresh file / SLC / write-pattern' confound."""
import os, pickle, fcntl, threading, queue

CACHE="/Users/zayaantaha/Library/Caches/k73-p1"
BIN="/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin"
AP=os.path.join(CACHE,'k73-Aprime.bin')
FNC=48; NTH=8
d=pickle.load(open(os.path.join(CACHE,'k73-offsets.pkl'),'rb'))
aoff=d['aoff']; geom=d['geom']

rfd=os.open(BIN,os.O_RDONLY); fcntl.fcntl(rfd,FNC,1)
wfd=os.open(AP,os.O_WRONLY|os.O_CREAT|os.O_TRUNC); fcntl.fcntl(wfd,FNC,1)

# Write every projection piece separately, in the same interleaved order B used.
items=[]
for (b,p,e),off in geom.items():
    items.append((aoff[(b,p,e)], off[0], off[1]))
q=queue.Queue()
for it in items: q.put(it)
def wr():
    while True:
        try: dst,src,ln=q.get_nowait()
        except queue.Empty: break
        data=os.pread(rfd,ln,src); assert len(data)==ln
        o=0
        while o<ln: o+=os.pwrite(wfd,data[o:],dst+o)
ths=[threading.Thread(target=wr) for _ in range(NTH)]
for t in ths:t.start()
for t in ths:t.join()
os.close(rfd); os.close(wfd)
print('rewrote Aprime with',len(items),'scattered pieces, size',os.path.getsize(AP))
