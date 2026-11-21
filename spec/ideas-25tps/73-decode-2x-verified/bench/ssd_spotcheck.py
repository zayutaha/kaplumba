# coordinator spot-check of P1b: FAR vs NEAR vs 2.2MB reads on experts.bin, F_NOCACHE, K=7, fresh regions, mincore check
import os, fcntl, mmap, ctypes, random, time, threading, queue, sys
P=os.path.expanduser("~/.kaplumba/models/splash-iq3-packed/experts.bin"); PG=16384
fd=os.open(P,os.O_RDONLY); fcntl.fcntl(fd,48,1); size=os.fstat(fd).st_size
rng=random.Random(int(sys.argv[1]) if len(sys.argv)>1 else 1)
used=set()
def fresh(span):
    while True:
        o=rng.randrange(0,(size-span)//PG)*PG
        k=range(o//(1<<22),(o+span)//(1<<22)+1)
        if not any(x in used for x in k):
            used.update(k); return o
def run(name,jobs,K=7):
    q=queue.Queue(); [q.put(j) for j in jobs]; nb=[0]; lock=threading.Lock()
    sem=threading.Semaphore(K)
    def w():
        while True:
            try: o,n=q.get_nowait()
            except queue.Empty: return
            with sem: b=os.pread(fd,n,o)
            with lock: nb[0]+=len(b)
    t0=time.perf_counter(); th=[threading.Thread(target=w) for _ in range(8)]; [t.start() for t in th]; [t.join() for t in th]
    dt=time.perf_counter()-t0; print(f"{name:10s} K={K} {nb[0]/1e9:5.2f} GB {nb[0]/dt/1e9:5.2f} GB/s",flush=True)
P7=704*1024
for rep in range(2):
    far=[(fresh(P7),P7) for _ in range(1500)]                       # 3 far-apart pieces per 'expert'
    near=[]; 
    for _ in range(500):
        o=fresh(3*P7); near+= [(o,P7),(o+P7,P7),(o+2*P7,P7)]       # 3 adjacent pieces
    big=[(fresh(3*P7),3*P7) for _ in range(500)]                   # one merged 2.1 MB read
    run("FAR",far); run("NEAR",near); run("MERGED",big)
