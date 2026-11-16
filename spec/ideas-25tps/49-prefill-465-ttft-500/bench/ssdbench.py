#!/usr/bin/env python3
"""SSD read ceiling on the packed expert file (F_NOCACHE, no page cache). usage: ssdbench.py [threads] [seconds]
modes: rand2m = random expert-sized (2.2 MB) reads; seq = consecutive experts in 8 MB reads (what an expert-major
subset of adjacent experts issues); seqbig = 32 MB reads. Reports GB/s. Run only with no model process alive."""
import os, sys, time, threading, random, fcntl
F = os.path.expanduser("~/.kaplumba/models/splash-iq3-packed/experts.bin")
th = int(sys.argv[1]) if len(sys.argv) > 1 else 8; secs = float(sys.argv[2]) if len(sys.argv) > 2 else 8
size = os.path.getsize(F); EXP = 2211840
def bench(name, chunk, mode):
    fd = os.open(F, os.O_RDONLY); fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
    done = [0] * th; stop = time.time() + secs; buf_len = chunk
    def work(i):
        rnd = random.Random(i * 7919 + 1); n = 0
        pos = rnd.randrange(0, size - 64 * 1024 * 1024) // 16384 * 16384
        while time.time() < stop:
            if mode == "rand": pos = rnd.randrange(0, size // EXP - 2) * EXP
            elif pos + chunk >= size: pos = 0
            n += len(os.pread(fd, chunk, pos))
            if mode != "rand": pos += chunk
        done[i] = n
    ts = [threading.Thread(target=work, args=(i,)) for i in range(th)]
    t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; dt = time.time() - t0
    print(f"{name}: threads={th} chunk={chunk>>10}KB {sum(done)/dt/1e9:.2f} GB/s", flush=True)
    os.close(fd)
bench("rand2m", EXP, "rand"); bench("seq8m", 8 << 20, "seq"); bench("seq32m", 32 << 20, "seq")
