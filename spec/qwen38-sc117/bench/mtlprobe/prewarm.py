#!/usr/bin/env python3
"""Pre-compile metallib kernels into the system Metal cache, W parallel long-lived children, no kills
(a killed compile is not cached). Usage: prewarm.py PROBE LIB NAMES.txt OUT.tsv [--workers W]"""
import subprocess, sys, threading
probe, lib, names_file, out = sys.argv[1:5]
w = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 8
names = [n for n in open(names_file).read().split() if n]
shards = [names[i::w] for i in range(w)]
lock = threading.Lock(); f = open(out, 'a'); done = [0]
def run(shard):
    p = subprocess.Popen([probe, lib, '--stdin'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.stdin.write('\n'.join(shard) + '\n'); p.stdin.close()
    for line in p.stdout:
        if line.startswith('START '):
            continue
        with lock:
            f.write(line); f.flush(); done[0] += 1
    p.wait()
ts = [threading.Thread(target=run, args=(s,)) for s in shards]
[t.start() for t in ts]; [t.join() for t in ts]
print('done', done[0], 'of', len(names))
