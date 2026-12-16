#!/usr/bin/env python3
"""Compile every kernel of a metallib, one long-lived child; a kernel silent for --timeout s is
recorded as TIMEOUT, the child is killed and restarted after it.
Usage: run_probe.py PROBE_BIN LIB OUT.tsv [--timeout S] [--start NAME]"""
import os, select, subprocess, sys, time
probe, lib, out = sys.argv[1:4]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
timeout = float(arg('--timeout', 60))
names = subprocess.run([probe, lib, '--list'], capture_output=True, text=True, check=True).stdout.split()
i = names.index(arg('--start', names[0]))
with open(out, 'a') as f:
    while i < len(names):
        p = subprocess.Popen([probe, lib, '--stdin'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        p.stdin.write(('\n'.join(names[i:]) + '\n').encode()); p.stdin.close()
        fd, buf, cur, t0, eof = p.stdout.fileno(), b'', None, time.time(), False
        while not eof:
            r, _, _ = select.select([fd], [], [], 2)
            if r:
                chunk = os.read(fd, 65536)
                if not chunk:
                    eof = True
                buf += chunk
                while b'\n' in buf:
                    line, buf = buf.split(b'\n', 1); line = line.decode().strip()
                    if line.startswith('START '):
                        cur, t0 = line[6:], time.time(); continue
                    f.write(line + '\n'); f.flush(); i += 1; cur = None
                    parts = line.split()
                    if parts[-1] not in ('OK', 'SKIP') or float(parts[1]) > 5000:
                        print(line, flush=True)
            if cur and time.time() - t0 > timeout:
                p.kill(); p.wait()
                msg = f'{cur} {1000*timeout:.0f} TIMEOUT'; f.write(msg + '\n'); f.flush(); print(msg, flush=True)
                i += 1; break
        if eof:
            p.wait()
            if cur is None and i < len(names):  # child ended without output for remaining names
                i = len(names)
print('done', len(names), flush=True)
