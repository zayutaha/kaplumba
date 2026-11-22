#!/usr/bin/env python3
"""spec 75 / T4 Part B sidecar: sample OS page-cache residency of experts.bin with mincore.

The file is mapped PROT_READ and never read: mincore reports residency without faulting pages in.
Every INTERVAL seconds it writes one zlib-compressed packed bitmap 
to resident/<n>.zlib (one byte per page, 0/1) and one line to samples.jsonl with the clock (CLOCK_UPTIME_RAW ns, the same clock as
the engine slot trace timestamp_ns) and the resident byte count. Stops when STOP exists.

usage: sidecar.py OUTDIR [INTERVAL_S]
"""
import ctypes, json, os, sys, time, zlib

PATH = "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin"
PAGE = 16384  # mincore granularity on this box is the 16 KiB Apple page
PROT_READ, MAP_SHARED = 1, 1

libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mincore.restype = ctypes.c_int
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


LOWBIT = bytes(b & 1 for b in range(256))


def uptime_ns():
    return time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)


def main():
    out = sys.argv[1]
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    os.makedirs(os.path.join(out, "resident"), exist_ok=True)
    fd = os.open(PATH, os.O_RDONLY)
    size = os.fstat(fd).st_size
    addr = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
    if addr is None or addr == ctypes.c_void_p(-1).value:
        raise SystemExit("mmap failed errno=%d" % ctypes.get_errno())
    npages = (size + PAGE - 1) // PAGE
    vec = ctypes.create_string_buffer(npages)
    log = open(os.path.join(out, "samples.jsonl"), "a")
    log.write(json.dumps(dict(event="start", size=size, npages=npages, interval_s=interval,
                              uptime_ns=uptime_ns())) + "\n"); log.flush()
    i = 0
    stop = os.path.join(out, "STOP")
    while not os.path.exists(stop):
        t = uptime_ns()
        if libc.mincore(addr, size, vec) != 0:
            raise SystemExit("mincore failed errno=%d" % ctypes.get_errno())
        raw = vec.raw
        low = raw.translate(LOWBIT)           # one byte per page: 0 or 1 (C-speed)
        nres = low.count(1)
        z = zlib.compress(low, 1)             # run-length friendly; decode with zlib + page i = byte i
        with open(os.path.join(out, "resident", "%05d.zlib" % i), "wb") as fh:
            fh.write(z)
        log.write(json.dumps(dict(event="sample", i=i, uptime_ns=t, resident_pages=nres,
                                  resident_bytes=nres * PAGE, zbytes=len(z))) + "\n"); log.flush()
        i += 1
        time.sleep(interval)
    log.write(json.dumps(dict(event="stop", samples=i, uptime_ns=uptime_ns())) + "\n")
    libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
    os.close(fd)


if __name__ == "__main__":
    main()
