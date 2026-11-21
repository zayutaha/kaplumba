#!/usr/bin/env python3
"""R3c focused timing: cost of msync(MS_INVALIDATE) at various range sizes,
and F_NOCACHE admission residency, with repetitions. Scratch file only.
"""
import ctypes, errno, fcntl, json, os, statistics, time

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                      ctypes.c_int, ctypes.c_int, ctypes.c_int64]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
PAGE = os.sysconf("SC_PAGE_SIZE")
MAP_SHARED, PROT_READ, PROT_WRITE = 1, 1, 2
MS_INVALIDATE = 0x2
F_NOCACHE = 48


def mm(fd, n, prot=PROT_READ | PROT_WRITE, off=0):
    a = libc.mmap(None, n, prot, MAP_SHARED, fd, off)
    assert a not in (None, 0, -1, 2**64 - 1), errno.errorcode.get(ctypes.get_errno())
    return a


def resid(a, n):
    v = (ctypes.c_char * (n // PAGE))()
    assert libc.mincore(a, n, v) == 0
    return sum(1 for i in range(n // PAGE) if v[i][0] & 1), n // PAGE


def main():
    path = "/Users/zayaantaha/Library/Caches/k73-r3c/big.bin"
    fd = os.open(path, os.O_RDWR)
    out = {"page": PAGE, "file": path}
    rows = []
    for size in (PAGE, 896 * 1024, 2100 * 1024, 8 * 1024 * 1024, 32 * 1024 * 1024):
        size = ((size + PAGE - 1) // PAGE) * PAGE
        a = mm(fd, size)
        b = (ctypes.c_char * size).from_address(a)
        ts, drops = [], []
        for rep in range(15):
            for i in range(0, size, PAGE):
                b[i]  # fault in
            before, np = resid(a, size)
            t0 = time.perf_counter_ns()
            rc = libc.msync(a, size, MS_INVALIDATE)
            ts.append((time.perf_counter_ns() - t0) / 1000.0)  # us
            after, _ = resid(a, size)
            drops.append(100.0 * (before - after) / max(before, 1))
        libc.munmap(a, size)
        rows.append(dict(bytes=size, pages=size // PAGE, rc=rc,
                         median_us=round(statistics.median(ts), 3),
                         min_us=round(min(ts), 3), max_us=round(max(ts), 3),
                         median_us_per_MB=round(statistics.median(ts) / (size / 1e6), 3),
                         median_us_per_page=round(statistics.median(ts) / (size // PAGE), 3),
                         drop_pct_min=min(drops), drop_pct_max=max(drops)))
    out["msync_ms_invalidate"] = rows

    # F_NOCACHE admission with reps; clear with MS_INVALIDATE before each read
    nc = []
    fd_nc = os.open(path, os.O_RDONLY)
    fd_cc = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd_nc, F_NOCACHE, 1)
    fcntl.fcntl(fd_cc, F_NOCACHE, 0)
    for label, f in (("F_NOCACHE=1", fd_nc), ("F_NOCACHE=0 control", fd_cc)):
        for size in (896 * 1024, 2100 * 1024):
            size = ((size + PAGE - 1) // PAGE) * PAGE
            ts2, res2 = [], []
            for rep in range(8):
                off = (rep * 3 * 1024 * 1024) % (32 * 1024 * 1024 - size)
                a = mm(fd, size, PROT_READ, off=off)
                libc.msync(a, size, MS_INVALIDATE)
                t0 = time.perf_counter_ns()
                os.pread(f, size, off)
                ts2.append((time.perf_counter_ns() - t0) / 1000.0)
                inc, np = resid(a, size)
                res2.append(100.0 * inc / max(np, 1))
                libc.munmap(a, size)
            nc.append(dict(call=label, size=size, pages=size // PAGE,
                           median_read_us=round(statistics.median(ts2), 3),
                           median_read_us_per_MB=round(statistics.median(ts2) / (size / 1e6), 3),
                           residency_pct_min=min(res2), residency_pct_max=max(res2),
                           residency_all=res2))
    out["nocache"] = nc
    os.close(fd_nc); os.close(fd_cc); os.close(fd)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
