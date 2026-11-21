#!/usr/bin/env python3
"""R3c: can an UNPRIVILEGED macOS process evict specific FILE pages?

Tiny tests on a scratch file only. No model, no engine, no build.
Uses ctypes into libSystem; measures residency with mincore before/after each call.

Usage:
  python3 r3c_probe.py --dir /Users/zayaantaha/Library/Caches/k73-r3c
"""
import argparse
import ctypes
import errno
import fcntl
import json
import os
import time

# ---- libSystem bindings -----------------------------------------------------
libc = None
for _p in (None, "/usr/lib/libSystem.dylib", "/usr/lib/libSystem.B.dylib"):
    try:
        libc = ctypes.CDLL(_p, use_errno=True)
        libc.mincore  # probe
        break
    except Exception:
        libc = None
assert libc is not None, "libSystem not found"

libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                      ctypes.c_int, ctypes.c_int, ctypes.c_int64]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
libc.mincore.restype = ctypes.c_int
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.madvise.restype = ctypes.c_int
libc.posix_madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.posix_madvise.restype = ctypes.c_int
libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.msync.restype = ctypes.c_int

PAGE = os.sysconf("SC_PAGE_SIZE")
if PAGE <= 0:
    PAGE = 16384  # measured: sysctl -n hw.pagesize

PROT_READ, PROT_WRITE = 0x01, 0x02
MAP_SHARED = 0x01

# sys/mman.h (MacOSX27.0.sdk/usr/include/sys/mman.h:203-221)
POSIX_MADV_NORMAL, POSIX_MADV_RANDOM, POSIX_MADV_SEQUENTIAL = 0, 1, 2
POSIX_MADV_WILLNEED, POSIX_MADV_DONTNEED = 3, 4
MADV_FREE = 5
MADV_FREE_REUSABLE, MADV_FREE_REUSE, MADV_CAN_REUSE = 7, 8, 9
MS_ASYNC, MS_INVALIDATE, MS_SYNC = 0x0001, 0x0002, 0x0010
MS_KILLPAGES, MS_DEACTIVATE = 0x0004, 0x0008  # mman.h:190-191

# sys/fcntl.h (MacOSX27.0.sdk/usr/include/sys/fcntl.h:248-264)
F_FLUSH_DATA, F_RDAHEAD, F_NOCACHE, F_FULLFSYNC, F_GLOBAL_NOCACHE = 40, 45, 48, 51, 55

MINCORE_INCORE = 0x1
MINCORE_MODIFIED = 0x4 | 0x10


def cerrno():
    e = ctypes.get_errno()
    return e, errno.errorcode.get(e, str(e))


def mmap_file(fd, length, prot):
    a = libc.mmap(None, length, prot, MAP_SHARED, fd, 0)
    if a in (None, 0, -1, 2**64 - 1):
        raise OSError(*cerrno())
    return a


def resid(addr, length):
    n = length // PAGE
    vec = (ctypes.c_char * n)()
    rc = libc.mincore(addr, length, vec)
    if rc != 0:
        raise OSError(*cerrno())
    inc = sum(1 for i in range(n) if vec[i][0] & MINCORE_INCORE)
    mod = sum(1 for i in range(n) if vec[i][0] & MINCORE_MODIFIED)
    return inc, mod, n


def fault(addr, length, buf):
    """Touch one byte per page; returns time_ns."""
    t0 = time.perf_counter_ns()
    s = 0
    for i in range(0, length, PAGE):
        s += buf[i][0]
    return time.perf_counter_ns() - t0, s


def check_data(buf, length):
    # file was written with data[i] = i % 256
    for i in (0, PAGE, length // 2, length - PAGE):
        if buf[i] != bytes([i % 256]):
            return False
    return True


def timed(fn):
    t0 = time.perf_counter_ns()
    rc = fn()
    return time.perf_counter_ns() - t0, rc


def run_case(name, addr, length, buf, fn, fd=None):
    fault(addr, length, buf)  # make resident
    b_inc, b_mod, npages = resid(addr, length)
    mt0 = os.fstat(fd).st_mtime_ns if fd is not None else None
    ns, rc = timed(fn)
    err = ""
    if rc != 0:
        e, en = cerrno()
        err = "%d/%s" % (e, en)
    a_inc, a_mod, _ = resid(addr, length)
    mt1 = os.fstat(fd).st_mtime_ns if fd is not None else None
    rns, _ = fault(addr, length, buf)  # cost to bring back what was dropped
    ok = check_data(buf, length)  # sample integrity vs known write pattern
    mb = length / 1e6
    rec = dict(
        call=name, rc=rc, errno=err,
        pages=npages, before_inc=b_inc, after_inc=a_inc,
        before_mod=b_mod, after_mod=a_mod,
        call_us_per_MB=round(ns / 1000.0 / mb, 3),
        refault_us_per_MB=round(rns / 1000.0 / mb, 3),
        mtime_changed=(None if mt0 is None else mt1 != mt0),
        data_ok=ok,
    )
    rec["dropped_pct"] = round(100.0 * (b_inc - a_inc) / max(b_inc, 1), 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--size-mb", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)
    path = os.path.join(args.dir, "big.bin")
    length = args.size_mb * 1024 * 1024
    assert length % PAGE == 0

    data = (bytes(range(256)) * ((length // 256) + 1))[:length]
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, data)
    os.fsync(fd)

    out = dict(machine=dict(page=PAGE, size_mb=args.size_mb, path=path))
    results = []

    # ---- writable MAP_SHARED mapping: the main matrix -----------------------
    a = mmap_file(fd, length, PROT_READ | PROT_WRITE)
    buf = (ctypes.c_char * length).from_address(a)
    w = lambda n, fn: run_case(n, a, length, buf, fn, fd=fd)

    results.append(w("CONTROL madvise(MADV_NORMAL=0)",
                     lambda: libc.madvise(a, length, POSIX_MADV_NORMAL)))
    results.append(w("CONTROL madvise(MADV_WILLNEED=3)",
                     lambda: libc.madvise(a, length, POSIX_MADV_WILLNEED)))
    results.append(w("SABOTAGE madvise(bogus=999)",
                     lambda: libc.madvise(a, length, 999)))
    results.append(w("madvise(MADV_DONTNEED=4)",
                     lambda: libc.madvise(a, length, POSIX_MADV_DONTNEED)))
    results.append(w("posix_madvise(POSIX_MADV_DONTNEED=4)",
                     lambda: libc.posix_madvise(a, length, POSIX_MADV_DONTNEED)))
    results.append(w("madvise(MADV_FREE=5)",
                     lambda: libc.madvise(a, length, MADV_FREE)))
    results.append(w("madvise(MADV_FREE_REUSABLE=7)",
                     lambda: libc.madvise(a, length, MADV_FREE_REUSABLE)))
    # MADV_FREE_REUSE after REUSABLE: measured separately (not an eviction call)
    fault(a, length, buf)
    results.append(dict(call="madvise(MADV_FREE_REUSE=8) after REUSABLE",
                        rc=libc.madvise(a, length, MADV_FREE_REUSE),
                        errno=cerrno()[1],
                        after_inc=resid(a, length)[0],
                        note="restores usability; not an eviction"))
    results.append(w("madvise(MADV_CAN_REUSE=9)",
                     lambda: libc.madvise(a, length, MADV_CAN_REUSE)))
    results.append(w("msync(MS_INVALIDATE=0x2) rw",
                     lambda: libc.msync(a, length, MS_INVALIDATE)))
    results.append(w("msync(MS_KILLPAGES=0x4) rw",
                     lambda: libc.msync(a, length, MS_KILLPAGES)))
    results.append(w("msync(MS_DEACTIVATE=0x8) rw",
                     lambda: libc.msync(a, length, MS_DEACTIVATE)))
    results.append(w("msync(MS_INVALIDATE|MS_SYNC=0x12) rw",
                     lambda: libc.msync(a, length, MS_INVALIDATE | MS_SYNC)))
    libc.munmap(a, length)

    # ---- read-only MAP_SHARED mapping (as the assignment asks) --------------
    ro = mmap_file(fd, length, PROT_READ)
    robuf = (ctypes.c_char * length).from_address(ro)
    r = lambda n, fn: run_case(n, ro, length, robuf, fn, fd=fd)
    results.append(r("msync(MS_INVALIDATE=0x2) READ-ONLY mmap",
                     lambda: libc.msync(ro, length, MS_INVALIDATE)))
    results.append(r("msync(MS_KILLPAGES=0x4) READ-ONLY mmap",
                     lambda: libc.msync(ro, length, MS_KILLPAGES)))
    results.append(r("madvise(MADV_DONTNEED=4) READ-ONLY mmap",
                     lambda: libc.madvise(ro, length, POSIX_MADV_DONTNEED)))
    libc.munmap(ro, length)

    # ---- fd-based calls -----------------------------------------------------
    a = mmap_file(fd, length, PROT_READ)
    fbuf = (ctypes.c_char * length).from_address(a)
    results.append(run_case("fcntl(F_FLUSH_DATA=40)", a, length, fbuf,
                            lambda: fcntl.fcntl(fd, F_FLUSH_DATA, 0), fd=fd))
    results.append(run_case("fcntl(F_FULLFSYNC=51)", a, length, fbuf,
                            lambda: fcntl.fcntl(fd, F_FULLFSYNC, 0), fd=fd))
    libc.munmap(a, length)

    # ---- F_NOCACHE admission: does a read leave pages resident? -------------
    # Establish a clean (all-nonresident) base with the best drop call found.
    a = mmap_file(fd, length, PROT_READ)
    fbuf = (ctypes.c_char * length).from_address(a)
    fault(a, length, fbuf)
    rc = libc.msync(a, length, MS_INVALIDATE)
    base_inc = resid(a, length)[0]
    nc = dict(base_inc_after_MS_INVALIDATE=base_inc, pages=length // PAGE, clear_rc=rc)
    fd_nc = os.open(path, os.O_RDONLY)
    fd_cc = os.open(path, os.O_RDONLY)

    def pread_case(label, f, size, off):
        size = ((size + PAGE - 1) // PAGE) * PAGE  # mincore needs page multiples
        # clear the target region first
        libc.msync(a + off, size, MS_INVALIDATE)
        before = resid(a + off, size)[0]
        t0 = time.perf_counter_ns()
        got = os.pread(f, size, off)
        ns = time.perf_counter_ns() - t0
        after, _, npg = resid(a + off, size)
        return dict(call=label, bytes=len(got), pages=npg,
                    before_inc=before, after_inc=after,
                    resident_pct=round(100.0 * after / max(npg, 1), 1),
                    read_us_per_MB=round(ns / 1000.0 / (size / 1e6), 3))

    fcntl.fcntl(fd_nc, F_NOCACHE, 1)
    fcntl.fcntl(fd_cc, F_NOCACHE, 0)
    P7 = 896 * 1024   # 56 pages at 16 KiB -- expert projection size, P1b: 0% resident
    P21 = 2100 * 1024  # 131 pages -- P1b: 52.6% resident
    nc["cases"] = [
        pread_case("F_NOCACHE=1 pread 896 KiB", fd_nc, P7, 0),
        pread_case("F_NOCACHE=1 pread 2.1 MiB", fd_nc, P21, 4 * 1024 * 1024),
        pread_case("F_NOCACHE=0 pread 896 KiB (control)", fd_cc, P7, 8 * 1024 * 1024),
        pread_case("F_NOCACHE=0 pread 2.1 MiB (control)", fd_cc, P21, 12 * 1024 * 1024),
    ]
    os.close(fd_nc)
    os.close(fd_cc)
    libc.munmap(a, length)

    # ---- selective (sub-range) eviction + cost at expert-piece granularity --
    aw = mmap_file(fd, length, PROT_READ | PROT_WRITE)
    wbuf = (ctypes.c_char * length).from_address(aw)
    fault(aw, length, wbuf)
    sel = {}
    T = 896 * 1024                # 56 pages: one expert projection, P0 FACTS.md:157
    off = 8 * 1024 * 1024
    b_t = resid(aw + off, T)[0]
    b_n = resid(aw + off + T, T)[0]
    ns, rc = timed(lambda: libc.msync(aw + off, T, MS_INVALIDATE))
    a_t = resid(aw + off, T)[0]
    a_n = resid(aw + off + T, T)[0]
    sel["selective_896KiB_MS_INVALIDATE"] = dict(
        rc=rc, target_before=b_t, target_after=a_t,
        neighbour_before=b_n, neighbour_after=a_n,
        us_total=round(ns / 1000.0, 3), us_per_MB=round(ns / 1000.0 / (T / 1e6), 3))
    # single 16 KiB page
    b1 = resid(aw + 2 * 1024 * 1024, PAGE)[0]
    ns, rc = timed(lambda: libc.msync(aw + 2 * 1024 * 1024, PAGE, MS_INVALIDATE))
    a1 = resid(aw + 2 * 1024 * 1024, PAGE)[0]
    sel["selective_16KiB_MS_INVALIDATE"] = dict(
        rc=rc, before=b1, after=a1, us_total=round(ns / 1000.0, 3))

    # ---- dirty-page side effects -------------------------------------------
    dirty = {}
    for flag, label in ((MS_INVALIDATE, "MS_INVALIDATE"),
                        (MS_INVALIDATE | MS_SYNC, "MS_INVALIDATE|MS_SYNC")):
        p = 16 * 1024 * 1024 if flag == MS_INVALIDATE else 17 * 1024 * 1024
        wbuf[p] = b"\xAA"
        fault(aw + p, PAGE, wbuf)
        m0 = resid(aw + p, PAGE)[1]
        mt0 = os.fstat(fd).st_mtime_ns
        rc = libc.msync(aw + p, PAGE, flag)
        mt1 = os.fstat(fd).st_mtime_ns
        inc = resid(aw + p, PAGE)[0]
        v = wbuf[p]  # re-fault by reading
        dirty[label] = dict(rc=rc, modified_pages_before=m0,
                            mtime_changed=(mt1 != mt0),
                            inc_after=inc, value_after=v.hex())
    libc.munmap(aw, length)

    # ---- F_GLOBAL_NOCACHE: can a file be flushed by fd alone? ---------------
    fault(a_tmp := mmap_file(fd, length, PROT_READ), length,
          (ctypes.c_char * length).from_address(a_tmp))
    g_before = resid(a_tmp, length)[0]
    fcntl.fcntl(fd, F_GLOBAL_NOCACHE, 1)
    g_after = resid(a_tmp, length)[0]
    fcntl.fcntl(fd, F_GLOBAL_NOCACHE, 0)
    g_reset = resid(a_tmp, length)[0]
    out_global = dict(before=g_before, after_set1=g_after, after_reset0=g_reset)
    libc.munmap(a_tmp, length)

    os.close(fd)
    out["nocache"] = nc
    out["selective"] = sel
    out["dirty"] = dirty
    out["global_nocache"] = out_global
    out["results"] = results
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
