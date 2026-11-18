#!/usr/bin/env python3
import argparse, csv, ctypes, ctypes.util, hashlib, json, math, os, struct, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TYPES = {18: ("IQ3_XXS", 256, 98), 20: ("IQ4_NL", 32, 18), 23: ("IQ2_S", 256, 82)}
FIELDS = {
    "IQ2_S": [(2, 64, "grid"), (64, 16, "high"), (80, 2, "scale")],
    "IQ3_XXS": [(0, 2, "base_fp16"), (2, 96, "grid")],
    "IQ4_NL": [(0, 2, "base_fp16"), (2, 16, "codes")],
}

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

def skip_val(f, t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes:
        f.seek(sizes[t], 1)
    elif t == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        for _ in range(n): skip_val(f, et)

def parse_tensors(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF": raise RuntimeError("not GGUF")
        version, nt, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            read_str(f); t = struct.unpack("<I", f.read(4))[0]; skip_val(f, t)
        recs = []
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q"*nd, f.read(8*nd))
            typ, off = struct.unpack("<IQ", f.read(12))
            recs.append((name, dims, typ, off))
        data_base = (f.tell() + 31) & ~31
    return version, data_base, recs

def entropy(b):
    n = len(b)
    if not n: return 0.0
    return -sum((c/n) * math.log2(c/n) for c in Counter(b).values())

class AppleCodec:
    def __init__(self):
        lib = ctypes.CDLL("/usr/lib/libcompression.dylib")
        fn = lib.compression_encode_buffer
        dn = lib.compression_decode_buffer
        u8p = ctypes.POINTER(ctypes.c_ubyte)
        for x in (fn, dn):
            x.argtypes = [u8p, ctypes.c_size_t, u8p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]
            x.restype = ctypes.c_size_t
        self.enc, self.dec = fn, dn
        self.alg = {"lz4": 0x100, "lzfse": 0x801, "zlib": 0x205, "lzma": 0x306}
    def roundtrip(self, data, name):
        src = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        out = (ctypes.c_ubyte * (len(data) + len(data)//4 + 4096))()
        n = self.enc(out, len(out), src, len(data), None, self.alg[name])
        if not n: raise RuntimeError("compression failed")
        dec = (ctypes.c_ubyte * len(data))()
        m = self.dec(dec, len(data), out, n, None, self.alg[name])
        ok = m == len(data) and bytes(dec) == data
        bad = bytearray(data); bad[len(bad)//2] ^= 1
        badsrc = (ctypes.c_ubyte * len(bad)).from_buffer_copy(bad)
        badout = (ctypes.c_ubyte * (len(bad) + len(bad)//4 + 4096))()
        bn = self.enc(badout, len(badout), badsrc, len(bad), None, self.alg[name])
        baddec = (ctypes.c_ubyte * len(data))()
        bm = self.dec(baddec, len(data), badout, bn, None, self.alg[name])
        caught = not (bm == len(data) and bytes(baddec) == data)
        return n, ok, caught

def shuffle(data, width=8):
    n = len(data) // width * width
    return b"".join(data[i::width] for i in range(width)) + data[n:]

def sample_bytes(path, tensors, base, cap):
    out, picked, total = [], [], 0
    for name, dims, typ, off in tensors:
        if typ not in TYPES or "blk." not in name: continue
        try: layer = int(name.split("blk.", 1)[1].split(".", 1)[0])
        except Exception: continue
        if layer % 4: continue
        _, block, bsz = TYPES[typ]
        n = math.prod(dims) // block * bsz
        take = min(n, cap-total)
        if take <= 0: break
        with open(path, "rb", buffering=0) as f:
            f.seek(base + off); b = f.read(take)
        out.append((TYPES[typ][0], name, b)); picked.append((name, TYPES[typ][0], len(b)))
        total += len(b)
    return out, picked

def read_ceiling(path, total_gb, with_decode):
    size = os.stat(path).st_size
    sizes = [65536, 262144, 1048576, 4194304]
    threads = [1, 4, 8, 16, 32, 64]
    rows = []
    codec = AppleCodec() if with_decode else None
    decode_data = os.urandom(1024*1024)
    stop = threading.Event()
    def decoder():
        src = (ctypes.c_ubyte * len(decode_data)).from_buffer_copy(decode_data)
        enc = (ctypes.c_ubyte * (len(decode_data) + 8192))()
        n = codec.enc(enc, len(enc), src, len(decode_data), None, codec.alg["lzfse"])
        dst = (ctypes.c_ubyte * len(decode_data))()
        while not stop.is_set():
            codec.dec(dst, len(decode_data), enc, n, None, codec.alg["lzfse"])
    for req in sizes:
        for nt in threads:
            count = max(1, int(total_gb*1024**3 // (len(sizes)*len(threads)*req)))
            stride = req * nt
            def worker(tid):
                fd = os.open(path, os.O_RDONLY)
                try:
                    try: fcntl = __import__("fcntl"); fcntl.fcntl(fd, 48, 1)
                    except Exception: pass
                    buf = bytearray(req); got = 0
                    for j in range(count):
                        off = ((tid + j*nt) * stride) % max(req, size-req)
                        got += os.preadv(fd, [buf], off) if hasattr(os, "preadv") else len(os.pread(fd, req, off))
                    return got
                finally: os.close(fd)
            th = threading.Thread(target=decoder) if with_decode else None
            if th: th.start()
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=nt) as ex: got = sum(ex.map(worker, range(nt)))
            elapsed = time.perf_counter()-t0
            stop.set()
            if th: th.join(); stop.clear()
            rows.append((req, nt, got, elapsed, got/elapsed/1e9))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--out", default="out")
    ap.add_argument("--read-gb", type=float, default=20)
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    _, base, tensors = parse_tensors(args.model)
    samples, picked = sample_bytes(args.model, tensors, base, int(1.5*1024**3))
    (out/"tensor_selection.csv").write_text("name,type,bytes\n" + "".join(f"{n},{t},{b}\n" for n,t,b in picked))
    codec = AppleCodec()
    crows = []
    erows = []
    for typ, name, data in samples:
        bsz = next(v[2] for v in TYPES.values() if v[0] == typ)
        for start, ln, fld in FIELDS[typ]:
            vals = bytearray()
            for block_start in range(0, len(data) - bsz + 1, bsz):
                vals.extend(data[block_start + start:block_start + start + ln])
            erows.append((typ, fld, entropy(vals), len(vals)))
        for chunk in (65536, 262144, 1048576):
            for mode in ("raw", "shuffle"):
                use = data if mode == "raw" else shuffle(data)
                for alg in codec.alg:
                    n, ok, caught = codec.roundtrip(use[:chunk], alg)
                    crows.append((typ, name, chunk, mode, alg, len(use[:chunk]), n, len(use[:chunk])/n, ok, caught))
    with open(out/"entropy.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["type","field","entropy_bits","bytes"]); w.writerows(erows)
    with open(out/"codecs.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["type","tensor","chunk","mode","codec","input","output","ratio","roundtrip","sabotage_caught"]); w.writerows(crows)
    rr = read_ceiling(args.model, args.read_gb, False) + read_ceiling(args.model, args.read_gb, True)
    with open(out/"ssd.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["request_bytes","threads","bytes","seconds","GBps","decoder"]); w.writerows([r+("no",) for r in rr[:len(rr)//2]]+[r+("yes",) for r in rr[len(rr)//2:]])
    mix=defaultdict(int)
    for typ,_,b in picked: mix[typ]+=b
    best={}
    for typ in mix:
        q=[r for r in crows if r[0]==typ and r[2]==1048576 and r[3]=="shuffle" and r[8]]
        best[typ]=min(q,key=lambda r:r[7]) if q else None
    report={"model":args.model,"sample_bytes":sum(mix.values()),"mixture_bytes":dict(mix),"best":best}
    (out/"assay.json").write_text(json.dumps(report,indent=2,default=str))
    print(json.dumps(report,indent=2,default=str))

if __name__ == "__main__": main()
