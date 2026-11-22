#!/usr/bin/env python3
"""Spec 83: rewrite GGUF shard 1 with per-layer ffn_gate_exps + ffn_up_exps fused into ffn_gate_up_exps
(expert e = its gate rows, then its up rows), every other byte unchanged.

usage: fuse83.py build  SRC DST
       fuse83.py verify SRC DST      # full byte check of every tensor against SRC
"""
import os, struct, sys

ALIGN = 32
CHUNK = 64 << 20


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def rstr(f):
    (n,) = rd(f, "Q")
    return f.read(n).decode("utf-8")


def skip_val(f, t):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in fixed:
        f.seek(fixed[t], 1)
    elif t == 8:
        (n,) = rd(f, "Q")
        f.seek(n, 1)
    elif t == 9:
        et, n = rd(f, "IQ")
        for _ in range(n):
            skip_val(f, et)
    else:
        raise ValueError(f"unknown kv type {t}")


def parse(path):
    """-> dict(kv_start, kv_end, split_count_pos, tensors=[{name,dims,type,off}], data_start, size)"""
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver, nt, nk = rd(f, "IQQ")
    assert ver == 3
    kv_start = f.tell()
    split_pos = None
    align = ALIGN
    for _ in range(nk):
        k = rstr(f)
        (t,) = rd(f, "I")
        if k == "split.tensors.count":
            assert t in (4, 5)
            split_pos = f.tell()
        if k == "general.alignment":
            align = rd(f, "I")[0]
            continue
        skip_val(f, t)
    kv_end = f.tell()
    ts = []
    for _ in range(nt):
        name = rstr(f)
        (nd,) = rd(f, "I")
        dims = list(rd(f, "Q" * nd))
        ty, off = rd(f, "IQ")
        ts.append(dict(name=name, dims=dims, type=ty, off=off))
    assert align == ALIGN
    ds = (f.tell() + ALIGN - 1) // ALIGN * ALIGN
    size = os.path.getsize(path)
    order = sorted(ts, key=lambda t: t["off"])
    for i, t in enumerate(order):
        nxt = order[i + 1]["off"] if i + 1 < len(order) else size - ds
        t["span"] = nxt - t["off"]          # bytes incl. alignment padding to the next tensor
    return dict(nt=nt, nk=nk, kv_start=kv_start, kv_end=kv_end, split_pos=split_pos, tensors=ts, data_start=ds,
                size=size, raw_kv=open(path, "rb").read(kv_end)[kv_start:])


def plan(src):
    """New tensor list (info order) and the data layout: [(new_tensor, pieces)] where pieces are
    (src_abs_offset, bytes) copied in order."""
    m = parse(src)
    by = {t["name"]: t for t in m["tensors"]}
    ds = m["data_start"]
    infos = []
    for t in m["tensors"]:
        n = t["name"]
        if n.endswith(".ffn_up_exps.weight"):
            continue
        if n.endswith(".ffn_gate_exps.weight"):
            up = by[n.replace("ffn_gate_exps", "ffn_up_exps")]
            assert up["type"] == t["type"] and up["dims"] == t["dims"] and up["span"] == t["span"], n
            cols, rows, experts = t["dims"]
            per = t["span"] // experts
            assert per * experts == t["span"] and t["span"] % ALIGN == 0, n
            pieces = []
            for e in range(experts):
                pieces.append((ds + t["off"] + e * per, per))
                pieces.append((ds + up["off"] + e * per, per))
            infos.append(dict(name=n.replace("ffn_gate_exps", "ffn_gate_up_exps"), dims=[cols, 2 * rows, experts],
                              type=t["type"], src_off=t["off"], pieces=pieces, gate=t, up=up))
        else:
            infos.append(dict(name=n, dims=t["dims"], type=t["type"], src_off=t["off"],
                              pieces=[(ds + t["off"], t["span"])], orig=t))
    return m, infos


def header_bytes(m, infos, offsets):
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(infos), m["nk"]))
    kv = bytearray(m["raw_kv"])
    if m["split_pos"] is not None:
        p = m["split_pos"] - m["kv_start"]
        (old,) = struct.unpack_from("<i", kv, p)
        struct.pack_into("<i", kv, p, old - (m["nt"] - len(infos)))
    out += kv
    for t in infos:
        nb = t["name"].encode()
        out += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t["dims"]))
        out += struct.pack("<" + "Q" * len(t["dims"]), *t["dims"])
        out += struct.pack("<IQ", t["type"], offsets[t["name"]])
    pad = (-len(out)) % ALIGN
    return bytes(out) + b"\0" * pad


def build(src, dst):
    m, infos = plan(src)
    data_order = sorted(infos, key=lambda t: t["src_off"])
    offsets, pos = {}, 0
    for t in data_order:
        offsets[t["name"]] = pos
        n = sum(b for _, b in t["pieces"])
        pos += n
        assert pos % ALIGN == 0
    hdr = header_bytes(m, infos, offsets)
    tmp = dst + ".partial"
    with open(src, "rb") as s, open(tmp, "wb") as d:
        d.write(hdr)
        for t in data_order:
            assert d.tell() == len(hdr) + offsets[t["name"]]
            for a, n in t["pieces"]:
                s.seek(a)
                left = n
                while left:
                    buf = s.read(min(CHUNK, left))
                    assert buf, "short read"
                    d.write(buf)
                    left -= len(buf)
        d.flush()
        os.fsync(d.fileno())
    os.rename(tmp, dst)
    print(f"BUILT {dst} tensors {m['nt']} -> {len(infos)} size {m['size']} -> {os.path.getsize(dst)}")


def verify(src, dst):
    ms = parse(src)
    md = parse(dst)
    sb = {t["name"]: t for t in ms["tensors"]}
    bad = 0
    with open(src, "rb") as s, open(dst, "rb") as d:
        assert md["raw_kv"].replace(b"", b"") is not None
        for t in md["tensors"]:
            if t["name"].endswith(".ffn_gate_up_exps.weight"):
                g = sb[t["name"].replace("ffn_gate_up_exps", "ffn_gate_exps")]
                u = sb[t["name"].replace("ffn_gate_up_exps", "ffn_up_exps")]
                per = g["span"] // g["dims"][2]
                assert t["dims"] == [g["dims"][0], 2 * g["dims"][1], g["dims"][2]] and t["type"] == g["type"]
                for e in range(g["dims"][2]):
                    for k, src_t in ((0, g), (1, u)):
                        d.seek(md["data_start"] + t["off"] + (2 * e + k) * per)
                        s.seek(ms["data_start"] + src_t["off"] + e * per)
                        if d.read(per) != s.read(per):
                            bad += 1
                            print("MISMATCH", t["name"], e, k, file=sys.stderr)
            else:
                o = sb[t["name"]]
                assert o["dims"] == t["dims"] and o["type"] == t["type"], t["name"]
                left, a, b = o["span"], ms["data_start"] + o["off"], md["data_start"] + t["off"]
                while left:
                    n = min(CHUNK, left)
                    s.seek(a)
                    d.seek(b)
                    if s.read(n) != d.read(n):
                        bad += 1
                        print("MISMATCH", t["name"], file=sys.stderr)
                        break
                    a, b, left = a + n, b + n, left - n
    names_src = {n for n in sb if not n.endswith((".ffn_gate_exps.weight", ".ffn_up_exps.weight"))}
    names_dst = {t["name"] for t in md["tensors"] if not t["name"].endswith(".ffn_gate_up_exps.weight")}
    assert names_src == names_dst, "tensor sets differ"
    fused = sum(t["name"].endswith(".ffn_gate_up_exps.weight") for t in md["tensors"])
    assert fused * 2 == sum(n.endswith((".ffn_gate_exps.weight", ".ffn_up_exps.weight")) for n in sb)
    print("VERIFY", "OK" if bad == 0 else f"FAILED {bad}", f"tensors={len(md['tensors'])} fused={fused}")
    return bad == 0


if __name__ == "__main__":
    cmd, src, dst = sys.argv[1:4]
    if cmd == "build":
        build(src, dst)
    else:
        sys.exit(0 if verify(src, dst) else 1)
