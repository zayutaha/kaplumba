#!/usr/bin/env python3
"""Spec 82: free the expert bytes of the target GGUF shard 1 that the packed file already holds.

The packed index (experts.idx: src_gguf_offset packed_offset bytes) is keyed by GGUF file offsets,
so the GGUF must keep its layout. Instead of writing a new file we punch holes (APFS F_PUNCHHOLE)
over the expert ranges: same logical size and offsets, ~50 GB less on disk. Reads of a hole return
zeros, so the engine must never read an expert from the GGUF (it logs "lookup missed" if it does).

usage: holes82.py verify    # offline: coverage + byte equality + sha256 of the shard (writes STATE)
       holes82.py punch     # needs a passing verify record for the unchanged file
       holes82.py restore   # copies every expert range back from experts.bin, checks the sha256
       holes82.py status
       holes82.py selftest  # punch/restore on a scratch file in the scratch dir
"""
import fcntl, hashlib, json, os, struct, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_list

HOME = os.path.expanduser("~")
GGUF = f"{HOME}/.kaplumba/models/splash-iq3-abliterated/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"
PACK = f"{HOME}/.kaplumba/models/splash-iq3-packed/experts"
STATE = f"{HOME}/.kaplumba/models/splash-iq3-abliterated/IQ3_S/holes82.json"
F_PUNCHHOLE = 99      # <sys/fcntl.h>
FS_BLOCK = 4096       # APFS block; holes must be block aligned
CHUNK = 64 << 20


def load_idx(prefix):
    out = []
    with open(prefix + ".idx") as f:
        for line in f:
            s, d, n = map(int, line.split())
            out.append((s, d, n))
    out.sort()
    return out


def merge(ranges):
    m = []
    for a, b in sorted(ranges):
        if m and a <= m[-1][1]:
            m[-1][1] = max(m[-1][1], b)
        else:
            m.append([a, b])
    return m


def expert_ranges(path):
    _, ts = gguf_list.parse(path)
    return merge([(t["start"], t["start"] + t["bytes"]) for t in ts if "_exps" in t["name"]])


def file_id(path):
    st = os.stat(path)
    return dict(size=st.st_size, mtime=st.st_mtime_ns, ino=st.st_ino)


def verify(gguf=GGUF, pack=PACK, state=STATE):
    idx = load_idx(pack)
    exp = expert_ranges(gguf)
    cov = merge([(s, s + n) for s, _, n in idx])
    assert cov == exp, f"index coverage != expert tensors: {len(cov)} vs {len(exp)} ranges"
    for (s, _, n), (s2, _, _) in zip(idx, idx[1:]):
        assert s + n <= s2, f"overlapping index entries at {s}"
    h = hashlib.sha256()
    t0 = time.time()
    bad = 0
    with open(gguf, "rb") as g, open(pack + ".bin", "rb") as p:
        j = 0
        pos = 0
        size = os.path.getsize(gguf)
        while pos < size:
            buf = g.read(CHUNK)
            h.update(buf)
            end = pos + len(buf)
            while j < len(idx) and idx[j][0] + idx[j][2] <= pos:
                j += 1
            k = j
            while k < len(idx) and idx[k][0] < end:
                s, d, n = idx[k]
                a, b = max(s, pos), min(s + n, end)
                p.seek(d + (a - s))
                if p.read(b - a) != buf[a - pos:b - pos]:
                    bad += 1
                    print("MISMATCH entry", s, file=sys.stderr)
                k += 1
            pos = end
    assert bad == 0, f"{bad} expert ranges differ from experts.bin"
    rec = dict(verified=True, sha256=h.hexdigest(), file=file_id(gguf), entries=len(idx),
               expert_bytes=sum(b - a for a, b in exp), ranges=exp, punched=False, seconds=round(time.time() - t0, 1))
    json.dump(rec, open(state, "w"), indent=1)
    print(f"VERIFY OK entries={len(idx)} expert_bytes={rec['expert_bytes']} sha256={rec['sha256']} {rec['seconds']}s")
    return rec


def punch(gguf=GGUF, state=STATE):
    rec = json.load(open(state))
    assert rec["verified"] and not rec["punched"], "needs an unpunched verify record"
    assert rec["file"] == file_id(gguf), "file changed since verify; re-run verify"
    fd = os.open(gguf, os.O_RDWR)
    freed = 0
    try:
        for a, b in rec["ranges"]:
            a2 = (a + FS_BLOCK - 1) // FS_BLOCK * FS_BLOCK
            b2 = b // FS_BLOCK * FS_BLOCK
            if b2 > a2:
                fcntl.fcntl(fd, F_PUNCHHOLE, struct.pack("<IIqq", 0, 0, a2, b2 - a2))
                freed += b2 - a2
        os.fsync(fd)
    finally:
        os.close(fd)
    rec["punched"] = True
    rec["punched_bytes"] = freed
    rec["file_after_punch"] = file_id(gguf)
    json.dump(rec, open(state, "w"), indent=1)
    print(f"PUNCHED {freed} bytes")


def restore(gguf=GGUF, pack=PACK, state=STATE):
    rec = json.load(open(state))
    idx = load_idx(pack)
    with open(gguf, "r+b") as g, open(pack + ".bin", "rb") as p:
        for s, d, n in idx:
            p.seek(d)
            g.seek(s)
            g.write(p.read(n))
        g.flush()
        os.fsync(g.fileno())
    h = hashlib.sha256()
    with open(gguf, "rb") as g:
        for buf in iter(lambda: g.read(CHUNK), b""):
            h.update(buf)
    ok = h.hexdigest() == rec["sha256"]
    print("RESTORE", "OK sha256 matches" if ok else "FAILED sha256 differs")
    if ok:
        rec["punched"] = False
        rec["file"] = file_id(gguf)
        json.dump(rec, open(state, "w"), indent=1)
    return ok


def status(gguf=GGUF, state=STATE):
    st = os.stat(gguf)
    print(f"logical={st.st_size} on_disk={st.st_blocks * 512}")
    if os.path.exists(state):
        r = json.load(open(state))
        print({k: r[k] for k in ("verified", "punched", "sha256") if k in r})


def selftest():
    """A tiny fake GGUF-like file: punch a range, check zeros + disk usage, restore, check hash."""
    d = os.environ.get("SCRATCH", "/tmp")
    f = os.path.join(d, "holes82-selftest.bin")
    data = os.urandom(8 << 20)
    open(f, "wb").write(data)
    before = os.stat(f).st_blocks * 512
    fd = os.open(f, os.O_RDWR)
    fcntl.fcntl(fd, F_PUNCHHOLE, struct.pack("<IIqq", 0, 0, 1 << 20, 4 << 20))
    os.fsync(fd)
    os.close(fd)
    got = open(f, "rb").read()
    after = os.stat(f).st_blocks * 512
    assert len(got) == len(data), "logical size changed"
    assert got[(1 << 20):(5 << 20)] == bytes(4 << 20), "hole is not zero"
    assert got[:1 << 20] == data[:1 << 20] and got[5 << 20:] == data[5 << 20:], "bytes outside the hole changed"
    assert before - after >= (4 << 20) - FS_BLOCK, f"disk usage did not drop ({before} -> {after})"
    with open(f, "r+b") as g:
        g.seek(1 << 20)
        g.write(data[1 << 20:5 << 20])
    assert open(f, "rb").read() == data, "restore failed"
    os.remove(f)
    print(f"SELFTEST OK on_disk {before} -> {after} -> restored")


if __name__ == "__main__":
    {"verify": verify, "punch": punch, "restore": restore, "status": status, "selftest": selftest}[sys.argv[1]]()
