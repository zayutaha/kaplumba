"""Spec 78 exploration 3: per-request / per-position temperature character."""
import json
import os
import struct
import sys
from collections import defaultdict

sys.path.insert(0, "/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages")
import numpy as np

DATA = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
REC = 25880
DREC = 1364
dt = np.dtype({"names": ["req", "pos", "tok", "stage", "tk", "tp"],
               "formats": ["<u8", "<u8", "<u4", "<u2", ("<u4", (32,)), ("<f4", (32,))],
               "offsets": [0, 8, 16, 20, 25624, 25752], "itemsize": REC})
committed = {}
a = np.memmap(os.path.join(DATA, "chunk-00000.bin"), dtype=dt, mode="r", offset=64, shape=(6275,))
for i in range(len(a)):
    if int(a["stage"][i]) == 1:
        committed[(int(a["req"][i]), int(a["pos"][i]))] = (int(a["tok"][i]), a["tk"][i].copy(), a["tp"][i].copy())
del a
cycles = []
with open(os.path.join(DATA, "draft_reference.bin"), "rb") as f:
    f.read(64)
    for _ in range(3154):
        raw = f.read(DREC)
        req, apos = struct.unpack_from("<QQ", raw, 0)
        c = np.frombuffer(raw[20:468], dtype="<u4").reshape(7, 16).astype(np.int64)
        l = np.frombuffer(raw[468:916], dtype="<f4").reshape(7, 16).astype(np.float64)
        q = np.frombuffer(raw[916:1364], dtype="<f4").reshape(7, 16).astype(np.float64)
        cycles.append((int(req), int(apos), c, l, q))

byreq = defaultdict(list)
for cy in cycles:
    byreq[cy[0]].append(cy)
print("per-request: ncycles, q onehot frac, p onehot frac, alpha1 mean")
for req in sorted(byreq):
    qs, ps, a1 = [], [], []
    for (r, apos, c, l, q) in byreq[req]:
        rec = committed.get((r, apos + 1))
        if rec is None:
            continue
        qs.append(float(q[0].max() >= 1 - 1e-6))
        ps.append(float(rec[2].max() >= 1 - 1e-6))
        pmap = {int(x): float(v) for x, v in zip(rec[1], rec[2]) if v > 0}
        a1.append(sum(min(pmap.get(int(x), 0.0), float(v)) for x, v in zip(c[0], q[0])))
    print(f"  req {req:>3}: n={len(qs):>4} q1hot={np.mean(qs):.3f} p1hot={np.mean(ps):.3f} a1={np.mean(a1):.3f}")

print("\nper-position: q onehot frac, p onehot frac")
for t in range(7):
    qs, ps = [], []
    for (req, apos, c, l, q) in cycles:
        rec = committed.get((req, apos + 1 + t))
        if rec is None:
            continue
        qs.append(float(q[t].max() >= 1 - 1e-6))
        ps.append(float(rec[2].max() >= 1 - 1e-6))
    print(f"  pos {t+1}: n={len(qs)} q1hot={np.mean(qs):.3f} p1hot={np.mean(ps):.3f}")

# q-token vs c0 vs committed
qt_is_c0 = qt_is_comm = c0_is_comm = 0
n = 0
for (req, apos, c, l, q) in cycles:
    rec = committed.get((req, apos + 1))
    if rec is None:
        continue
    qt = c[0][int(np.argmax(q[0]))]
    qt_is_c0 += int(qt == c[0][0])
    qt_is_comm += int(qt == rec[0])
    c0_is_comm += int(c[0][0] == rec[0])
    n += 1
print(f"\nq-token == c0: {qt_is_c0}/{n}; q-token == committed: {qt_is_comm}/{n}; c0 == committed: {c0_is_comm}/{n}")
