"""Spec 78 exploration 5: cycle gap = committed length; validate 'reached' semantics."""
import os
import struct
import sys
from collections import defaultdict

sys.path.insert(0, "/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages")
import numpy as np

DATA = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
DREC = 1364
dt = np.dtype({"names": ["req", "pos", "tok"], "formats": ["<u8", "<u8", "<u4"],
               "offsets": [0, 8, 16], "itemsize": 25880})
committed = {}
a = np.memmap(os.path.join(DATA, "chunk-00000.bin"), dtype=dt, mode="r", offset=64, shape=(6275,))
for i in range(len(a)):
    committed[(int(a["req"][i]), int(a["pos"][i]))] = int(a["tok"][i])
del a

cycles = []
with open(os.path.join(DATA, "draft_reference.bin"), "rb") as f:
    f.read(64)
    for _ in range(3154):
        raw = f.read(DREC)
        req, apos = struct.unpack_from("<QQ", raw, 0)
        c = np.frombuffer(raw[20:468], dtype="<u4").reshape(7, 16).astype(np.int64)
        q = np.frombuffer(raw[916:1364], dtype="<f4").reshape(7, 16).astype(np.float64)
        cycles.append((int(req), int(apos), c, q))

byreq = defaultdict(list)
for cy in cycles:
    byreq[cy[0]].append(cy)

gaps = []
for req, lst in byreq.items():
    lst.sort(key=lambda x: x[1])
    for i, (r, apos, c, q) in enumerate(lst):
        if i + 1 < len(lst):
            gap = lst[i + 1][1] - apos
        else:
            gap = 0
            while (req, apos + 1 + gap) in committed and gap < 7:
                gap += 1
        gaps.append(gap)
gaps = np.array(gaps)
print("gap histogram:", {g: int((gaps == g).sum()) for g in range(1, 8)})
print("reach (gap>=j):", [int((gaps >= j).sum()) for j in range(1, 8)])
print("survival P(gap>=j+1) j=1..:", [round(float((gaps >= j + 1).mean()), 4) for j in range(1, 7)])

# validate: if gap>=2, position1 proposal (q argmax) should equal committed tok@apos+1
ok = tot = 0
for (req, apos, c, q), g in zip(cycles, gaps):
    if g >= 2:
        qt = c[0][int(np.argmax(q[0]))]
        tot += 1
        ok += int(qt == committed.get((req, apos + 1)))
print(f"gap>=2 => q-argmax(pos1)==committed: {ok}/{tot} = {ok/tot:.4f}")
