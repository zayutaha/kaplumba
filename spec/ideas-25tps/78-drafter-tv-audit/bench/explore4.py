"""Spec 78 exploration 4: anchor structure within requests."""
import os
import struct
import sys
from collections import defaultdict

sys.path.insert(0, "/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages")
import numpy as np

DATA = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
DREC = 1364
cycles = []
with open(os.path.join(DATA, "draft_reference.bin"), "rb") as f:
    f.read(64)
    for _ in range(3154):
        raw = f.read(DREC)
        req, apos = struct.unpack_from("<QQ", raw, 0)
        cycles.append((int(req), int(apos)))

byreq = defaultdict(list)
for req, apos in cycles:
    byreq[req].append(apos)
for req in sorted(byreq):
    pos = sorted(byreq[req])
    gaps = [b - a for a, b in zip(pos, pos[1:])]
    print(f"req {req:>2}: n={len(pos):>4} first={pos[0]:>5} last={pos[-1]:>5} "
          f"gap quantiles={np.quantile(gaps,[0,.1,.5,.9,1]).astype(int)} "
          f"gap hist top={dict(sorted({g:gaps.count(g) for g in set(gaps)}.items())[:8])}")

# committed tokens: are they sequential per req from first anchor?
dt = np.dtype({"names": ["req", "pos", "tok"],
               "formats": ["<u8", "<u8", "<u4"], "offsets": [0, 8, 16], "itemsize": 25880})
a = np.memmap(os.path.join(DATA, "chunk-00000.bin"), dtype=dt, mode="r", offset=64, shape=(6275,))
r0 = int(a["req"][0]); p0 = int(a["pos"][0])
print("\nfirst committed record: req", r0, "pos", p0, "tok", int(a["tok"][0]))
recs = defaultdict(list)
for i in range(len(a)):
    recs[int(a["req"][i])].append(int(a["pos"][i]))
for req in sorted(recs):
    pp = sorted(recs[req])
    print(f"req {req:>2}: pos range {pp[0]}..{pp[-1]} n={len(pp)} contiguous={pp==list(range(pp[0],pp[-1]+1))}")
del a
