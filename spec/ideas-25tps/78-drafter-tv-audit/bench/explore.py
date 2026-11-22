"""Spec 78 exploration: understand the draft dump layout and the join.

Read-only. Run with: python3 -I bench/explore.py
numpy is injected explicitly because -I drops the user site-packages dir.
"""
import json
import os
import struct
import sys

sys.path.insert(0, "/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages")
import numpy as np

DATA = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
REC = 25880
DREC = 1364

meta = json.load(open(os.path.join(DATA, "index.json")))
print("index:", {k: meta[k] for k in ("version", "magic", "record_bytes", "topk", "total_records")})

# chunk header
with open(os.path.join(DATA, "chunk-00000.bin"), "rb") as f:
    hdr = f.read(64)
print("chunk hdr fields:", struct.unpack("<8I", hdr[:32]))

# read committed decode records: (req,pos)->(tok, tids, tprobs)
dt = np.dtype({"names": ["req", "pos", "tok", "stage", "tk", "tp"],
               "formats": ["<u8", "<u8", "<u4", "<u2", ("<u4", (32,)), ("<f4", (32,))],
               "offsets": [0, 8, 16, 20, 25624, 25752], "itemsize": REC})
committed = {}
n_prefill = n_decode = 0
a = np.memmap(os.path.join(DATA, "chunk-00000.bin"), dtype=dt, mode="r", offset=64, shape=(6275,))
for i in range(len(a)):
    if int(a["stage"][i]) == 1:
        n_decode += 1
        committed[(int(a["req"][i]), int(a["pos"][i]))] = (
            int(a["tok"][i]), a["tk"][i].copy(), a["tp"][i].copy())
    else:
        n_prefill += 1
del a
print("decode records", n_decode, "prefill", n_prefill, "unique (req,pos)", len(committed))

# draft cycles
cycles = []
with open(os.path.join(DATA, "draft_reference.bin"), "rb") as f:
    f.read(64)
    for _ in range(3154):
        raw = f.read(DREC)
        req, apos, cc = struct.unpack_from("<QQI", raw, 0)
        c = np.frombuffer(raw[20:468], dtype="<u4").reshape(7, 16).astype(np.int64)
        l = np.frombuffer(raw[468:916], dtype="<f4").reshape(7, 16).astype(np.float64)
        q = np.frombuffer(raw[916:1364], dtype="<f4").reshape(7, 16).astype(np.float64)
        cycles.append((int(req), int(apos), c, l, q))
print("cycles", len(cycles), "reqs", len(set(x[0] for x in cycles)))
print("cand_cnt checks:", set(struct.unpack_from("<I", open(os.path.join(DATA, "draft_reference.bin"), "rb").read(64 + 16), 16)))

# sanity: candidate ordering and q sums
is_argmax = 0
qsum = []
for (_, _, c, l, q) in cycles[:500]:
    for t in range(7):
        is_argmax += int(c[t][0] == c[t][np.argmax(q[t])])
        qsum.append(q[t].sum())
print("c0 == argmax q:", is_argmax, "/", 500 * 7, " q sums min/max", min(qsum), max(qsum))

# join: committed tokens after apos
have_all = 0
comm_lens = []
reach = [0] * 8
greedy_acc = [0] * 8
alpha1_all = []
for (req, apos, c, l, q) in cycles:
    toks = []
    for t in range(7):
        if (req, apos + 1 + t) not in committed:
            break
        toks.append(committed[(req, apos + 1 + t)][0])
    comm_lens.append(len(toks))
    if len(toks) == 7:
        have_all += 1
    for t in range(7):
        if t < len(toks):
            reach[t + 1] += 1
            if toks[t] == c[t][0]:
                greedy_acc[t + 1] += 1
    # alpha1 naive
    tid, tp = committed.get((req, apos + 1), (None, None))[1:]
    if tp is not None:
        pmap = {int(x): float(v) for x, v in zip(tid, tp) if v > 0}
        a1 = sum(min(pmap.get(int(x), 0.0), float(v)) for x, v in zip(c[0], q[0]))
        alpha1_all.append(a1)
print("cycles with all 7 committed:", have_all)
print("committed length histogram:", {k: comm_lens.count(k) for k in range(8)})
print("reach per pos:", reach[1:])
print("greedy acc per pos:", greedy_acc[1:])
print("greedy acc rate per pos:", [round(greedy_acc[k] / reach[k], 4) for k in range(1, 8)])
print("alpha1 naive mean:", float(np.mean(alpha1_all)), "n", len(alpha1_all), "median", float(np.median(alpha1_all)))

# check p sums at position 1
psum = []
for (req, apos, c, l, q) in cycles[:500]:
    rec = committed.get((req, apos + 1))
    if rec is not None:
        psum.append(float(rec[2].sum()))
print("p(top32) sum min/max:", min(psum), max(psum))
