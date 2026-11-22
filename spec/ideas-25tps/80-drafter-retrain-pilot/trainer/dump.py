"""SPDF/SPDR dump readers (spec 68 tools/verify_dump.py + spec 21 tools/analyze.py).

File formats (read-only; no model load):
  SPDF chunk: 64-byte header, then 25880-byte records. Record layout:
    req u64, pos u64, tok u32, stage u16, res u16,
    features[5,2560] bf16 at byte 24,
    target top-32 token ids u32 at byte 25624, probs f32 at 25752.
  SPDR draft_reference.bin: 64-byte header, then 1364-byte records:
    req u64, anchor_pos u64, cand_cnt u32,
    candidates[7,16] u32 at 20, raw logits[7,16] f32 at 468,
    q[7,16] f32 at 916.
"""
import json
import os
from dataclasses import dataclass

import numpy as np

REC = 25880
DREC = 1364
POSITIONS = 7
CANDIDATES = 16


def bf16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


@dataclass
class DecodeRecord:
    req: int
    pos: int
    token: int
    features: np.ndarray          # float32 [5, 2560] (bf16 bits widened)
    target_ids: np.ndarray        # int64 [32]
    target_probs: np.ndarray      # float32 [32]


@dataclass
class Cycle:
    req: int
    anchor_pos: int
    candidates: np.ndarray        # int64 [7,16]
    logits: np.ndarray            # float32 [7,16]
    q: np.ndarray                 # float32 [7,16]


class SPDFDump:
    def __init__(self, dump_dir):
        self.dir = dump_dir
        self.meta = json.load(open(os.path.join(dump_dir, "index.json")))
        self.dt = np.dtype({
            "names": ["req", "pos", "tok", "stage", "tk", "tp"],
            "formats": ["<u8", "<u8", "<u4", "<u2", ("<u4", (32,)), ("<f4", (32,))],
            "offsets": [0, 8, 16, 20, 25624, 25752], "itemsize": REC})
        self._raw = {}
        self._index = {}          # (req, pos) -> (chunk, row)
        for c in self.meta["chunks"]:
            p = os.path.join(dump_dir, c["name"])
            n = (os.path.getsize(p) - 64) // REC
            arr = np.memmap(p, dtype=self.dt, mode="r", offset=64, shape=(n,))
            self._raw[c["name"]] = arr
            reqs = np.asarray(arr["req"])
            poses = np.asarray(arr["pos"])
            for i in range(n):
                self._index[(int(reqs[i]), int(poses[i]))] = (c["name"], i)

    def __len__(self):
        return sum(len(a) for a in self._raw.values())

    def record(self, req, pos):
        name, i = self._index[(int(req), int(pos))]
        a = self._raw[name][i]
        f = bf16_to_f32(np.frombuffer(a.tobytes()[24:24+12800*2], dtype="<u2"))
        return DecodeRecord(int(a["req"]), int(a["pos"]), int(a["tok"]),
                            f.reshape(5, 2560),
                            np.asarray(a["tk"], dtype=np.int64),
                            np.asarray(a["tp"], dtype=np.float32))

    def features(self, req, positions):
        """Return stacked float32 feature blocks [n, 5, 2560] for positions."""
        out = np.empty((len(positions), 5, 2560), dtype=np.float32)
        for i, p in enumerate(positions):
            out[i] = self.record(req, p).features
        return out

    def decode_records(self):
        for name, arr in self._raw.items():
            stage = np.asarray(arr["stage"])
            for i in np.where(stage == 1)[0]:
                a = arr[i]
                f = bf16_to_f32(np.frombuffer(a.tobytes()[24:24+12800*2], dtype="<u2")).reshape(5, 2560)
                yield DecodeRecord(int(a["req"]), int(a["pos"]), int(a["tok"]), f,
                                   np.asarray(a["tk"], dtype=np.int64),
                                   np.asarray(a["tp"], dtype=np.float32))


class SPDRDump:
    def __init__(self, dump_dir):
        path = os.path.join(dump_dir, "draft_reference.bin")
        self.path = path
        self.n = (os.path.getsize(path) - 64) // DREC
        self.req = np.empty(self.n, dtype=np.uint64)
        self.anchor = np.empty(self.n, dtype=np.uint64)
        self.candidates = np.empty((self.n, POSITIONS, CANDIDATES), dtype=np.int64)
        self.logits = np.empty((self.n, POSITIONS, CANDIDATES), dtype=np.float32)
        self.q = np.empty((self.n, POSITIONS, CANDIDATES), dtype=np.float32)
        with open(path, "rb") as f:
            f.read(64)
            for i in range(self.n):
                r = f.read(DREC)
                self.req[i], self.anchor[i], _ = struct_unpack_qqi(r[:20])
                self.candidates[i] = np.frombuffer(r, dtype="<u4", count=112, offset=20).reshape(7, 16)
                self.logits[i] = np.frombuffer(r, dtype="<f4", count=112, offset=468).reshape(7, 16)
                self.q[i] = np.frombuffer(r, dtype="<f4", count=112, offset=916).reshape(7, 16)

    def cycles(self):
        for i in range(self.n):
            yield Cycle(int(self.req[i]), int(self.anchor[i]), self.candidates[i],
                        self.logits[i], self.q[i])


def struct_unpack_qqi(b):
    import struct
    return struct.unpack("<QQI", b)
