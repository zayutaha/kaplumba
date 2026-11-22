"""Training/eval samples from the SPDF/SPDR dump (no target model load).

A sample is one (cycle, position) pair: the captured target context features,
the 8-row draft block input, the stored 16 unary logits and candidate ids, the
verifier's post-filter p restricted to those candidates, and the committed
target token.  Batching is single-cycle (the draft context length varies); use
gradient accumulation in train.py for a larger effective batch.
"""
import json
import os
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from config import DFlash2Config
from dump import SPDFDump, SPDRDump
from gguf_embed import GgufEmbedding, bf16_round


@dataclass
class Sample:
    req: int
    apos: int
    position: int
    features: np.ndarray      # [L, 5*2560] float32 (bf16-rounded)
    block: np.ndarray         # [8, 2560] float32 (bf16-rounded)
    unary: np.ndarray         # [16] float32
    cands: np.ndarray         # [16] int64
    pred: int                 # predecessor token id
    p: np.ndarray             # [16] float32, target p on candidates
    target_token: int
    valid: bool

    def mx_batch(self):
        return {
            "features": mx.array(self.features[None], dtype=mx.bfloat16),
            "block": mx.array(self.block[None], dtype=mx.bfloat16),
            "unary": mx.array(self.unary[None]),
            "cands": mx.array(self.cands[None], dtype=mx.int32),
            "pred": mx.array(np.array([self.pred], dtype=np.int32)),
            "p": mx.array(self.p[None]),
            "target_token": mx.array(np.array([self.target_token], dtype=np.int32)),
            "pos": self.position,
        }


class DraftDataset:
    def __init__(self, dump_dir, gguf_path, cfg=None, embed=None):
        self.cfg = cfg or DFlash2Config.from_dir()
        self.spdf = SPDFDump(dump_dir)
        self.dr = SPDRDump(dump_dir)
        self.embed = embed or GgufEmbedding(gguf_path)
        self.lo = {}
        for r, p in self.spdf._index:
            self.lo.setdefault(r, 10 ** 9)
            self.lo[r] = min(self.lo[r], p)

    def make_split(self, seed=0, val_frac=0.1, out=None):
        if out and os.path.exists(out):
            return json.load(open(out))
        reqs = sorted({int(r) for r in self.dr.req})
        rng = np.random.default_rng(seed)
        rng.shuffle(reqs)
        nv = max(1, int(round(len(reqs) * val_frac)))
        split = {"seed": seed, "val": sorted(reqs[:nv]), "train": sorted(reqs[nv:])}
        if out:
            json.dump(split, open(out, "w"), indent=1)
        return split

    def sample_meta(self, req_ids=None, positions=(0, 1, 2)):
        """Lightweight (cycle, position) index; does NOT materialise features."""
        rs = set(req_ids) if req_ids is not None else None
        out = []
        for ci in range(self.dr.n):
            req = int(self.dr.req[ci])
            if rs is not None and req not in rs:
                continue
            apos = int(self.dr.anchor[ci])
            for t in positions:
                key = (req, apos + 1 + t)
                if key in self.spdf._index:
                    out.append((ci, t))
        return out

    def build(self, ci, t):
        """Build ONE Sample (features/embeddings) on demand, keeping RAM bounded."""
        req, apos = int(self.dr.req[ci]), int(self.dr.anchor[ci])
        cands, logits = self.dr.candidates[ci], self.dr.logits[ci]
        pos = np.arange(max(self.lo[req], 1), apos + 1, dtype=np.int64)
        feat = bf16_round(self.spdf.features(req, pos).reshape(-1, 5 * self.cfg.hidden_size))
        anchor_tok = self.spdf.record(req, apos).token
        emb = bf16_round(self.embed.read_rows(
            np.array([anchor_tok] + [self.cfg.mask_token_id] * 7)).reshape(8, self.cfg.hidden_size))
        r = self.spdf.record(req, apos + 1 + t)
        mp = {int(tok): float(p) for tok, p in zip(r.target_ids, r.target_probs)}
        p = np.array([mp.get(int(c), 0.0) for c in cands[t]], dtype=np.float32)
        if t == 0:
            pred = anchor_tok
        elif (req, apos + t) in self.spdf._index:
            pred = self.spdf.record(req, apos + t).token
        else:
            pred = int(cands[t - 1][int(np.argmax(self.dr.q[ci, t - 1]))])
        return Sample(req, apos, t, feat, emb, logits[t], cands[t], pred,
                      p, r.token, bool(p.sum() > 1e-6))

    def samples(self, req_ids=None, positions=(0,)):
        """Yield Samples lazily (one at a time)."""
        for ci, t in self.sample_meta(req_ids, positions):
            s = self.build(ci, t)
            if s.valid:
                yield s
