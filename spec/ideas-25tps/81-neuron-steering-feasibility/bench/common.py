#!/usr/bin/env python3
"""Spec 81 shared data loader + exact draft sampler.

Read-only analysis of ~/.kaplumba/data/draft-proofreader and the DFlash2 safetensors.
No model load, no build, no target model. numpy/torch only.

Provenance / labels used throughout this spec folder:
  MEASURED = read straight from the dump (path:offset cited in report.md)
  DERIVED  = arithmetic over MEASURED arrays (formula stated in report.md)
  GUESS    = estimate with no measurement (only in report.md, labelled)
"""
import json
import os
import struct
import sys

sys.path.insert(0, "/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages")
import numpy as np

DATA = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
CH = os.path.join(DATA, "chunk-00000.bin")
DR = os.path.join(DATA, "draft_reference.bin")
SAFE = os.path.expanduser(
    "~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/model.safetensors"
)
REC, DREC, POS, CAND = 25880, 1364, 7, 16
TEMP, TOP_P, TOP_K, MIN_P = 0.7, 0.8, 20, 0.0  # engine sampling policy (spec 79 r1_selector_check.py:9)


def bf16(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_dump():
    """Return everything needed for the strict R1 join, per position j=1..4.

    Strict rule (spec 78 audit.py:60-81): at position j the cycle is valid iff
    gap >= j, where gap = next_anchor - apos (or consecutive committed records
    for the last cycle of a request). p is the target's post-filter top-32
    distribution at (req, apos+j).
    """
    meta = json.load(open(os.path.join(DATA, "index.json")))
    assert meta["record_bytes"] == REC and meta["topk"] == 32
    nchunk = meta["total_records"]

    # committed records: (req,pos) -> (tok, tk[32], tp[32], feat[12800])
    dt = np.dtype(
        {
            "names": ["req", "pos", "tok", "stage", "res"],
            "formats": ["<u8", "<u8", "<u4", "<u2", (np.uint8, (REC - 24,))],
            "offsets": [0, 8, 16, 20, 24],
            "itemsize": REC,
        }
    )
    a = np.memmap(CH, dtype=dt, mode="r", offset=64, shape=(nchunk,))
    reqs = a["req"].copy()
    poses = a["pos"].copy()
    stages = a["stage"].copy()
    feats = np.empty((nchunk, 12800), dtype=np.float32)
    ids32 = np.empty((nchunk, 32), dtype=np.int64)
    pv32 = np.empty((nchunk, 32), dtype=np.float32)
    toks = a["tok"].copy()
    for i in range(nchunk):
        # inside 'res' (absolute offset 24): feat 0..25600, tk 25600..25728, tp 25728..25856
        feats[i] = bf16(np.frombuffer(a["res"][i][:25600], dtype="<u2"))
        ids32[i] = np.frombuffer(a["res"][i][25600:25728], dtype="<u4")
        pv32[i] = np.frombuffer(a["res"][i][25728:25856], dtype="<f4")
    del a
    committed = {}
    for i in range(nchunk):
        if int(stages[i]) == 1:
            committed[(int(reqs[i]), int(poses[i]))] = i

    # draft reference cycles
    nd = (os.path.getsize(DR) - 64) // DREC
    dreq = np.empty(nd, dtype=np.int64)
    dapos = np.empty(nd, dtype=np.int64)
    cand = np.empty((nd, POS, CAND), dtype=np.int64)
    logit = np.empty((nd, POS, CAND), dtype=np.float32)
    q = np.empty((nd, POS, CAND), dtype=np.float32)
    with open(DR, "rb") as f:
        f.read(64)
        for i in range(nd):
            rr = f.read(DREC)
            dreq[i], dapos[i] = struct.unpack_from("<QQ", rr, 0)
            cand[i] = np.frombuffer(rr[20:468], dtype="<u4").reshape(POS, CAND)
            logit[i] = np.frombuffer(rr[468:916], dtype="<f4").reshape(POS, CAND)
            q[i] = np.frombuffer(rr[916:1364], dtype="<f4").reshape(POS, CAND)

    # gap per cycle (strict validity horizon)
    byreq = {}
    for i in range(nd):
        byreq.setdefault(int(dreq[i]), []).append(i)
    gap = np.zeros(nd, dtype=np.int64)
    for r, lst in byreq.items():
        lst.sort(key=lambda i: dapos[i])
        for k, i in enumerate(lst):
            if k + 1 < len(lst):
                gap[i] = dapos[lst[k + 1]] - dapos[i]
            else:
                g = 0
                while g < POS and (r, int(dapos[i]) + 1 + g) in committed:
                    g += 1
                gap[i] = g

    # anchor feature = feature record at (req, apos+1) = target capture while
    # processing apos, the drafter's input for position 1 (spec 79 probe.py:46,63-72).
    anchor_feat = np.zeros((nd, 12800), dtype=np.float32)
    anchor_tok = np.zeros(nd, dtype=np.int64)
    for i in range(nd):
        rec = committed.get((int(dreq[i]), int(dapos[i]) + 1))
        if rec is not None:
            anchor_feat[i] = feats[rec]
            anchor_tok[i] = int(toks[rec])

    # per position strict arrays
    pos_data = {}
    for j in range(1, POS + 1):
        t = j - 1
        keep = [i for i in range(nd) if gap[i] >= j and (int(dreq[i]), int(dapos[i]) + j) in committed]
        keep = np.array(keep, dtype=np.int64)
        pmat = np.zeros((len(keep), CAND), dtype=np.float64)
        for n, i in enumerate(keep):
            rec = committed[(int(dreq[i]), int(dapos[i]) + j)]
            pmap = {int(x): float(v) for x, v in zip(ids32[rec], pv32[rec]) if v > 0}
            for c in range(CAND):
                pmat[n, c] = pmap.get(int(cand[i, t, c]), 0.0)
        pos_data[j] = {
            "idx": keep,
            "req": dreq[keep],
            "apos": dapos[keep],
            "cand": cand[keep, t],
            "l": logit[keep, t].astype(np.float64),
            "q": q[keep, t].astype(np.float64),
            "p": pmat,
        }

    ctx = {
        "feats": feats, "ids32": ids32, "pv32": pv32, "reqs": reqs,
        "poses": poses, "committed": committed, "dreq": dreq, "dapos": dapos,
        "cand": cand, "logit": logit, "q": q, "gap": gap,
        "anchor_feat": anchor_feat, "anchor_tok": anchor_tok,
    }
    return pos_data, ctx


def alpha(qmat, pmat):
    """DERIVED: alpha = sum_x min(q(x),p(x)) = 1 - TV(p,q)."""
    qmat = np.asarray(qmat, dtype=np.float64)
    pmat = np.asarray(pmat, dtype=np.float64)
    return np.minimum(qmat, pmat).sum(axis=-1)


def bootstrap(vals, B=2000, seed=0):
    """DERIVED: mean and bootstrap SE (B resamples, seeded)."""
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0:
        return {"mean": None, "se": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return {"mean": float(v.mean()), "se": float(m.std(ddof=1)), "n": int(len(v))}


def sampler(scores, temperature=TEMP, top_p=TOP_P, top_k=TOP_K, min_p=MIN_P):
    """Exact reimplementation of draft_select_dflash q computation
    (wt-59-t4i/runtime/metal/kernels/decode/sampling.metal:1424-1519).

    scores: (N,16) = unary + edge. Returns normalized q over 16 candidates,
    with min_p -> top_k -> top_p nucleus filters applied in that order.
    """
    s = np.asarray(scores, dtype=np.float64)
    w = np.exp((s - s.max(axis=1, keepdims=True)) / temperature)  # unnormalized weights
    kept = w > 1e-12  # numeric floor: recovered scores for filtered-out tokens are ~-inf
    if min_p > 0:
        kept &= w >= min_p * w.max(axis=1, keepdims=True)
    if top_k and top_k < CAND:
        order = np.argsort(-w, axis=1)  # weight desc; tie handled by token id downstream (minor)
        kk = np.zeros_like(kept)
        rows = np.arange(s.shape[0])[:, None]
        kk[rows, order[:, :top_k]] = True
        kept &= kk
    if top_p < 1.0:
        order = np.argsort(-w, axis=1)
        wo = np.take_along_axis(np.where(kept, w, 0.0), order, axis=1)
        cw = np.cumsum(wo, axis=1)
        mass = np.where(kept, w, 0.0).sum(axis=1, keepdims=True)
        nuc = top_p * mass
        # end_rank = first rank whose running mass passes nucleus (side='right')
        passes = cw > nuc
        end = np.where(passes.any(axis=1), passes.argmax(axis=1), CAND - 1)
        endpoint = np.zeros_like(kept)
        for i in range(s.shape[0]):
            endpoint[i, order[i, : end[i] + 1]] = True
        kept &= endpoint
    out = np.where(kept, w, 0.0)
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-30)
    return out


def load_safetensors():
    """Load Drafter weights to float32 torch tensors (bf16 originals -> f32)."""
    import torch
    from safetensors import safe_open

    f = safe_open(SAFE, framework="pt")
    sd = {}
    for k in f.keys():
        sd[k] = f.get_tensor(k).to(torch.float32)
    return sd


if __name__ == "__main__":
    pos, ctx = load_dump()
    print("cycles", len(ctx["dreq"]))
    for j in range(1, POS + 1):
        d = pos[j]
        if len(d["idx"]) == 0:
            print(f"pos {j}: n=0 (no strict-valid cycles)")
            continue
        a = alpha(d["q"], d["p"])
        print(f"pos {j}: n={len(d['idx'])} alpha_today={a.mean():.4f} "
              f"lrange=[{d['l'].min():.2f},{d['l'].max():.2f}]")
