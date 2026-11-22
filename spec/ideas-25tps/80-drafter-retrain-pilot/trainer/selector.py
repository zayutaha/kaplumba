"""Reproduce the engine's DFlash2 proposal q exactly (sampling.metal:1382-1529).

The engine's q over a position's 16 candidates is:
  scores = unary(logit) + edge(predecessor -> candidate)
  weights = exp((scores - max(scores)) / temperature)
  keep = min_p against the heaviest weight, then top_k heaviest, then top_p
         nucleus of what survives; q = normalized kept weights.
The dump stores the 16 candidate ids and their unary logits per position, so
only the edge term needs the drafter weights and a forward pass.
"""
import numpy as np

# Shipping sampling policy used for the dump (collect200k.py:87-94):
# temperature 0.7, top_p 0.8, top_k 20, min_p 0, no draft penalties.
TEMPERATURE = 0.7
TOP_P = 0.8
TOP_K = 20
MIN_P = 0.0


def engine_q(unary, edge, temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K,
             min_p=MIN_P, cand_ids=None):
    """Vectorised engine sampler for a batch of rows. Returns float32 [n,16]."""
    u = np.asarray(unary, dtype=np.float32)
    e = np.asarray(edge, dtype=np.float32)
    one_d = u.ndim == 1
    if one_d:
        u, e = u[None, :], e[None, :]
        if cand_ids is not None:
            cand_ids = np.asarray(cand_ids)[None, :]
    scores = u + e
    maximum = np.max(scores, axis=-1, keepdims=True)
    w = np.exp((scores - maximum) / float(temperature))
    n, k = w.shape
    if cand_ids is None:
        order = np.zeros((n, k), dtype=np.int64)
    else:
        order = np.asarray(cand_ids, dtype=np.int64)
    kept = (w > 0.0) & (w >= float(min_p))
    if top_k and top_k < k:
        # rank by (weight desc, token id asc) exactly as the kernel ranks rows
        rank = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            key = np.lexsort((order[i], -w[i]))
            r = np.empty(k, dtype=np.int64)
            r[key] = np.arange(k)
            rank[i] = r
        kept = kept & (rank < top_k)
    if top_p < 1.0:
        mass = np.sum(np.where(kept, w, 0.0), axis=-1, keepdims=True)
        nucleus = float(top_p) * mass
        rank = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            key = np.lexsort((order[i], -w[i]))
            r = np.empty(k, dtype=np.int64)
            r[key] = np.arange(k)
            rank[i] = r
        # walk the survivors in rank order; nucleus ends at the first survivor
        # whose running mass passes top_p of the survivors' mass
        end = np.zeros(n, dtype=np.int64)
        for i in range(n):
            ww = 0.0
            e_rank = k
            sorted_idx = np.lexsort((order[i], -w[i]))
            for rr, j in enumerate(sorted_idx):
                if kept[i, j]:
                    ww += w[i, j]
                    if ww > nucleus[i, 0]:
                        e_rank = rr
                        break
            end[i] = e_rank
        kept = kept & (rank <= end[:, None])
    q = np.where(kept, w, 0.0)
    q = q / np.maximum(np.sum(q, axis=-1, keepdims=True), 1e-30)
    q = q.astype(np.float32)
    return q[0] if one_d else q


def alpha(q, cand_ids, target_ids, target_probs):
    """sum_x min(q(x), p(x)) over the verifier's post-filter top-32 p."""
    out = np.zeros(len(q), dtype=np.float32)
    for i in range(len(q)):
        mp = {int(t): float(p) for t, p in zip(target_ids[i], target_probs[i])}
        out[i] = sum(min(float(qq), mp.get(int(c), 0.0))
                     for c, qq in zip(cand_ids[i], q[i]))
    return out
