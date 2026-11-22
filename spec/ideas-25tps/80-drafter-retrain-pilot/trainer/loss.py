"""Training objectives: soft KL to the verifier's post-filter p on the engine's q, plus CE.

Mirrors sampling.metal:1382-1529, but in MLX so gradients flow through the
selector edge and (optionally) the draft body.  Unary logits are the stored 16
candidate logits from the dump; the draft has no lm_head of its own (the target
supplies it), so full-vocab logits are neither needed nor available here.
"""
import mlx.core as mx

T = 0.7
TOP_P = 0.8
TOP_K = 20
MIN_P = 0.0


def engine_q_mx(scores, cand_ids, temperature=T, top_p=TOP_P, top_k=TOP_K, min_p=MIN_P):
    """Differentiable engine sampler over the 16 candidates. [B,16] -> [B,16]."""
    maximum = mx.max(scores, axis=-1, keepdims=True)
    w = mx.exp((scores - maximum) / temperature)
    kept = (w > 0) & (w >= min_p)
    if top_k and top_k < scores.shape[-1]:
        # rank by (weight desc, id asc); straight-through rank mask
        order = mx.stop_gradient(mx.argsort(-w, axis=-1))
        ranks = mx.stop_gradient(mx.argsort(order, axis=-1))
        kept = kept & (ranks < top_k)
    if top_p < 1.0:
        mass = mx.sum(mx.where(kept, w, 0.0), axis=-1, keepdims=True)
        order = mx.stop_gradient(mx.argsort(-w, axis=-1))
        sw = mx.take_along_axis(mx.where(kept, w, 0.0), order, axis=-1)
        cw = mx.cumsum(sw, axis=-1)
        nucleus = top_p * mass
        end = mx.sum((cw <= nucleus).astype(mx.int32), axis=-1, keepdims=True)
        # ranks of each element in descending weight order
        ranks = mx.stop_gradient(mx.argsort(mx.argsort(-w, axis=-1), axis=-1))
        kept = kept & (ranks <= end)
    q = mx.where(kept, w, 0.0)
    return q / mx.maximum(mx.sum(q, axis=-1, keepdims=True), 1e-9)


def soft_kl(q, p):
    """KL(p || q) with p the (renormalised) target distribution."""
    p = p / mx.maximum(mx.sum(p, axis=-1, keepdims=True), 1e-9)
    return mx.sum(p * (mx.log(mx.maximum(p, 1e-9)) - mx.log(mx.maximum(q, 1e-9))), axis=-1).mean()


def cross_entropy(scores, target_ids, target_token):
    """CE on the 16 candidate scores against the committed token, masked if absent."""
    mask = (target_token[:, None] == target_ids)
    valid = mx.any(mask, axis=-1)
    labels = mx.argmax(mask.astype(mx.int32), axis=-1)
    logp = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
    ce = -mx.take_along_axis(logp, mx.stop_gradient(labels[:, None]), axis=-1).reshape(-1)
    return mx.sum(mx.where(valid, ce, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)


def _inner(model):
    return model.inner if hasattr(model, "inner") else model


def total_loss(model, batch, lam=0.5, temperature=T):
    """batch: dict of mx arrays: features, block, unary, cands, p, target_token."""
    im = _inner(model)
    final = im(noise_embedding=batch["block"], target_hidden=batch["features"], cache=None)
    pos = batch["pos"]
    sel = im.candidate_selector.hidden_projection(final[:, pos + 1:pos + 2, :])  # one position
    pred = im.candidate_selector.predecessor_codebook(
        mx.stop_gradient(mx.array(batch["pred"], dtype=mx.int32))).astype(mx.float32)
    succ = im.candidate_selector.successor_codebook(
        mx.stop_gradient(mx.array(batch["cands"], dtype=mx.int32))).astype(mx.float32)
    edge = mx.sum(pred[:, None, :] * sel.astype(mx.float32) * succ, axis=-1)
    scores = batch["unary"] + edge
    q = engine_q_mx(scores, batch["cands"], temperature=temperature)
    kl = soft_kl(q, batch["p"])
    ce = cross_entropy(scores / temperature, batch["cands"], batch["target_token"])
    return (1.0 - lam) * ce + lam * temperature * temperature * kl, ce, kl, q
