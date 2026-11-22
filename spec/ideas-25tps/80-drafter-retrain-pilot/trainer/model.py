"""DFlash2 draft model in MLX (bf16), adapted from dflash_mlx (Apache-2.0).

Only the DRAFTER weights are loaded; the target model is never loaded.  The
block's input embedding rows (anchor + mask token) are supplied by the caller
from the target's embedding table (see gguf_embed.py); the captured target
features come from the SPDF dump.

Forward:
  target_hidden  [1, L, 5*hidden]   captured features at draft context positions
  noise_embedding[1, 8, hidden]     anchor embedding + mask embeddings
  -> final hidden [1, 8, hidden], selector hidden [1, 8, rank] (both bf16)
"""
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from dflash_mlx.model import DFlash2DraftModel, DFlashDraftModelArgs

from config import DFlash2Config, SAFETENSORS


class DFlash2Model(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or DFlash2Config.from_dir()
        c = self.cfg
        dc = {
            "block_size": c.block_size,
            "conv_group_size": c.conv_group_size,
            "conv_kernel_size": c.conv_kernel_size,
            "selector_rank": c.selector_rank,
            "selector_top_k": c.selector_top_k,
            "target_layer_ids": list(c.target_layer_ids),
            "mask_token_id": c.mask_token_id,
        }
        args = DFlashDraftModelArgs.from_dict({
            "model_type": "qwen3", "architectures": ["DFlash2DraftModel"],
            "hidden_size": c.hidden_size, "num_hidden_layers": c.num_hidden_layers,
            "intermediate_size": c.intermediate_size,
            "num_attention_heads": c.num_attention_heads,
            "num_key_value_heads": c.num_key_value_heads, "head_dim": c.head_dim,
            "vocab_size": c.vocab_size, "rms_norm_eps": c.rms_norm_eps,
            "rope_theta": c.rope_theta,
            "max_position_embeddings": c.max_position_embeddings,
            "tie_word_embeddings": False, "num_target_layers": c.num_target_layers,
            "block_size": c.block_size, "layer_types": list(c.layer_types),
            "sliding_window": c.sliding_window, "dflash_config": dc,
            "is_causal": c.is_causal,
        })
        self.inner = DFlash2DraftModel(args)

    def load_safetensors(self, path=SAFETENSORS):
        w = dict(mx.load(path, stream=None))
        # dflash_mlx sanitize() renames codebooks to .weight; do it explicitly too.
        for name in ("predecessor_codebook", "successor_codebook"):
            key = "candidate_selector." + name
            if key in w:
                w[key + ".weight"] = w.pop(key)
        self.inner.load_weights(list(w.items()), strict=True)
        mx.eval(self.inner.parameters())

    def parameters(self):
        return self.inner.parameters()

    def trainable_parameters(self):
        return self.inner.trainable_parameters()

    def forward(self, target_hidden, noise_embedding):
        """Return (final_hidden, selector_hidden), both [1,8,·] bf16."""
        out = self.inner(noise_embedding=noise_embedding, target_hidden=target_hidden, cache=None)
        sel = self.inner.candidate_selector.hidden_projection(out[:, 1:, :])
        return out, sel

    def edge_scores_mx(self, sel_hidden, pred_ids, cand_ids):
        """Differentiable version of edge_scores (MLX arrays in/out)."""
        sel = sel_hidden.astype(mx.float32)
        pred = self.inner.candidate_selector.predecessor_codebook(
            mx.array(pred_ids, dtype=mx.int32)).astype(mx.float32)
        succ = self.inner.candidate_selector.successor_codebook(
            mx.array(cand_ids, dtype=mx.int32)).astype(mx.float32)
        return mx.sum(pred[:, None, :] * sel[:, None, :] * succ, axis=-1)

    def edge_scores(self, sel_hidden, pred_ids, cand_ids):
        """Engine edge table: <(pred_codebook[pred] * h), succ_codebook[cand]> in fp32.

        sel_hidden [n, rank] bf16/f32; pred_ids [n] int; cand_ids [n,16] int.
        Returns [n,16] float32.  Mirrors sampling.metal:1317-1338.
        """
        sel = mx.array(sel_hidden).astype(mx.float32)
        pred = self.inner.candidate_selector.predecessor_codebook(
            mx.array(pred_ids, dtype=mx.int32)).astype(mx.float32)
        succ = self.inner.candidate_selector.successor_codebook(
            mx.array(cand_ids, dtype=mx.int32)).astype(mx.float32)
        edge = mx.sum(pred[:, None, :] * sel[:, None, :] * succ, axis=-1)
        return np.asarray(edge, dtype=np.float32)

    def save_safetensors(self, path):
        flat = dict(mlx.utils.tree_flatten(self.parameters()))
        # Restore the original checkpoint's codebook key names.
        for name in ("predecessor_codebook", "successor_codebook"):
            key = "candidate_selector." + name + ".weight"
            if key in flat:
                v = flat.pop(key)
                if v.dtype != mx.bfloat16:
                    v = v.astype(mx.bfloat16)
                flat["candidate_selector." + name] = v
        mx.save_safetensors(path, flat)


import mlx.utils  # noqa: E402  (used in save_safetensors)
