"""DFlash2 draft configuration (from the model's config.json)."""
import json
import os
from dataclasses import dataclass, field

DRAFT_DIR = os.path.expanduser("~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2")
SAFETENSORS = os.path.join(DRAFT_DIR, "model.safetensors")
DUMP_DIR = os.path.expanduser("~/.kaplumba/data/draft-proofreader")
TARGET_GGUF = os.path.expanduser(
    "~/.kaplumba/models/splash-iq3-abliterated/IQ3_S/"
    "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"
)


@dataclass
class DFlash2Config:
    hidden_size: int = 2560
    intermediate_size: int = 7680
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 262144
    block_size: int = 8
    num_target_layers: int = 48
    target_layer_ids: tuple = (5, 15, 25, 35, 45)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    mask_token_id: int = 248077
    sliding_window: int = 2048
    is_causal: bool = False
    layer_types: tuple = ("sliding_attention",) * 5

    @classmethod
    def from_dir(cls, path=DRAFT_DIR):
        cfg = json.load(open(os.path.join(path, "config.json")))
        dc = cfg.get("dflash_config", {})
        rope = cfg.get("rope_parameters") or {}
        return cls(
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg["head_dim"]),
            vocab_size=int(cfg["vocab_size"]),
            rms_norm_eps=float(cfg["rms_norm_eps"]),
            rope_theta=float(rope.get("rope_theta", 10000.0)),
            max_position_embeddings=int(cfg["max_position_embeddings"]),
            block_size=int(cfg.get("block_size") or dc.get("block_size", 8)),
            num_target_layers=int(cfg.get("num_target_layers", 48)),
            target_layer_ids=tuple(dc.get("target_layer_ids", (5, 15, 25, 35, 45))),
            conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
            conv_group_size=int(dc.get("conv_group_size", 16)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", 16)),
            mask_token_id=int(dc.get("mask_token_id", 248077)),
            sliding_window=int(cfg.get("sliding_window", 2048)),
            is_causal=bool(cfg.get("is_causal", False)),
            layer_types=tuple(cfg.get("layer_types", ("sliding_attention",) * 5)),
        )
