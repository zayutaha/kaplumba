"""LoRA for the DFlash2 draft (LoRA on linears; selector codebooks stay trainable)."""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.tuner.lora import LoRALinear

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
           "down_proj", "fc", "hidden_projection")


def _walk(module, fn):
    """Walk an MLX Module tree (MLX stores children in its Mapping, not __dict__)."""
    for name, child in list(module.items()):
        if isinstance(child, nn.Linear) and name in TARGETS:
            fn(module, name, child)
        elif isinstance(child, nn.Module):
            _walk(child, fn)
        elif isinstance(child, (list, tuple)):
            for item in child:
                if isinstance(item, nn.Module):
                    _walk(item, fn)


def apply_lora_to_model(model, r=32, alpha=64.0, targets=TARGETS):
    """Mutate model in place; return the list of LoRALinear modules."""
    global TARGETS
    TARGETS = tuple(targets)
    out = []
    _walk(model.inner, lambda parent, name, child: (
        setattr(parent, name, LoRALinear.from_base(child, r=r, scale=alpha / r)),
        out.append(getattr(parent, name))))
    return out


def freeze_for_training(model, lora_modules, train_codebooks=True):
    """Freeze all base weights; train LoRA A/B and (optionally) the edge tables."""
    model.inner.freeze()
    for lm in lora_modules:
        lm.unfreeze()
        lm.linear.freeze()      # keep the original projection frozen
    if train_codebooks:
        sel = model.inner.candidate_selector
        for name in ("predecessor_codebook", "successor_codebook"):
            getattr(sel, name).unfreeze()


def merge_and_unload(model, lora_modules):
    """Fuse LoRA into the base linears in place and return the model."""
    def fuse_walk(module):
        for name, child in list(module.items()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.fuse())
            elif isinstance(child, nn.Module):
                fuse_walk(child)
            elif isinstance(child, (list, tuple)):
                for item in child:
                    if isinstance(item, nn.Module):
                        fuse_walk(item)
    fuse_walk(model.inner)
    return model
