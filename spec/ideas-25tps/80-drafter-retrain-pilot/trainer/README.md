# R3 drafter trainer (MLX)

Everything here is read-only with respect to the model files. Only the DRAFTER
(`~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/model.safetensors`) is
loaded, one copy at a time. The target model is NEVER loaded: the few embedding
rows the draft block needs are dequantized directly from its read-only GGUF
(`gguf_embed.py`, 1280 bytes per token).

Interpreter (isolated mode, as required):

```bash
PY=/Users/zayaantaha/coding/kaplumba/.venv-omlx/bin/python3   # MLX 0.32.2
cd spec/ideas-25tps/80-drafter-retrain-pilot/trainer
```

## Validate the engine's q (the R3 gate)

```bash
$PY -I validate.py --limit 3154 --out ../evidence/validation_full.json
$PY -I validate.py --limit 3154 --sabotage --sabotage-mode fc_zero \
    --out ../evidence/validation_sabotage_full.json
```

`validate.py` recomputes q = engine-sampler(logits + selector edge) for all 7
proposal positions of every cycle. The dump supplies the 16 candidate ids and
their raw logits; the edge comes from the drafter's codebooks and one MLX forward
per cycle. It reports max|Δq|, mean|Δq|, α_ref, α_hat, per-position α and τ(R=4).
The α gate is `|α_ref − α_hat| <= 0.005`; the sabotage must break it.

## Train

Data and outputs live under `~/.kaplumba/data/draft-ft80/` (not scratch).

```bash
$PY -I train.py --mode lora --steps 6000 --lr 3e-5 \
    --dump ~/.kaplumba/data/draft-ft80/dump \
    --out  ~/.kaplumba/data/draft-ft80/ft80-lora
# full fine-tune (all draft weights; uses more RAM):
$PY -I train.py --mode full --steps 2000 --dump ... --out ~/.kaplumba/data/draft-ft80/ft80-full
```

Objective: `(1−λ)·CE + λ·T²·KL(p || q_engine)`, λ=0.5, T=0.7. LoRA r=32 is
applied to 37 linears; the predecessor/successor edge tables stay trainable.
Features are built lazily per sampled step so peak footprint stays ~4 GB.

## Evaluate (held-out)

```bash
$PY -I eval.py --split ~/.kaplumba/data/draft-ft80/ft80-lora/split.json \
    --weights ~/.kaplumba/data/draft-ft80/ft80-lora/dflash2_ft80_lora.safetensors \
    --out ../evidence/eval.json
```

Reports α per position 1–7 and τ(R=4) with bootstrap SE (spec 78 audit method).

## Export

`train.py` writes `dflash2_ft80_{lora,full}.safetensors` at the end: 81 keys,
original shapes and BF16 dtypes (verified against the source checkpoint). LoRA
adapters and a `history.json` training curve are also saved in the output dir.

## Files

| file | role |
|------|------|
| `config.py` | model/dump/GGUF paths and config |
| `dump.py` | SPDF/SPDR readers (spec 68/21 formats) |
| `gguf_embed.py` | IQ4_XS embedding-row dequant from target GGUF |
| `model.py` | DFlash2 in MLX (from Apache-2.0 `dflash_mlx`), edge helpers |
| `selector.py` | numpy engine-sampler q used by validation |
| `loss.py` | differentiable engine q + soft KL + CE |
| `dataset.py` | lazy per-sample construction, request-level split |
| `lora.py` | LoRA wrap/freeze/merge |
| `validate.py` | validation gate + sabotage |
| `train.py` / `eval.py` | training loop / held-out acceptance |
