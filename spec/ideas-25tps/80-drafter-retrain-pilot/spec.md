# Spec 80 — drafter retrain pilot (2026-11-22)

## Goal
The user chose "smaller pilot first" (spec 79 follow-up). Collect ~300k decode tokens of target data, rebuild the
trainer, retrain the DFlash2 drafter once, and gate on held-out sampled acceptance. The pilot decides whether the
full 1M-token run is worth doing. Long-run goal: acceptance ≥ 0.95; realistic target ~0.86 (spec 79).

## Restrictions
- Exact outputs, no memory growth, drafter size unchanged (~0.52 GB resident). The original weights stay untouched
  (`~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig` is the backup). Trained weights go to a NEW
  directory.
- Model runs only via `spec/ideas-25tps/bench_common/gpujob.py`, one model process at a time. Data and
  checkpoints go to `~/.kaplumba/data/draft-ft80/`, NOT scratch (scratch gets wiped). Disk: 24 GB free. Budget
  ≤ 10 GB for data, and abort collection if free space drops below 8 GB.
- Python training tooling lives inside this spec folder (same exception as specs ft3 and 68). No Python in the
  engine.

## Requirements
- R1 Prompt pool.
  - ≥ 400 diverse train prompts: mostly prose chat (explanations, essays, stories, advice, summaries, emails),
    ≤ 20% code/lists, ~20% multi-turn (2–3 user turns).
  - Plus the existing 60 held-out prompts in `spec/splash-drafter-data-200k/evidence/prompts_heldout10.jsonl`,
    never trained on.
  - Format compatible with `spec/splash-drafter-data-200k/evidence/collect200k.py`. Files go in `prompts/`.
- R2 Collector `collect/collect80.py`, adapted from collect200k.py:
  - new paths under `~/.kaplumba/data/draft-ft80/`;
  - stop at 300k decode tokens;
  - resumable;
  - a disk-space abort;
  - a smoke mode of 3 prompts;
  - also collects the held-out set into a separate dump.
  Binary `~/.kaplumba/bin/cand-dump/splash-engine` (the only one with SPLASH_DRAFT_DUMP). The run is wrapped in
  gpujob by the coordinator.
- R3 Trainer `trainer/` (MLX):
  - Loads DFlash2 from safetensors and reads the SPDF/SPDR dump format (`68…/tools/verify_dump.py`,
    `21…/tools/analyze.py`).
  - MUST reproduce the ENGINE's q: the 16-candidate selection with unary + edge (rank-256 codebook) score and the
    sampler filters, per `~/.kaplumba/dev/wt-59-t4i/runtime/` (`sampling.metal:1069-1529`, `DraftSelector.cpp`).
  - Validation gate: on `~/.kaplumba/data/draft-proofreader/`, the trainer's q for the original weights matches
    the stored q (`draft_reference.bin`), with max |Δq| and α computed both ways reported. α must agree to
    ±0.005. Show a sabotage (perturb one weight) that breaks the match.
  - Loss: soft KL to the target's post-filter top-32 p, on the engine's q, plus a CE term. Full fine-tune option
    and LoRA option. Edge/selector tables trainable.
  - Eval metric: held-out α per position and τ, using the spec 78 `bench/audit.py` method.
  - Export to safetensors with the same shapes and dtypes as the original.
- R4 Pilot training run on the 300k data. Gate: held-out α1 ≥ 0.78 (today 0.713) within 5 h of training. If it
  passes, run one live A/B (splash-chat with the new drafter dir vs the original, interleaved, sampled
  multi-turn, gpujob, `--expert-memory 4950M`). Record τ and tg/s.

## Acceptance
- `evidence/report.md`: data stats, trainer validation (+ sabotage), training curve, held-out α per position,
  the gate verdict, and (if passed) the live A/B.
