# Plan — splash-draft-finetune

## Data flow
```
prompts (R2) -> engine decode with SPLASH_DRAFT_DUMP (R1,R3) -> chunks {features[5x2560 bf16], token ids, topk p}
-> trainer (R4, ~/.kaplumba/scratch/draft-ft/train.*) -> checkpoint -> offline eval (R5)
-> export safetensors (R6) -> ~/.kaplumba/models/draft-ft/<ver>/ -> samp_run A/B (R7) -> ship (R8)
```

## Touchpoints
- **Engine (worktree off the shipping branch, its own CARGO/CMake build dir):** `runtime/model/Runtime.cpp`, around 2660/2745/4584 where CapturedTargetHidden is bound and read. The dump is taken after commit, for committed rows only. Model it on the existing `SPLASH_DUMP_TOPK` (Runtime.cpp:92) and `DecodeTrace.hpp` patterns: a bounded file writer and a byte limit.
- **Draft loading:** find how the engine loads the DFlash2 safetensors (DFlashDraft.cpp). The export must match its tensor names and shapes; check with a loader dry run.
- **Tooling:** ~/.kaplumba/scratch/draft-ft/ holds collect.sh (wraps samp_run/mt_run), prompts/, train, eval and export scripts. This is outside the repo.

## Sizes
- Features are 5 × 2560 × 2 B = 25.6 KB per token, plus about 0.3 KB for ids and top-k, so about 26 KB/token. At 20 GB that is about 750k tokens. At about 14 tok/s, collection takes about 15 h. This can be split into chunks, or reduced to about 400k tokens (8 h) for a first pass.
- Training: the draft has about 600M parameters. Full FT is about 10 GB. LoRA (rank 64) is about 1–2 GB.

## Sequencing
T1 dump hook → T2 prompts → T3 pilot collection (20k tokens) and format check → T4 trainer with a parity check (the trainer's forward pass must reproduce engine draft logits on pilot data) → T5 pilot fine-tune plus offline eval → **go/no-go gate**: offline acceptance gain ≥ +15% → T6 full collection → T7 full training → T8 export and online A/B → T9 ship or park.

## Risks
- **Trainer forward pass ≠ engine draft.** Mitigated by the T4 parity test (max logit diff).
- **Overfitting to a small dataset.** Mitigated by the held-out eval and early stopping.
- **Gain below +30%.** The gate at T5 stops early before the expensive collection.
- **Disk.** Hard cap of 20 GB; the collector stops at the cap.

## Requirement → task map
R1→T1; R2→T2; R3→T3,T6; R4→T4,T5,T7; R5→T5,T7; R6→T8; R7→T8; R8→T9.
