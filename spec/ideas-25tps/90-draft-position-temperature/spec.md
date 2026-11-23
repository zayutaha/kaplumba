# Spec 90 — per-position draft temperature

## Goal
Extend spec 89 (one draft temperature scale, 1.2 ≈ +0.7 tok/s) to a scale per proposal position 1..7, so early and late
proposal positions can be tempered differently. Targets tg/s (tg4). Source: agy round 3 rank 2 (spec 87 notes).

## Non-goals / restrictions
Exact (any q > 0 drawn from exactly the q the verify reads; greedy lanes ignore temperature). No rows/bytes/memory
change. No retraining. Default = spec 89 behaviour.

## Requirements
- R1 `SPLASH_DRAFT_TEMP_POSITIONS="s1,...,s7"` (each in (0,8]) multiplies the lane temperature at position k in
  draft_select_dflash (`sampling.metal` ~1430) only; `SelectorBatchParams.position_scale[8]` added; host fills 1.0
  when unset; combines multiplicatively with SPLASH_DRAFT_TEMP_SCALE.
- R2 Greedy identity unchanged (by construction; checked with ident harness once).
- R3 Screen profiles vs flat 1.2: rising (1.0→1.4), falling (1.4→1.0), front-only (1.2,1,…). Interleaved ×3.
- R4 ABAB ×4 best vs flat 1.2; KEEP only if every-run separation or gain > spread.

## Acceptance criteria
R2 PASS, R4 verdict with medians, spread, τ, footprint.

## Open questions
None blocking; profile shapes are guesses — the screen decides.
