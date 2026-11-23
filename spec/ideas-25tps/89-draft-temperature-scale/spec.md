# Spec 89 — draft proposal temperature scale (τ lever, no retraining)

## Goal
Raise tokens accepted per cycle (τ) in sampled multi-turn chat by drawing the DFlash draft from q at temperature
T·s instead of T, at flat rows, bytes and memory. Targets tg/s (tg4).

## Background
- Sampled acceptance is u·q < p with residual resampling from (p−q)+; distribution-exact for ANY q > 0 on the
  support, provided the draft token is drawn from exactly the q the verify reads (Leviathan 2023; engine:
  `sampling.metal` draft select writes `q_probs` from `exp((s−max)/params.temperature)` and draws from it ~1425-1470).
- spec 76 `evidence/knobs.md:45`: "No draft-temperature knob exists" for DFlash. On the older MTP drafter the
  assistant temperature changed acceptance materially (`native-mtp-decode-30pct/evidence/sampled_acceptance_2026-10-16.md`).
- Proposed by agy round 2 (spec 87 `out/r2/ideas.md` rank 3) with a GUESS of τ 2.43 → 2.58 (+0.76 tok/s).

## Non-goals / restrictions
- Exact: greedy bitwise-identical (greedy lanes do not use temperature); sampled distribution-exact by construction.
- No change to rows, bytes, memory, drafter weights. Flag `SPLASH_DRAFT_TEMP_SCALE` default 1.0 = today.

## Requirements
- R1 `SPLASH_DRAFT_TEMP_SCALE=s` (0 < s ≤ 8) multiplies the temperature the draft selector uses for q and the draw
  (`runtime/ops/DraftSelector.cpp`), nothing else.
- R2 Greedy identity off vs on (test harness, 4 scenarios).
- R3 Screen s ∈ {0.7, 0.85, 1.0, 1.2} on tg4 (τ from server `Done · … tok/cycle`, tok/s), interleaved.
- R4 ABAB ≥ 5 best s vs 1.0; KEEP only if median gain > spread.

## Acceptance criteria
R2 PASS; R4 KEEP/KILL recorded with medians, spread, τ, footprint.

## Open questions
- Does the VerifyBudget acceptance model (fitted at s=1) mis-price rows at other s? If gain appears only with a refit,
  note it; refit is a separate task.
