# splash-self-draft-resident — the target model, run on resident experts only, as the drafter

## Goal
Replace the DFlash drafter's proposals with proposals from the target model itself, run with ONLY cache-resident
experts (no SSD reads during drafting). Hypothesis: (a) per-position agreement with the full model is far above
DFlash's 90/61/35%, so tau rises from ~2.7 toward 5+ with block 8; (b) the resident-only pass computes near-exact
routing for every layer, so all verify reads can be issued before verify starts, collapsing the 66 ms SSD stall.
Target: chat ≥25 tg/s sampled. This spec is PHASE 1: measure, don't integrate.

## Non-goals / restrictions
- Exact output: verify remains the full model; acceptance via the existing exact speculative-sampling rule with the
  resident-only pass's distribution as q. No KV quantization change. No memory increase (same model, same cache;
  any new scratch must be bounded and reported).
- Phase 1 does not change splash-chat, does not remove DFlash, and does not merge into main.
- Not a repeat of: research-r2 "resident-only drafting" (DFlash with reads suppressed), deep lookahead (partial
  pass used for routing only, output discarded), drafter fine-tunes.

## Requirements
R1 Engine mode (env flag, default off) `SPLASH_SELF_DRAFT_PROBE=1`: for each decode step, additionally run a
   resident-only forward of the current token: at each MoE layer, use only top-k experts that are resident in the
   expert cache at that moment (renormalize router weights over the present subset; if none present, use shared
   expert only). Do not issue any SSD reads from this pass. Do not alter the real step's output or KV.
R2 Log per step: layer-wise fraction of top-k experts resident; whether resident-only top-1 == full top-1;
   resident-only distribution's probability mass on the full model's sampled token (exact acceptance prob
   min(1, p/q) under the chat sampler: temp 0.7, top_p 0.8, top_k 20, presence 1.5); routing agreement per layer
   (fraction of the full pass's top-k experts also chosen by the resident-only pass); wall time of the probe pass.
R3 Offline summary: expected tau for block sizes 4/6/8 computed from the measured per-position acceptance
   (assume independence; state it); projected step time = draft cost × block + verify with pre-issued reads
   (use current verify ~57 ms GPU + residual wait estimated from the routing-agreement number); projected tg/s
   with the known 0.81 raw→measured factor.
R4 Kill/keep gates: KEEP if per-token acceptance ≥0.75 AND projected ≥22 tg/s; otherwise write why and stop.
R5 One measurement campaign only: ≥3 held-out prompts from ~/.kaplumba/scratch/draft-ft/data200k/prompts_heldout10.jsonl,
   ≥300 decode steps each, chat sampler settings, engine lock respected (exit 75 = busy, retry later, never nest lockf).

## Acceptance
evidence/ with raw logs + summary.md; implementation_notes.md with build/run commands; tasks.md updated;
all committed on the worktree branch. Final report ≤15 lines: acceptance per position, routing agreement,
probe cost ms, projected tg/s, KEEP/KILL.

## Open questions (resolve by measurement or state assumption)
Q1 Draft cost: can a single-token resident-only forward be <15 ms? (attention + 40 layers of resident experts).
Q2 KV for draft tokens in phase 2: separate draft KV vs. target KV with rollback (self-spec style). Not needed in phase 1.
Q3 Does drafting with the resident-only model bias routing toward resident experts (self-reinforcing cache)? Note only.
