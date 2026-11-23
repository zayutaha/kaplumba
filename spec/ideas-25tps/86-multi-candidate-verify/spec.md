# Spec 86 — Multi-candidate verify (I21): exact τ lift at flat verify rows

Status: **DRAFT (2026-11-23).** Not yet interviewed or confirmed under AGENTS.md §2.3. Open questions below must
close before implementation. T0 is a go/no-go gate; expect it to decide the spec.

## Goal

Test whether, at the shipped 10.7 GB config, a sampled or greedy verify can commit more tokens per cycle (τ) by
letting the 16 drafter candidates per position be tested for acceptance, while the verify row set and its expert
bytes stay flat. Target outcome: a measured τ lift that converts to decode tok/s at 10.7 GB, exact output, no
drafter retrain. Metric targeted: **tg/s (sampled multi-turn)**, with memory held flat (bytes/cycle is the
watched number).

## Background (what is already known)

- Engine draft = 1 chain of `SPLASH_DRAFT_PROPOSAL_TOKENS = 7` proposals, verified in `SPLASH_DRAFT_QUERY_ROWS = 8`
  rows, with `SPLASH_DRAFT_CANDIDATES = 16` candidates per position already materialised
  (`runtime/metal/abi/ExecutionGeometry.h:5-6,46`). Sampled acceptance is single-candidate: `uniform * q < p` on the
  chain token only (`runtime/metal/kernels/decode/sampling.metal:1649-1672`).
- The T7 offline bound (spec 70) gave τ(k,W) with a k-candidate rule, but its k-lift counts a continuation after a
  **non-chain** accept. Under flat rows that continuation has no verified row, so the lift is not reachable as
  measured (see plan.md §Key derivation and `implementation_notes.md`).
- Forced-row data (spec 76) prices a row at ~196 MB/cycle.

## Restrictions (must not happen)

- No change to output: greedy must be bitwise identical to the reference; sampled must be distribution-exact via
  the proven without-replacement rejection rule (Jeon et al., arXiv:2402.14160, Thm 3.1, as cited in
  `spec/ideas-25tps/70-sixteen-at-10gb/implementation_notes.md`). No quality loss, no KV quantisation.
- No drafter retrain or drafter weight change (user directive, memory `spec70-sixteen-at-10gb`).
- Memory ≤ **10.70 GB** steady (`phys_footprint` via `/usr/bin/time -l`, AGENTS.md §10.3). Memory must not rise
  (memory-must-decrease note).
- Verify rows ≤ **4 per lane**; the total expert bytes per cycle must stay flat (within the measured spread) relative
  to the shipped adaptive arm (S_REF, 746.7 MB/cycle, spec 76).
- Behind a default-off `SPLASH_*` flag. Default builds and `splash-chat` unchanged.
- No new or external hardware, no cloud offload (AGENTS.md §8).
- No model load outside `bench_common/gpujob.py`; one model process at a time (AGENTS.md §10).
- No Python in engine code. Offline analysis scripts may be Python only if they live under `spec/` and the spec says
  so; default is Rust/C++ tool or shell (AGENTS.md §8: "no Python in the project").

## Requirements

1. R1 (go/no-go). Before any engine code, measure offline the realised τ under the stop-on-non-chain rule against the
   shipped rule, on the existing proofreader dataset, at W = 2..4 rows. Decision rule in plan.md.
2. R2. If R1 passes, add a default-off flag `SPLASH_VERIFY_CANDIDATES=k` (k in {1,2,4,8,16}) to the sampled and
   greedy acceptance path. With the flag unset, output and bytes are bit-identical to the baseline.
3. R3. With the flag on, the accepted token at a rejection position is drawn from the without-replacement residual
   over the candidates, and the cycle ends after a non-chain accept.
4. R4. Verify rows per lane ≤ 4 with the flag on; the row chooser must not add rows.
5. R5. Sabotage tests: each acceptance test must be shown to fail when its logic is broken (AGENTS.md §3).
6. R6. A/B at 10.7 GB, interleaved (ABAB, ≥3 pairs), report medians and spread; memory from `/usr/bin/time -l`.

## Acceptance criteria

- A1. Offline gate (T0) reports τ lift and bytes per cycle with labels. Go requires τ lift ≥ +5.25% at flat bytes
  (threshold carried from spec 73 S3 via `t1r-report.md` §4) **and** a derivation that the lift is reachable under
  the stop rule. If not, the spec closes as KILL with the numbers.
- A2. Greedy identity: token-identical output vs baseline on the fixed prompt set (both flag off and on).
- A3. Sampled distribution-exact: the brute-force self-test on |V| = 6 passes within 3σ at 1e6 draws; sabotage of
  the residual update fails it.
- A4. Peak `phys_footprint` ≤ 10.70 GB at 8k context, and not above the baseline by more than the noise.
- A5. tg/s A/B at 10.7 GB: median gain ≥ +5% with spread not overlapping, or the flag stays default-off and the spec
  closes as KILL.

## Non-goals

- Tree attention, per-branch GDN state copies, or any verify beyond 4 rows per lane (killed families: spec 67,
  spec 70 T10–T12 never run, spec 73 D15 union 2.09x).
- Any change to the drafter, its weights, its candidate count, or its training.
- Prefill.

## Open questions

- Q1. Interview not held. Confirm: is "18 tok/s exact at ≤10.7 GB" the success bar, or the 16 tok/s bar from spec 70?
  (Gloss: the target number the user will accept as done.)
- Q2. Does the user accept "no lift" as a valid outcome for this spec (T0 KILL closes it)?
  (Gloss: stopping early on a negative result is allowed.)
- Q3. Is the spec 70 T7 script (`wt-70-t7/bench/multicand_bound.py`) to be re-created from scratch? The worktree
  `~/.kaplumba/dev/wt-70-t7` and its `out/` are gone. (Gloss: the offline calculator is missing; rebuilding it is task T0.1.)
- Q4. Sampled lanes: is the RRSw rule to be used for greedy lanes too? Greedy is argmax, so candidate acceptance is
  "candidate == target argmax"; confirm this is the intended greedy analogue.
  (Gloss: for greedy output a second candidate only helps if it is the top token.)
- Q5. Exact definition of "bytes flat": within ±1% of S_REF 746.7 MB/cycle, or within the 4-row cap only?
- Q6. The T1r report's +0.2 to +0.6 tok/s for I21 conflicts with the counting argument in plan.md. Which number governs
  the go/no-go? (Gloss: the optimistic estimate or the stricter derivation.)
