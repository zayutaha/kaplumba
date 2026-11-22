# Spec 77 — research: raise DFlash drafter acceptance (2026-11-22)

## Goal
Find concrete, testable ways to raise the drafter's per-position acceptance (α1, α2, α3, …) in SAMPLED chat
decode (T 0.7, top-p 0.8, top-k 20) on the shipped Splash engine at the 10.7 GB config. Output is a ranked
research report, not code. The user asked for this with opencode + hy4-flash as the worker.

## Why acceptance, and the bar (measured, spec 76 `evidence/report.md`)
- Every extra verify row costs ~196 MB of physical SSD reads (fit 222 + 196·K MB/cycle; ledger
  tok/s = τ·1000/(MB/4.25 + 25.3)). Today's shipped adaptive verify: τ 2.27, 747 MB/cycle, 11.16 tok/s.
- Measured sampled survival P(accepted ≥ j), j = 1..7: 0.760, 0.495, 0.322, 0.230, 0.173, 0.128, 0.086.
  Greedy α1 = 0.755.
- So what pays is raising acceptance at the FIRST 2–3 positions without adding rows: τ rising at the same
  ~750 MB is a direct speedup (τ 2.27 → 3.0 at 750 MB ≈ +32%).
- Each idea must state its predicted survival curve and the resulting tok/s via the ledger, with the shipped
  adaptive row budget (≈2.5 rows).

## Restrictions
- Output EXACT: verification stays exact rejection sampling against the target (greedy token-identical,
  sampled distribution-exact). No lenient/"close enough" acceptance.
- Memory ≤ 10.7 GB total; the drafter may not grow beyond its current size (~0.5 GB). No new hardware.
- Training is ALLOWED only as a same-size fine-tune/alignment done on this Mac (24 GB, target and trainer
  never loaded together); the user's keep bar for any fine-tune is ≥ +30% tok/s. Prefer no-training ideas.
- The worker is read-only on code: no edits to engine source, no builds, no model loads, no commits.

## Requirements
- R1 Read the history first and do not re-propose what already failed without saying why it would differ:
  - specs 02, 04, 12, 18, 21, 43, 44 and 68 under `spec/ideas-25tps/`;
  - the fine-tune attempts in `spec/ideas-25tps/73-decode-2x-verified/work/w0/w0-F8*.md` and `work/w1b/`;
  - `73…/FACTS.md`, `73…/FABLE-PROMPT.md`;
  - spec 76 `evidence/report.md` and `evidence/knobs.md`.
- R2 Read how drafting works in the engine (`~/.kaplumba/dev/wt-59-t4i/runtime/model/`: the DFlash drafter, the
  draft candidate selection (16 candidates × 7 positions), the sampler matching (`SPLASH_DRAFT_MATCH_SAMPLER`),
  the verify budget). Cite path:line for each claim.
- R3 Produce ≥ 6 distinct ideas, each with:
  - mechanism;
  - why it is exact;
  - predicted α1..α3 change (with source: paper, measured number, or GUESS);
  - tok/s via the ledger;
  - effort;
  - the cheapest falsification test (≤ 1 model run, or offline from existing data).
  Cover at least:
  - inference-only changes, e.g. how the proposal token is drawn from q, candidate selection, conditioning on
    accepted context, multi-candidate tree in the same rows, reusing rejected-row information;
  - prompt/context lookup (n-gram/history) mixing;
  - drafter alignment to the IQ3_S target.
- R4 Rank by expected tok/s gain ÷ effort; mark the top 2 to test first.

## Acceptance
`spec/ideas-25tps/77-drafter-acceptance-research/evidence/report.md` meets R1–R4. Every number is labelled
MEASURED (path:line) / DERIVED / GUESS. The coordinator spot-checks two citations.
