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

- R5 (added 2026-11-22, user directive: "focus on lowering the memory even more; we need 15 tok/s at even less
  memory"). The real target is now **≥ 15 tok/s sampled multi-turn at LESS than 10.7 GB total**.
  - (a) From existing measurements (specs 69 and 70 sweeps, e.g. `69-ten-gb-no-loss/evidence/t2/sweep/`, and spec
    70 notes), find how MB/cycle and tok/s change as the expert arena shrinks. Give the curve with citations:
    e.g. 10.7 / 9.7 / 8.7 GB → MB/cycle.
  - (b) For each R3 idea, state the τ (words kept per cycle) needed to hit 15 tok/s at each memory point via the
    ledger, and whether the idea can plausibly reach it.
  - (c) List memory-only savings that do not cost speed (drafter footprint, KV/scratch buffers, duplicate
    copies, page-cache use), with MB saved and path:line.
  - (d) Name the lowest memory at which 15 tok/s is plausible, or say plainly that it is not.

- R6 (added 2026-11-22, user directive: "focus on getting the perfect drafter, figure a way out"). THIS IS NOW THE
  PRIMARY REQUIREMENT. Work out how to get a drafter whose guesses are accepted almost always
  (GOAL SET BY USER: per-position acceptance α ≥ 0.95 in sampled chat; report the gap if unreachable), within the memory limit. Think radically and do not stop
  at incremental tweaks. Directions to evaluate seriously, each with numbers:
  - self-speculation: the target model itself as drafter (layer skipping, early exit, only the experts already
    resident in the arena / hot experts, low-bit copy of hot experts only);
  - a drafter that reads the target's own state (hidden states / KV of the accepted prefix) more fully;
  - tree / multi-candidate drafting that fits inside the SAME verify rows;
  - lookup and copy from the conversation (multi-turn chat repeats text);
  - how acceptance is measured: drawing the proposal so that exact rejection sampling accepts more often
    (e.g. q closer to the filtered target p).
  For each direction:
  - give the best realistic α1..α4 and the memory it costs, with path:line or paper citations;
  - give the tok/s via the ledger at today's row budget (Bytes = 222 + 196·K MB/cycle);
  - give the cheapest test.
  End with ONE recommended path to near-perfect acceptance, plus the reasons the earlier fine-tunes failed and how
  this path avoids them.

## Acceptance
`spec/ideas-25tps/77-drafter-acceptance-research/evidence/report.md` meets R1–R4. Every number is labelled
MEASURED (path:line) / DERIVED / GUESS. The coordinator spot-checks two citations.
