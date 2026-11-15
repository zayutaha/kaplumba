# splash-overlap-expert-wait — do expert-independent GPU work while routed experts are still arriving

## Goal
Decode cycle ~110 ms = ~77 ms GPU+host + ~33 ms blocked on demand expert reads (spec/splash-ssd-fill-gaps,
disk at ceiling during waits). Today each layer waits for its routed experts before work that does not need
them proceeds. Hide part of the 33 ms wait behind GPU work that is independent of the routed experts
(e.g. shared expert, next-token/other-row work, attention/proj of rows already resolved, gate/up of experts
already resident while missing ones load). Metric: sampled tg/s; secondary blocked-wait ms/cycle.

## Relation to other specs
- spec/splash-gpu-step-diet (running) owns dispatch fusion, host round-trips, MoE kernel efficiency.
  This spec must not duplicate those; implementation starts only after gpu-diet finishes and rebases on its result.
- NEXT-QUEUE 5b (GPU-side MTLSharedEvent waits; shared expert runs while routed reads land) and 5c
  (gate/up start before down arrives) are the seed ideas, both unmeasured.

## Non-goals / restrictions
- Exact: greedy token-identical (>=256 tok, 2 prompts) + sabotage check. Same math, only reordered scheduling.
- No memory increase (phys_footprint_peak). No KV/weight/format changes. No SSD scheduling/reader changes.
- One model process at a time; own worktree + build dir.

## Phases
A Research (Haiku, read-only + no-model, may run concurrently with gpu-diet): requirements R1-R3.
B Implementation (Sonnet, after A and after gpu-diet ends): R4-R6.

## Requirements
R1 Map the per-layer decode dependency chain in the current agent/stack code: which ops need routed
   experts, which do not, where the host blocks (file:line), and whether per-expert partial progress
   (resident experts first, missing ones later; gate/up before down) is possible without changing math order.
R2 Quantify overlap headroom from existing evidence (ideas-25tps/20, ideas-25tps/29 stamps,
   ssd-fill-gaps t2-base trace + gap_report): per-layer blocked ms vs ms of independent GPU work available.
   Estimate tg/s upper bound. If headroom < 5% tg/s, recommend kill.
R3 Ranked list of 1-3 concrete designs with file touchpoints, exactness argument, memory effect, risk.
   Output: research/report.md.
R4 Implement the top design behind an env flag (default off).
R5 Greedy identity per flag + sabotage check.
R6 ABAB >=3 interleaved pairs, 1024 sampled tok, seed 42, medians + ranges, footprint.

## Acceptance
Phase A: report.md with numbers and a go/kill. Phase B: keep if median tg/s >= +5% with non-overlapping
ranges, identity passes, footprint not up; else kill with numbers.

## Open questions
None blocking.
