Read WORKER-RULES.md first. Spec: /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/87-agy-idea-loop/ (spec.md and
implementation_notes.md — read the round-1 verdicts and the cache-partition simulation table FIRST; your round-1 ideas
were all killed and the notes say exactly why).

Round 2 — ideas only (no code edits, no model runs, no builds). Write to out/r2/ideas.md.

Where the measured/derived headroom actually is (decode, 10.7 GB, exact):
- H1 Cache policy gap: demand bytes realisable today 619 MB/cycle (sim), spec 88 table ~553, ONE global LRFU arena 545,
  joint Belady oracle 361. Anything between 545 and 361 needs a signal about FUTURE use that is not one of the killed
  predictor families (spec 73 F1–F6, token tables, layer-to-layer route copy, Markov, cold-score). Candidate signals not
  yet tried: the DFlash drafter's 7×16 candidate tokens per cycle (do their *layer-0/1* routes — computable cheaply
  on GPU — predict next-cycle demand for eviction PROTECTION, not prefetch?); verify-row routes of rejected rows.
- H2 SSD idle: spec 85 T2c measured 47.6 ms/cycle idle of 248 (seam 11.7, in-block 35.9). Any read issued only
  while the SSD queue is empty, at lowest priority, cancellable, that lands in the OS page cache only (F_RDADVISE or a
  cached pread into a throw-away buffer — NEVER evicting arena slots) is free bandwidth. What would it read, and what
  hit rate is needed to pay? Spec 85 T2c INBLOCK_FILL was killed — read its report and say what is different.
- H3 Memory freed from fixed buffers turns into arena slots (≈ +2.1 MB per slot). Fixed: dense 3.62 GB (lm_head Q6_K
  0.53), drafter 0.523, staging 0.22, lane state 0.395, residual 0.35–0.40 (spec 73 FACTS §Memory ledger). Ideas that
  free ≥ 300 MB EXACTLY (e.g. certified top-k lm_head: cheap proxy logits + exact recompute of candidate rows + error
  bound proof, full Q6_K rows read on demand from the file) are in scope; say how exactness is proven.
- H4 τ without retraining and without extra rows (rows cost ~196 MB each, spec 76). Multi-candidate at flat rows is
  dead (spec 86, Δτ = 0). Self-draft resident-only is dead (spec 04). Only propose τ ideas with a new mechanism.

For EACH idea: mechanism (1 paragraph); which of H1–H4; the measured result it relies on (path) and the closest killed
idea + why this one differs; expected tok/s with DERIVED/GUESS label and arithmetic on the P0 ledger
tok/s = 2.4295·1000 / (MB_phys/4.25 + idle_ms); cheapest offline test (the trace is at git HEAD
spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl, the simulator in 87-agy-idea-loop/sim/);
files touched. At least 8 ideas. Rank by gain ÷ test cost. Stop when out/r2/ideas.md is written; 5-line summary.
No new hardware, no more memory, no drafter retraining, exact output only.
