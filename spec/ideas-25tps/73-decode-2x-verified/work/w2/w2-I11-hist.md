verdict: KILL

killing fact (if KILL): the grid-stride/one-wave dense-tile sub-idea was already BUILT as `SPLASH_DENSE_PF2=1` (`gguf_staged_steps_pf2`) and measured **0%** — 3 interleaved A/B pairs 0.0382/0.0382, 0.0383/0.0393, 0.0382/0.0382 ms, bit-identity unverified, "Do not enable"; dense dispatch fusion itself measured 0.041 ms/cycle vs a 3 ms gate (70 T16) — `spec/ideas-25tps/19-dense-kernel-bandwidth/implementation_notes.md:9-14`, `work/w0/w0-F8a-b.md:6`, `work/w0/w0-F8c-a.md:94`, `FACTS.md:119`.

recomputed gain (physics angle): the five claimed savings sum to 9.28 ms/cycle (2.66+2.65+2.05+1.5+0.42), but they are NOT additive — all five hit the same ~15 ms dense bucket / single command graph (`work/w1/w1-L22-inte.md:53`). Cap at the largest single item: 168.2−2.66 = 165.54 ms/cycle → 1000·2.055/165.54 = **12.41 tok/s (+0.22, ≤+1.8%)** — DERIVED from `FACTS.md:15`; history says GPU −20% → only −7 ms wall (`work/w0/w0-F8a-a.md:81`), so the realisable wall cut is <1 ms → <+0.1 tok/s, inside the ±0.2–1.0 tok/s spread. 24.4 needs −84 ms/cycle (`FACTS.md:32`); deleting ALL fixed work G=32.73 ms yields only 14.7 tok/s (`FACTS.md:138`). The whole bundle covers ≤11% of the required cut.

what would prove it offline (if SURVIVES/UNSURE): N/A (KILL).

notes:
- Dense row skip (GB1-07/GD-09): sampler half already shipped; dense half is weight-bound full tiles — `gguf_linear.metal:142-143` ("32-row tile at three lanes costs what it costs at four"), `70-sixteen-at-10gb/ideas/SHORTLIST.md:58-60` ("upper bound on ALU work, not wall-clock"); own source says kill if fixed cost.
- CPU shared expert (GF1-10): already fused in the same MoE kernel with a fixed partial-sum order (`moe.metal:12`); in-window shared expert KILL ≤1–2 ms, shared tiles already resident=1 (`work/w0/w0-F8a-a.md:79`); CPU dense P16 built+rejected non-deterministic (`SIXTY_LOG.md:401-405`); whole dense bucket on CPU caps 13.0 tok/s (`work/w1/w1-L28-cont.md:90-92`).
- lm_head fusion (GD-10): head buffer already shared (508.8 MB `shared target/head.bin`; `work/w1/w1-L26-inte.md:28-31` says head/norm reuse done); sibling-engine concat fusion measured −2.3% (`spec/engine-performance/spec.md:45,179`, different engine — caution, not the kill); 2.65 ms is +1.5%, inside spread.
- Draft reorder (GD-14): `draft_attention_reorder` still called ≈5×/cycle (`DFlashDraft.cpp:296`, `DraftAttention.cpp:203-215`); 5 dispatches × 0.041 ms ≤0.205 ms (DERIVED), below its never-measured 0.42 ms GUESS and inside spread.
- Dead-list check: all five sub-ideas are already shipped, already measured and killed (19/70 T16), or blocked by the fixed-order fused shared-expert invariant; no changed condition with numbers is claimed.
- No exactness or memory kill is needed: bundle is 0 MB (+8 MB scratch); it dies on history and magnitude, not on output change.
