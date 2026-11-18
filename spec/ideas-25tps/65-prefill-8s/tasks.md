# Tasks
- [ ] S1a expert-kernel microbench variant (agy, wt-64b)
- [x] S1a+S1a2 KILLED (4ab85e7 on agent/radical-64b; evidence/s1a). All 4 variants bitwise (sabotage caught) but best = 6.01 TFLOPS (tail 8/4/1, +0.3%); coop-M -13..16%; Fable quad -4..-12% despite 44-45% quad coverage on real skew. Baseline m32l in microbench = 5.8-6.0 TFLOPS vs 4.94 in production X3 → the production gap is NOT the kernel. Old: Fable "quad" design (implementation_notes "Fable follow-up 5"): descriptor census (singles/pairs/eligible
  quads, time-weighted) + down-only quad kernel benchmark replaying real lists, bitwise vs m32l. Run after S1a.
- [ ] S1b KILLED (no variant). NEW S1c: find why production m32l runs 4.94 vs 5.8-6.0 in microbench (dispatch size/count 3,072, per-subset fragmentation, slot-plane layout, trace serialization). Measure only.
- [ ] (old) S1b integrate behind flag
- [ ] S2a CPU shared-expert branch, step 1 (agy, wt-65s2, from P3.1 5d37493): a whole-job CPU entry point that computes one
  chunk's shared expert (gate+up → the same rounded SiLU·product → down, as moe_gguf.metal:634) with the CpuColumnSplit event
  handoff (Fable follow-up 5 §3). Gates: bitwise vs the GPU fused shared path on real layer-0/2 inputs at 2048 and 4788 rows;
  a sabotage run; timing CPU-alone vs concurrent with GPU experts. No engine dispatch change yet.
- [ ] S2 whole CPU jobs
- [ ] S3 slot copy / conversions
- [ ] S4 scale check
- [x] R1 DONE (256e462 on agent/radical-64a; evidence/r1). Only 0.21 GB re-read (all slot evictions; 0 speculative waste). Unique-expert floor 45.3 GB request / ~46.1 GB physical; ≤40 GB UNATTAINABLE by caching. 800 storage lane stays at ~6.0 s best case. Re-read audit (measure only, for 800 stretch): physical ranges read twice in paste5k; savable bytes within the slot budget. Target ~40 GB.
- [ ] S3a Repack overlap feasibility (agy, wt-65s3, measure only): in the paste5k timeline, is moe_expert_load (0.65 s)
  already overlapped or on the critical path? Use SPLASH_OP_TRACE (serialised) plus an untraced A/B of a build that skips the
  repack's GPU time cost (e.g. replay the same slots twice) to estimate the exposed share. Design the separate-queue option with
  sync points (ExpertStore.cpp:1617 generation check, :4200 subset dispatch).
- [ ] S3 options: (a) repack on a separate queue overlapping the next subset; (b) pre-repacked plane bytes on disk.
