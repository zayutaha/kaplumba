# Tasks
- [ ] S1a expert-kernel microbench variant (agy, wt-64b)
- [x] S1a+S1a2 KILLED (4ab85e7 on agent/radical-64b; evidence/s1a). All 4 variants bitwise (sabotage caught) but best = 6.01 TFLOPS (tail 8/4/1, +0.3%); coop-M -13..16%; Fable quad -4..-12% despite 44-45% quad coverage on real skew. Baseline m32l in microbench = 5.8-6.0 TFLOPS vs 4.94 in production X3 → the production gap is NOT the kernel. Old: Fable "quad" design (implementation_notes "Fable follow-up 5"): descriptor census (singles/pairs/eligible
  quads, time-weighted) + down-only quad kernel benchmark replaying real lists, bitwise vs m32l. Run after S1a.
- [x] S1c DONE (037a664; evidence/s1c). Gap 4.475 s vs 3.81 s at microbench rate: fragmentation/padding across 3 chunks × ~10 subsets
  (+0.28 s), per-dispatch fixed cost (+0.17 s), low occupancy of small subsets (+0.21 s). Profiled mode does NOT lower kernel
  throughput. Empty-dispatch cost is ~7 us untraced (the 79 us in the trace is profiling inflation), so skipping empties is worth
  ~5 ms, not 54 ms.
- [x] S1d attempt 1 (evidence/s1d): the memory audit is useful. FULL unchunking costs +617 MB at paste5k and +1,267 MB at paste8k
  of scratch, so it's over budget. But the worker then added only an unused flag (a no-op), so its "gates pass" mean nothing.
  Reverted. The merge commit 978bc73 (radical-64a into radical-64b) was made by the worker on my instruction; it is kept.
- [x] S1d2 DONE (66f3449 on agent/radical-64b; Copilot after agy hit its quota; evidence/s1d2-verify). OP_TRACE: 1,042 merged dispatches,
  19,236 → 16,670 MoE dispatches. COORDINATOR ABAB x5 (bench_common/abab_paste5k.py): server TTFT median 12.3 → 12.1 s, ON ≤ OFF in 5/5
  pairs; prefill GPU 11,687 → 11,473 ms (-213 ms). Answers identical 10/10. Footprint (agy, evidence/fp, ABAB x3): +395 MB at paste5k / +347 MB at paste8k (within +500, but uses ~80% of the budget for -0.2 s); decode unchanged. Earlier note: Copilot's fresh ON paste5k is 15.61 GB
  vs an earlier OFF of 15.08 GB (+525 MB?), so a paired footprint is needed.
- [ ] (orig) S1d2 Merge WITHOUT unchunking (Fable follow-up 6): keep the per-chunk gather/intermediate buffers. For each subset, build ONE
  item list spanning all chunks, where each item carries its chunk index, and bind the (≤3) chunk buffers to one dispatch (or an
  argument buffer). Same per-row K order, results scattered to the original positions, so bitwise. Then optionally top up an
  expert's partial last tile with the next chunk's rows. Gates: 6/6 ident on vs off; dispatch count before/after (SPLASH_OP_TRACE);
  peak footprint (≤ +500 MB); paste5k ABAB ≥5.
- [x] (was) S1d Merge routed-expert dispatches across the chunks of a layer (one dispatch per subset over all chunks' rows, same
  per-row K order, so bitwise), plus fewer/fuller subsets. Step 1: does the chunk split exist for scratch memory? Measure the
  peak-memory cost (budget +500 MB). Then microbench → flag → paste5k ABAB. S1c estimate ~0.45-0.6 s GPU.
- [x] (was) S1b KILLED (no variant). S1c: find why production m32l runs 4.94 vs 5.8-6.0 in microbench (dispatch size/count 3,072, per-subset fragmentation, slot-plane layout, trace serialization). Measure only.
- [ ] (old) S1b integrate behind flag
- [x] S2a DONE (48033e6 on agent/prefill8s-s2; evidence/s2a). The CPU shared expert is bitwise equal to the GPU fused path (35M elements, 0
  mismatches; sabotage caught) at M=2048/4788. CPU 28-30 ms per 4788-row layer (1.56-1.65 TFLOPS); GPU unaffected (+0.1-0.2%).
- [x] S2b DONE (64dc856 on agent/prefill8s-s2; Copilot; evidence/s2b-verify). COORDINATOR ABAB x5: server TTFT 12.1 → 11.8 s (5/5 pairs),
  answers identical 10/10. Footprint -80 MB (5k) / -72 MB (8k); decode unchanged (evidence/fp). CLEAN WIN.
- [ ] (orig) S2b Wire it into prefill behind SPLASH_CPU_SHARED_EXPERT=1: the CPU computes each chunk's shared expert while the GPU runs routed
  experts; the GPU skips the shared tiles and waits on an event before combine (Fable follow-up 5 §3). Gates: 6/6 ident bitwise,
  paste5k ABAB ≥5, peak footprint, decode unchanged. NOTE: this branch is from P3.1 (5d37493); S1d/S3b are on agent/radical-64a,
  so a merge comes later.
- [x] (was) S2a CPU shared-expert branch, step 1 (agy, wt-65s2, from P3.1 5d37493): a whole-job CPU entry point that computes one
  chunk's shared expert (gate+up → the same rounded SiLU·product → down, as moe_gguf.metal:634) with the CpuColumnSplit event
  handoff (Fable follow-up 5 §3). Gates: bitwise vs the GPU fused shared path on real layer-0/2 inputs at 2048 and 4788 rows;
  a sabotage run; timing CPU-alone vs concurrent with GPU experts. No engine dispatch change yet.
- [ ] S2 whole CPU jobs
- [ ] S3 slot copy / conversions
- [ ] S4 scale check
- [x] R1 DONE (256e462 on agent/radical-64a; evidence/r1). Only 0.21 GB re-read (all slot evictions; 0 speculative waste). Unique-expert floor 45.3 GB request / ~46.1 GB physical; ≤40 GB UNATTAINABLE by caching. 800 storage lane stays at ~6.0 s best case. Re-read audit (measure only, for 800 stretch): physical ranges read twice in paste5k; savable bytes within the slot budget. Target ~40 GB.
- [x] S3a DONE (0ad27df; evidence/s3a). Repack is 98% exposed: skipping its dispatch (not exact) cut paste5k prefill 11.73→11.10 s
  (ABAB x5), so up to ~0.64 s is recoverable by overlap. A separate-queue design is in the report.
- [x] S3b NEGATIVE (1c876aa on agent/prefill8s-s3; evidence/s3b). Bitwise 6/6, sabotage caught, memory -45 MB, but paste5k +149 ms
  SLOWER: double buffering inside the same 59-slot pool capped subsets at ≤29 slots, so subsets went 336 → 625 command buffers.
- [x] S3c KILLED (381a9cd; evidence/s3c). A slot is ~2.1 MB, so +500 MB buys only +5 slots/layer. Keeping subset capacity under double
  buffering needs +59/layer (~5.95 GB). With +480 MB it's still +216 ms slower (~600 vs 336 command buffers). Repack overlap is dead
  under the memory rule.
- [x] (orig) S3c Same overlap with a LARGER slot pool (the +500 MB prefill budget) so the subset capacity stays as today. First compute the
  bytes per slot and how many extra slots +500 MB buys; then rerun the S3b gates with SPLASH_REPACK_OVERLAP=1 plus the extra slots.
  Report the subset/command-buffer count on vs off.
- [x] (was) S3b Implement the repack overlap behind SPLASH_REPACK_OVERLAP=1: repack subset k+1 on a second queue while subset k's routed
  GEMMs run (MTLSharedEvent sync; generation check ExpertStore.cpp:1617; subset dispatch :4200). Gates: 6/6 ident bitwise on vs
  off, paste5k ABAB ≥5, peak footprint on vs off (≤ +500 MB), decode unchanged.
- [x] (was) S3a Repack overlap feasibility (agy, wt-65s3, measure only): in the paste5k timeline, is moe_expert_load (0.65 s)
  already overlapped or on the critical path? Use SPLASH_OP_TRACE (serialised) plus an untraced A/B of a build that skips the
  repack's GPU time cost (e.g. replay the same slots twice) to estimate the exposed share. Design the separate-queue option with
  sync points (ExpertStore.cpp:1617 generation check, :4200 subset dispatch).
- [ ] S3 options: (a) repack on a separate queue overlapping the next subset; (b) pre-repacked plane bytes on disk.

## Amendment A1 (2026-11-19): 600 tok/s hard floor 5k-16k (see spec.md A1, plan.md A1)
- [ ] T-A1 Baseline curve (measure only): 2k / paste5k / paste8k / ~12k / ~16k on the accepted build (S2b on; S1d2 on),
  ≥ 3 runs each, quiet machine. Record end-to-end tok/s, prefill GPU ms, SSD bytes + read wait, attention share
  (SPLASH_OP_TRACE), peak phys_footprint (/usr/bin/time -l). Check the context limit admits ~16k first. Files: new
  bench driver under evidence/ta1 only. Test: numbers reproduce within spread on a repeat.
- [ ] T-A2a Read-path audit paste5k: split 8.744 s vs 7.471 s by request size, readers, gaps, non-selected bytes.
- [ ] T-A2b Prefill-ordered packed expert layout (exact; checksum + corruption test). Depends on OQ-A2 for disk.
- [ ] T-A2c Storage feasibility gate: real paste5k read replay ≤ 7.0 s on the new layout, else report OQ-A1 and stop.
- [ ] T-A2d Earlier read start before layer 0; measure exposed read wait.
- [ ] T-A3a CPU co-compute for whole dense projections, bitwise; microbench → flag → ABAB.
- [ ] T-A3b Long-context attention: only if T-A1 shows > ~10% of 16k prefill.
- [ ] T-A3c Remove exposed repack (0.64 s) with no extra memory.
- [ ] T-A4 Short-prompt gate: every new flag off below 2,048 tokens; short/chat4/mid ABAB no slower.
- [ ] T-A5 Integration: all accepted flags, ABAB ≥ 5 on paste5k/8k/16k, all R-A5 gates, final report to user.
