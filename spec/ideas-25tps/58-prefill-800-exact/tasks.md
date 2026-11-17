# Tasks — spec/ideas-25tps/58

Gate for every product task (T1-T4): 4/4 md5 identity vs build-ref; sabotage of the new path makes identity fail;
ABAB ×3 vs previous accepted build (paste5k, paste8k, followup) with median paste5k TTFT faster beyond spread;
fp_peak not above; followup unchanged. Rejected tasks are recorded with numbers and reverted.

- [x] T0 (done 2026-11-16, see implementation_notes 'T0 update') Worktree wt-58 from e67ec88, build, freeze `build-ref/`; op-trace profile of paste5k (build-prof, not
  committed); refreshed time table in implementation_notes.md. Also record whether spec 57 T4 2-layer lookahead is
  actually active (server.log printed `depth=1`).
- [x] T1 REJECTED 2026-11-17 (narrow 2-simdgroup hc-down tile): identity PASS, sabotage v2 fails loud, ABAB x5 paste5k median +0.18 s, 0/5 faster, paste8k slower. Reverted; numbers in implementation_notes 'T1 hc-down narrow tile'.
- [x] T2b (2026-11-17) REJECTED after two failed designs (event wait: 512-buffer limit; host-step gate: bad_function_call, md5 mismatch); reverted; notes 'T2b'. T2 plain e16ec1c stays accepted.
- [ ] T2 Pre-GPU host time off the TTFT path (R2). Files: Runtime.cpp, ExpertStore.cpp. Test: timestamps of
  - STATUS 2026-11-17: ACCEPTED as plain e16ec1c (T2b not built). ABAB x5 paired paste5k median -0.297 s, 5/5 faster; paste8k median +0.21%; fp_peak not above; identity PASS; sabotage fails loud. See implementation_notes 'T2 re-gate'.
  pre-GPU span before/after, then gate.
- [ ] T3 Gather fused into MoE gate_up (R3). Files: moe_gguf.metal, ops/MoE.*. Test: bitwise expert output vs
  old path on a captured layer, then gate.
- [ ] T4 Indexer score + router tiles (R4). T4a router 64-row tile ACCEPTED (engine 5a40b27; paste5k median -0.09 s, 4/5 faster; see notes 'T4a'). T4b indexer 16-row tile REJECTED (paste5k median +0.03 s, 2/5 faster; reverted; notes 'T4b'). Test: bitwise vs old, then gate.
- [x] T5 ANE feasibility report (R5). NO-GO (4fc20a6a): ANE fp16 10.9 TFLOPS at 2560x6144 with GPU unaffected, but not exact (56% bit-identical, rms floor ~5e-4, 5.6% rel. error on small-scale layers), Q8_0 block-32 scales fall back to CPU, K-quants not representable, fp16 weights +0.94 B/param memory. Projected TTFT 10-11 s at best.
- [x] T6 integration ACCEPTED 2026-11-17: branch agent/prefill-58-int 681fb7b (T2,T4a,T16,T11 + T7), identity x3 = ref; ABAB x3 vs build-ref paste5k -0.81 s (3/3, 12.61/12.89/12.22 -> 11.80/12.01/11.41), paste8k -0.86 s (2/3), followup -0.05..-0.18 s, fp_peak not higher. evidence/t6. T21b (wt-58-cpu 8619e52) still to be merged in.
- [x] T7 (R6) Last layer: ACCEPTED 2026-11-17, commit 37b4ead (merged 314c0ae). Paste5k median -0.132 s, 4/5 faster; paste8k median -0.232 s 4/5; fp_peak median not above; identity 4/4. OPEN CAVEAT: sabotage left paste5k md5 unchanged although T7 runs on paste5k (notes "T7 last-layer rows").
  last row; K/V and indexer keys keep all rows. Gate as T1-T4.
- [ ] T8 (R8) 24-row MoE step. Gate as T1-T4.
- [ ] T9 (R7) MoE kernel limiter: microbenchmark → root cause → fix. Gate as T1-T4. Do before T7/T8.
- [ ] T10 (R9, fallback R9b) One chunk per command (or merged expert tiling). Worktree wt-58-chunk. Gate per Amendment 2.
- [x] T11 (R10) 8-row MoE tail step. COMMIT 19a5a7c (wt-58-chunk, branch agent/prefill-58-chunk). Bitwise PASS (in-process 603 and 2048 rows identical; sabotage DIFFERENT). Identity 4/4 (vs build-ref2). ABAB x5 paste5k median -0.04 s (4/5 faster), paste8k median -0.14 s (5/5), fp_peak median -0.04 GB. Kernel microbench NOT MEASURED (probe hits Metal 120 s timeout on first pipeline compile, 5/5 runs). Status: model gate PASS, microbench criterion open; see implementation_notes 'T11'.
- [ ] T12 (R11) sparse prefill attention: REJECTED at design 2026-11-17 (16-row tile ~45 KB and double buffer ~36 KB exceed the 32 KiB threadgroup limit; notes "T12"). Gate per Amendment 2.
- [ ] T13 (R12) hyper-connection fusions: combine->ffn-norm fused REJECTED 2026-11-17 (kernel -22% and bitwise, model paste5k median -0.009 s, 3/5, fp_peak median +0.008 GB; patch evidence/t13/T13-rejected.patch). Up->mix epilogue not attempted. Notes "T13".
- [x] T14 (R13) GDN scan staging/stores. FINAL 2026-11-17: ACCEPTED under Amendment 5 (bitwise identical; re-apply 677ef7b+762cf27). Earlier: REJECTED under Amendment 2 (see implementation_notes 'T15 / T14'); commits 677ef7b, 762cf27 reverted in agent/prefill-58-attn. Gate per Amendment 2.
- [ ] T15 (R14) expert_load IQ3_S sign permutation. STATUS 2026-11-17: REJECTED with T14 (combined gate, see implementation_notes); commit 578ac76 reverted in agent/prefill-58-attn. Gate per Amendment 2.
(T8 superseded by T11. T7 now includes the layer-47 indexer rows, Amendment 4.)
- [x] T16 (R15) PLE stage read throughput. ACCEPTED engine 5b98b36 (prefill-only 32-thread PLE reader pool; shared pool
  unchanged for decode). PLE stage 482-541 -> 140-183 ms (target <=250 ms met); reads/s 57k -> 90k. Gate: paste5k paired
  median -0.31 s, 10/10 faster; paste8k -0.50 s, 10/10 faster; followup within spread; identity 4/4; sabotage fails
  (identity v2 + unit test). FLAG for coordinator: fp_peak paired median +0.005 GB (5/10 pairs above, at 0.01 GB
  resolution). Notes under 'T16'.
- [x] T10 R9 one chunk per command: REJECTED (identity: paste5k md5 9d4568c0 ≠ ref). Next: R9b merged expert tiling (T10b).
- [ ] T10b (R9b) cross-chunk merged expert tiling, chunk boundaries unchanged otherwise. wt-58-chunk. Amendment 5 gate if bitwise. STATUS 2026-11-17: NOT STARTED in product. Blocked on group-level MoE scratch and multi-source gather (see implementation_notes 'T10b'). STATUS 2026-11-17: agy patch is design-only (not wired in); the bitwise probe hit the 120 s first-submit timeout 8/8. Not accepted. r48/i.
- [x] T17 (R16) DONE f36ea32f: matrix path = FP32 ALUs (7.74 TFLOPS), no exact spare pipe; ceiling confirmed.
- [x] T18 (R17) REJECTED 2026-11-17 after 3 agy rounds: in-process bitwise test passes, but the model gives mid 1b7c4cce and paste5k d8b03581 (wrong); round 3 also drops resident experts at every decode<->prefill switch. evidence/t18b, r48/g.
- [x] T19a (R18 research) DONE ec1695bd + concur2/cpumix logs: GPU matmul bitwise == CPU sgemm; GPU unaffected by CPU load; CPU 3.2-3.4 TFLOPS.
- [ ] T19b (R18a) CPU dequant bitwise == GPU dequant32 for every dense + expert format. wt-58-cpu. Test: GPU dump compare, sabotage.
- [ ] T19c (R18b) CPU matmul worker (NEON dequant panels + Accelerate sgemm), bitwise vs production GPU kernel on real weights, >= 2.8 TFLOPS incl. dequant.
- [x] T19d (R18c) REJECTED 2026-11-17: paste5k md5 wrong + non-deterministic (evidence/t19d); user dropped the look-ahead. Replaced by R20 (Amendment 12).
- [ ] T19e (R18d) routed experts on the CPU (after T10b/T11/T18).
- [x] T20a-c (R19) REJECTED 2026-11-17 (engine 83906ed: serial default, all/levels/window opt-in). Identity 3/3 + both sabotages detected; levels paste5k +0.22 s 0/5, window +0.13 s, barrier-all parity. Root cause: 3112 dispatches -> 2593 levels (~1.2 per level): chunks share prefill scratch (normalized/low/gate/branch/zeros), so there is almost no independent work; per-chunk scratch would raise memory. T20d event API (8dc0ff7) KEPT for T19d.
- [x] T21a (R20a) PASS (coordinator verdict 2026-11-17): q6_K GDN attn_qkv K=2560 N=10240, c=83.75% GPU: combined 10.80 vs 12.47 ms (-15.4%, M=1664), 9.56 vs 11.26 ms (-17.8%, M=1460); 0 mismatches + sabotage detected at 6/6; GPU contention <=0.5%. The separate wait-median gate is waived: wall time already includes the wait, and the bench wait reading includes queued GPU work. Engine 8c24c10, 089295b; spec 7214add7, b6472819. Product needs a whole-M row block (fp32 activation copy 17-84 MB) carved from the lend.
- [x] T21b (R20b) ACCEPTED 2026-11-17 under Amendment 5 (bitwise; microbench -15% at T21a; model not slower): engine 8619e52 (wt-58-cpu, SPLASH_PREFILL_CPU_SPLIT). Identity x3 = ref, sabotage detected. ABAB x5: paste5k -0.20 s median (3/5), paste8k -0.29 s (5/5), followup unchanged; fp_peak median 15.00 -> 14.91 GB. Spec 343be946.
- [ ] T21b2 (R20b) extend the split to the remaining large dense projections (GDN attn_gate, attention q/k/v, attention and GDN output projections, shared expert), each with its own balance point; identity x3, sabotage, ABAB x5 vs flag off.
- [ ] T21c (R20c) CPU share of expert tiles.
- [x] Tf pre-GPU host-time patch (agy r48/f) REJECTED 2026-11-17: identity 3/3, but paste5k +0.29..+0.46 s slower and followup turn 1 ~+1.4 s; it stopped preserving cached experts on lend. evidence/tf.
