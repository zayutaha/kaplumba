# tasks — spec/ideas-25tps/50

- [x] T0 (2d956ca, 84d2d7f, becb2e9; notes bd752f1d)  GPU peak microkernel + per-kernel efficiency at real prefill shapes; ranked recoverable-ms table in
  implementation_notes.md. Test: repeatable (median of ≥5, spread).
- [x] T1 NEGATIVE (SG8 256-row tile identical but +0.7..4.5% slower; reverted)  Dense prefill tile / q80 path speedup, bit-identical. Files: gguf_linear.metal, common/gguf_*.h, abi/Gguf.h,
  ops/LinearGguf.cpp. Test: bitwise identity on real shapes + sabotage; microbench before/after.
- [x] T2 DONE e157ed3 (-11..-41% per format, bit-identical arena)  moe_expert_load bandwidth (gguf_repack.metal). Test: bitwise slot contents identical + sabotage; GB/s before/after.
- [x] T3 analysed, not implemented (<=0.1 s, needs spec 49's call sites)  Fusions (hyper_connection, bf16→f32 conversions) where per-element op order is unchanged. Test: bitwise.
- [x] T4 NEGATIVE (M64 +38%, KS64 +39%; see notes, evidence/)  (coordinate first) MoE expert kernel at prefill row counts — proposal only unless coordinator approves file access.
- [ ] T5 NOT RUN (no kernel change to validate; serve-native busy)  End-to-end paste GPU ms (SPLASH_GPU_OP_TIMES) ≤ 9.5 s, identity PASS, decode unchanged, footprint unchanged.
- [x] T6 RESOLVED (no in-situ penalty; bookkeeping gap; +0.63 s moe_gather_rows regression in 565dced)  (coordinator 2026-11-16) In-situ gap: profile q80 1.98 s vs ~1.16 s bottom-up; MoE 4.4 s vs ~3.6 s microbench (~1.6 s total).
  Hypotheses to test with numbers: (a) sustained-load GPU clock/thermal throttle (run the microbench continuously 15-20 s vs bursts;
  per-second TFLOPS curve), (b) chunk row counts 4792/3=1597 rows -> partial 128-row tiles / per-dispatch rows (per-dispatch profile
  with rows), (c) SPLASH_GPU_OP_TIMES timestamp overhead (compare attributed vs wall of a run without it), (d) SSD DMA / staging traffic
  disturbing GPU caches (microbench while ssdbench reads at 6 GB/s), (e) other host load. Fix whatever is software-fixable, bit-exact.
- [x] T7 proposal written (+T8 gather) (coordinator) Dead compute in the last layer: drafter reads target layers [5,15,25,35,45] (draft config dflash_config.target_layer_ids);
  layer 47's post-mixer work (ssm_out/attn_output, hc combine, shexp, routed MoE + its ~885 MB expert reads) is dead for all prompt rows
  except the last one (KV/GDN state still computed). Expected ~1-2%. Files are spec 49's (model/*): write the proposal with exact
  touchpoints in implementation_notes.md; the coordinator assigns the edit.
- [ ] T2/T3 as above remain wanted (every 0.1 s counts: 465 tok/s on 4,792 tokens needs <= 10.3 s wall).
