# tasks — spec/ideas-25tps/50

- [x] T0 (2d956ca, 84d2d7f, becb2e9; notes bd752f1d)  GPU peak microkernel + per-kernel efficiency at real prefill shapes; ranked recoverable-ms table in
  implementation_notes.md. Test: repeatable (median of ≥5, spread).
- [x] T1 NEGATIVE (SG8 256-row tile identical but +0.7..4.5% slower; reverted)  Dense prefill tile / q80 path speedup, bit-identical. Files: gguf_linear.metal, common/gguf_*.h, abi/Gguf.h,
  ops/LinearGguf.cpp. Test: bitwise identity on real shapes + sabotage; microbench before/after.
- [ ] T2 NOT DONE (upper bound 0.15-0.2 s)  moe_expert_load bandwidth (gguf_repack.metal). Test: bitwise slot contents identical + sabotage; GB/s before/after.
- [ ] T3 NOT DONE (<=0.3 s)  Fusions (hyper_connection, bf16→f32 conversions) where per-element op order is unchanged. Test: bitwise.
- [x] T4 NEGATIVE (M64 +38%, KS64 +39%; see notes, evidence/)  (coordinate first) MoE expert kernel at prefill row counts — proposal only unless coordinator approves file access.
- [ ] T5 NOT RUN (no kernel change to validate; serve-native busy)  End-to-end paste GPU ms (SPLASH_GPU_OP_TIMES) ≤ 9.5 s, identity PASS, decode unchanged, footprint unchanged.
