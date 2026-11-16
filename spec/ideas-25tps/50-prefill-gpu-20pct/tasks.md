# tasks — spec/ideas-25tps/50

- [ ] T0 GPU peak microkernel + per-kernel efficiency at real prefill shapes; ranked recoverable-ms table in
  implementation_notes.md. Test: repeatable (median of ≥5, spread).
- [ ] T1 Dense prefill tile / q80 path speedup, bit-identical. Files: gguf_linear.metal, common/gguf_*.h, abi/Gguf.h,
  ops/LinearGguf.cpp. Test: bitwise identity on real shapes + sabotage; microbench before/after.
- [ ] T2 moe_expert_load bandwidth (gguf_repack.metal). Test: bitwise slot contents identical + sabotage; GB/s before/after.
- [ ] T3 Fusions (hyper_connection, bf16→f32 conversions) where per-element op order is unchanged. Test: bitwise.
- [ ] T4 (coordinate first) MoE expert kernel at prefill row counts — proposal only unless coordinator approves file access.
- [ ] T5 End-to-end paste GPU ms (SPLASH_GPU_OP_TIMES) ≤ 9.5 s, identity PASS, decode unchanged, footprint unchanged.
