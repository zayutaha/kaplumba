# Tasks: Decode $\ge 18.0\text{ tok/s}$ ($\le 4\text{k}$) and $\ge 16.0\text{ tok/s}$ ($16\text{k}$)

- [x] **T1 — Implement indexed quad-shuffle word sharing in `linear_gemv_ishizuki_k3_fused2_2col`.**
  - Files: `crates/kernels/src/linear_repacked.metal`, `crates/engine/tests/fused_bit_exact.rs`.
  - Intent: Replace individual word loads in `linear_gemv_ishizuki_k3_fused2_2col` with 4-lane indexed quad shuffle (`quad_shuffle`) word sharing, halving word loads from 64 to 32 per tile and accelerating `gate_up` GEMV.
  - Testing: Sabotaged `quad_target = 0u` in `linear_repacked.metal` and ran `cargo test -p kaplumba-engine --test fused_bit_exact fused2_2col_matches_two_independent_encodes`. Verified test failed with assertion failure (`fused2_2col: output A differs from independent encode`). Reverted sabotage. Confirmed all 5/5 tests passed in `fused_bit_exact` and 19/19 passed in `probe_mlpdispatch_tree`. Commit.

- [x] **T2 — Consolidate Metal Command Buffer dispatch rolling.**
  - Files: `crates/kernels/src/encoder.rs`, `crates/engine/src/model.rs`.
  - Intent: Increase `DEFERRED_SPARSE_DISPATCHES_PER_BUFFER` from 100 to 350 and add dynamic knob `deferred_sparse_dispatches_per_buffer()` to reduce command buffer rollover frequency from 6 down to 2 per decode step.
  - Testing: Sabotaged `DEFERRED_SPARSE_DISPATCHES_PER_BUFFER = 1` and ran `cargo test -p kaplumba-kernels --lib deferred_decode_sized_step_fits_below_the_buffer_limit`. Verified test failed with `panicked at InvalidInput("deferred command-buffer limit 32 exceeded")`. Reverted sabotage and updated assertion; verified test passed. Commit.

- [ ] **T3 — Implement active vocabulary candidate gating in `encode_lm_head`.**
  - Files: `crates/engine/src/model.rs`.
  - Intent: Evaluate active vocabulary candidate subset first in `encode_lm_head`; bypass tail 200,000 vocabulary projections when top candidate logit margin is unambiguous.
  - Testing: Sabotage margin check to force full fallback and verify bit-exact agreement against baseline. Commit.

- [ ] **T4 — Tune attention workgroup parallelization at 8k–16k contexts.**
  - Files: `crates/kernels/src/attention.rs`.
  - Intent: Verify one-wave workgroup partitioning across the 10 full-attention layers for 8,192 and 16,384 keys to maintain attention overhead $\le 5.5\text{ ms}$.
  - Testing: Sabotage scale in attention kernel and verify fail-first behavior in `attention_single_pass_bit_exact`. Revert sabotage. Verify all 8/8 tests pass. Commit.

- [ ] **T5 — End-to-end acceptance benchmarking across short, 2k, 4k, 8k, and 16k contexts.**
  - Files: `spec/decode-18tps-4k-16tps-16k/implementation_notes.md`.
  - Intent: Execute canonical 32-token decode runs across short, 2k, 4k, 8k, and 16k tokens under greedy and chat sampling (`temperature = 1.0, top_k = 64, top_p = 0.95`). Record throughput, verify zero swap growth, and verify coherent token generation.
  - Testing: Verify AC1, AC2, AC3, AC4, and AC5. Commit.
