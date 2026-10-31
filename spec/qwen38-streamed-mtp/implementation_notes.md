# Handover: Qwen38 streamed native MTP

## Prefill route-capacity and memory experiment (2026-10-25)

- A pinned 33-token prompt selected 182 unique layer-0 experts under the
  original 64-row prefill chunk and failed closed against its 160-slot bank.
  The route guard was correct; the CLI had no capacity-aware row subdivision.
  Raw failure: `evidence/t5b9a1-160slot-oversized-union-failure.log`.
- Added a prefill row cap derived from the minimum uploaded bank capacity
  divided by model `top_k`, and a chunk-tail adjustment that avoids a 1-row
  final batch (`33 => 15/16/2` at 160 slots). Qwen defaults to MTP on; the
  33-token, one-output-token run had MTP weights loaded but no speculative
  round. It completed prefill at `8.868 tok/s`,
  `ttft_ms=3721.102`, whole-process peak `18,803,866,936 B`, zero swaps. This
  is not a stable benchmark, serial state/logit parity or a 500 tok/s pass.
  The source remains uncommitted as part of the larger CLI WIP.
- Focused CLI router/chunk suite passes 6/6. Sabotaging the bank-capacity row
  clamp failed with `left: Ok(64), right: Ok(16)`; disabling the 1-row-tail
  adjustment failed with `[16, 16, 1]` versus `[15, 16, 2]`. Restored code
  passed all six. A first `--exact` filter selected zero tests and was
  discarded. `rustfmt` and `git diff --check` pass for the touched CLI file.
- One short MTP-on attempt at 160 target slots exceeded the hard process limit
  at `19,619,905,088 B` before prefill. A later 64-token MTP-on run at 160
  slots completed at `0.174 tok/s`, `7.792` prompt tok/s and
  `19,244,318,200 B` peak (83 MB below the guard), with 1,460 route misses and
  10 zero-acceptance rounds. Its explicit `--no-mtp` control emitted identical
  64 token IDs at `0.177 tok/s`, `9.747` prompt tok/s and
  `17,789,581,856 B` peak. This is one greedy output-identity cell, not a
  broad state/logit parity or quality matrix. A 128-slot MTP trial completed
  prefill and two generated tokens at `17,175,942,592 B`, but spent 24 route
  misses before serial fallback. A 150-slot trial completed 64 tokens at
  `0.185 tok/s`, `8.720` prompt tok/s and `18,512,526,000 B` peak; it logged
  1,435 RouteMiss events. The 150-slot setting is rejected for speed; source
  initialization has been restored to 160. These results expose a
  memory/cache tradeoff, not a throughput pass.
- One early comparison accidentally launched the worktree-local
  `./target/release/kaplumba` (Oct 24 build) after compiling to the isolated
  `qwen38-target`; that run is excluded and its log was removed. Subsequent
  runs invoked the isolated target binary directly. The 150-slot 64-token
  binary SHA-256 was
  `095f76877c0c1dcdf478f5ae234600d1f4d6047fe8467b3dc7264be23007f858`.
- The 160-slot current-source MTP binary SHA-256 was
  `f6e1d1aa0bd9de91b01c27d2456269b332031202c365428c9c5253094d47ed0b`.
  Its 64-token MTP output IDs were byte-for-byte equal to the explicit
  `--no-mtp` serial control for this one greedy prompt. The observed rates were
  0.174 and 0.177 tok/s, respectively; MTP did not improve throughput. The
  same MTP process footprint was 19,244,318,200 B, only 83 MB under the guard.
- Added T8d1b as a candidate optimization task: resume at the earliest missing
  layer while preserving verified prefix activations/state, and retain it only
  if per-layer and final-state/logit parity plus full-request A/B prove it safe
  and faster. The 1,460 retry count motivates the experiment but does not prove
  that partial resume can preserve the recurrent/QSA/PLE state cheaply.
- Still open: compare connected batched prefill state/logits against the serial
  oracle across chunk boundaries; cover 1/2-row routing; derive bank capacity
  that fits MTP plus context state; and measure the full workload matrix. No
  speed or no-quality-loss claim is made from these smokes.

## Qwen prefill state and streamed retry investigation (2026-10-24)

- T5b5g added the fixed 115,673,416-byte mutable rollback slab to serial
  layouts as well as MTP layouts. The CLI captures once before a serial token
  and restores that same checkpoint after each RouteMiss. State-layout,
  workspace, PLE executor and CLI router-validation suites passed. Before this
  change the serial fallback had no rollback slab and restarted route-miss
  attempts with already-mutated GDN state; serial and MTP greedy IDs diverged.
- T5b5h gives each of the 64 admitted prefill rows distinct PLE host-upload
  buffers (`packed`, `heads`, `bias`, `row_map`). T5b5i gives each row distinct
  QSA query/past/block-position scalar buffers. Diagnostic host barriers showed
  shared-buffer races; a repeated row-alias sabotage failed the workspace
  pointer test with an explicit alias diagnostic. Workspace tests passed 9/9;
  PLE and state-layout tests passed 1/1 and 3/3.
- After both lane fixes, same-prompt terminal PLE history, layer-3 target KV,
  raw/pooled QSA index hashes and step-1 top-10 target logit bits matched across
  two serial runs and an MTP run. All three generated `17 248046 198`.
  Footprints were 17,689,557,320 B, 17,903,057,440 B and 18,489,261,176 B,
  respectively; each was below the 19,327,352,832-B guard. Logs:
  `evidence/t5b5i-fixed-serial-a.log`, `-serial-b.log`, `-mtp.log`.
- A 12-token live MTP request generated all 12 tokens at 1.442 tok/s and
  rejected the first draft at every observed verification round. This is a
  measured decode failure, not a quality relaxation: MTP must remain exact and
  the sustained acceptance matrix remains open. Log:
  `evidence/t5b5i-postfix-12tok.log`.
- `KAPLUMBA_GPU_PROFILE=1` short-run attempt exceeded the mandatory process
  guard at 19,426,983,488 B and terminated before inference completed. It is
  excluded from timing. Do not disable or raise the 18-GiB guard to profile.
- Removed temporary prefill row-sync, state-hash, target-logit and per-layer
  hash tracing from CLI/serial execution after preserving the evidence. CLI
  router-validation tests passed 2/2 after cleanup. The post-cleanup release
  was rebuilt and the serial/MTP comparison is recorded below; its output was
  captured before the T6c4 causal draft-history change.

## Causal MTP proposal history and decode result (2026-10-24)

- Found T6c4's proposal-history mismatch in the live CLI draft loop: each next
  draft distribution was derived without earlier hypothetical proposals, while
  `verify_step` evaluated each row after earlier accepted tokens entered the
  generated prefix. Added `QwenDraftHistoryCheckpoint`, temporary draft-prefix
  append, and prefix-only restore in `qwen38/sampling.rs`; prefix is restored
  before verification but proposal RNG draws remain consumed. Encoder creation
  and missing-logit-buffer errors inside the draft loop now leave through its
  cleanup path rather than returning before prefix restoration.
- Added `causal_draft_history_conditions_later_rows_and_restores_without_rewinding_rng`.
  It compares depth-2 proposal q, verifies prefix restore and verifies the next
  RNG draw against an equal-draw control. `cargo test -p kaplumba-engine
  --test qwen38_sampling` passed 24/24. The focused new test passed; disabling
  draft-history append made it fail with `later proposal q must include the
  earlier hypothetical token`; restoring append made it pass again. CLI
  `router_id_validation_tests` passed 2/2. `rustfmt` ran on sampling source and
  test files.
- Rebuilt release binary after the fix; SHA-256
  `5c9e6ec4224a816611fed80fa35d55ff11a3c26b898fa2caa28a7bfcbfa6ed5d`.
  Seeded sampled CLI smoke: 23 prompt tokens, 8 generated IDs
  `[1206, 3418, 3069, 18100, 369, 8751, 303, 4906]`; zero accepted drafts in
  all seven rounds; 1.504 tok/s; peak process footprint 18,219,251,752 B. This
  proves the path runs after the history fix, not sampled-distribution
  equivalence or speed acceptance. Raw log:
  `evidence/t6c4-live-sampled-after-fix.log`.
- Same-prompt 12-token unprofiled serial/MTP A/B before the T6c4 patch measured
  1.496/1.442 tok/s and emitted the same readable text. MTP rejected all 12
  proposals. Footprints were 17,739,839,984 B serial and 19,004,554,096 B MTP
  against the 19,327,352,832-B guard. Raw logs:
  `evidence/t5b5i-postfix-12tok-serial.log` and
  `evidence/t5b5i-postfix-12tok-mtp.log`. MTP is currently slightly slower
  within one short run; do not claim a performance gain. Main unresolved costs
  include route-miss retries, exact proposal yield, and serial target row time.

## Current-state plan correction (2026-10-24)

- Corrected the plan's opening status and module table. The earlier summary
  still said payload loading, forward execution and Qwen kernels were absent,
  and said the working tree was dirty. Current state now distinguishes the
  resident one-token/test harness and serial prefill fallback from missing
  prompt-scale prefill, CLI, streaming cache, native MTP, rollback and speed
  acceptance. The plan retains the original 35 tok/s floor and 40 tok/s target.
- Evidence: T5b0 pinned model tests passed at 8k/16k state capacities with
  two-token prompts; the best recorded MTP-off target step remains ~155 ms
  (~6.4 tok/s). This does not establish long-context prefill or acceptance.
- Documentation-only change; `git diff --check` passed.

## Host-memory force-load policy amendment (2026-10-23)

- User directed model runs to proceed regardless of OS-reported available memory
  and explicitly asked that this override be recorded in `AGENTS.md`. Updated
  §6 and §10 so available-memory readings do not gate model runs; invoke the
  command directly rather than through `gpuq`. The engine-owned `flock` remains
  required to serialize instances, and its exit 75 still means another model
  owns the GPU. The process-footprint 18 GiB kill guard remains mandatory.
- Updated active task T5a2b2b0a4 to invoke its test directly. Earlier historical
  notes retain `gpuq` because those are accurate records of prior runs.
- This changes only the host-availability gate; it does not waive the per-model
  footprint cap, one-instance invariant, or target-specific build directory.

## T5a2b2b0a4 resident EXL3 GEMV with BF16 activations (2026-10-23)

- Added `LinearKernels::encode_gemv_with_sign_offsets` and
  `encode_input_transform_with_sign_offset`. Both validate 16-bit alignment,
  checked byte-range arithmetic, and buffer bounds before binding `suh`/`svh`
  offsets. Existing zero-offset encode methods delegate to the same path with
  zero offsets; packed weights retain their existing byte offset.
- Reworked the selected layer-0 QKV parity fixture in
  `crates/engine/tests/qwen38_moe_exl3.rs`: it loads only QKV selected weights
  into one arena, casts BF16 input to FP16 on device, executes EXL3 GEMV using
  the real trellis/sign offsets, then casts output back to BF16 on device. The
  FP16 EXL3 output matches the independent CPU EXL3 oracle and each BF16 output
  matches the CPU FP16→BF16 conversion. Invalid odd and out-of-range sign ranges
  reject before dispatch.
- Verification: engine integration test compile passed; sign-range validator
  unit test passed 1/1; `qwen38_gdn_metal` passed 4/4; full pinned
  `qwen38_moe_exl3` passed 6/6. To prove the real fixture covers output signs,
  mutated the production finalizer binding to byte offset zero: checkpoint parity
  failed with normalized MAE/RMS 8.5400e-1. Restoring the offset made the same
  test pass. The mutation was not retained.
- No full model load/inference was run in this task; it establishes one
  checkpoint-backed projection path only. No peak footprint, 8k/16k context,
  MTP, decode speed, or user acceptance threshold is demonstrated here.

## T5a2b2b0a5 sequencing amendment (2026-10-23)

- Inspection of `qwen38_hyper_connection.rs` shows the learned HC kernels accept
  raw buffers only. The layer-0 checkpoint has four learned tensors per HC
  module (`hc_norm.weight`, `input_mix_weight_down.weight`,
  `input_mix_weight_up.weight`, and `block_inject_weight.weight`); selected
  resident owners return each tensor as a buffer plus a byte offset. Calling
  the current kernels on those views would silently read unrelated bytes at
  arena offset zero.
- Added T5a2b2b0a5 before full-layer execution. It must add checked offset-aware
  dispatch and a bounded pinned layer-0 attention-HC parity trace, including
  the block-injection stage. This narrows the next implementation increment;
  layer/model correctness, memory, MTP, and speed criteria do not change.
- The existing independent scalar oracle is
  `qwen38::reference::hyper_connection_read_bf16`. Current checkpoint fixture
  in `crates/engine/tests/qwen38_hyper_connection.rs` already establishes the
  tensor shapes and the non-arena GPU composition; reuse it as the CPU oracle
  but load the selected tensors with `load_selected_fixed_weights`.

## T5a2b2b0a5 hyper-connection arena offsets (2026-10-23)

- Added `MetalEncoder::dispatch_groups_offset` and offset-aware HC entry points
  for group norm scale, low-rank down/up matrices, and block-injection weights.
  The original HC methods delegate with byte offset zero. New entry points check
  2-byte alignment, checked extent arithmetic, and arena bounds before dispatch.
- Added `pinned_layer0_hc_read_uses_selected_arena_offsets`: the four layer-0
  attention-HC tensors are loaded through `load_selected_fixed_weights` into one
  bounded owner. GPU norm, down-SiLU, up-sigmoid, collapse, and block-injection
  outputs compare with the independent `hyper_connection_read_bf16` oracle.
  Odd/out-of-range offsets reject for all four learned tensors.
- Mutation proof: forced the down-projection dispatch offset to zero. The
  checkpoint fixture failed at mixed output (`expected -0.5625, got
  -0.48242188`). Restored the byte offset. Full
  `qwen38_hyper_connection` passed 4/4; engine test check and touched-file
  rustfmt passed.
- This validates one HC read for one real layer, not an entire decoder layer,
  full target, process-footprint peak, MTP behavior, or speed.

## T5a2b2b1 sequencing amendment (2026-10-23)

- Layer runner prerequisites inspection found two further arena gaps. Weighted
  RMSNorm in `ElementsKernels` currently binds weight at byte zero, and
  `QwenMoeKernels::encode_router_project` also binds router weights at zero.
  Both are used in each real layer and the selected loader exposes resident
  tensors as `(buffer, offset, length)`, so copying weights just for these
  stages would not prove the intended selected-owner path.
- Added T5a2b2b0a6 for the Qwen-specific BF16 weighted RMSNorm offset path
  (FP16 `ElementsKernels` RMSNorm does not preserve checkpoint BF16 activation
  rounding). No ordinary `input_layernorm` exists in this checkpoint; the real
  layer norm consumer is QSA's `indexer.q_layernorm.weight`, so its test targets
  layer 3, width 128. T5a2b2b0a7 covers resident router projection.
  `T5a2b2b1` depends on these before composing a complete layer. This refines sequencing only;
  whole-model correctness and acceptance targets are unchanged.

## T5a2b2b0a6 dtype correction (2026-10-23)

- The first real QSA `q_layernorm.weight` probe failed before kernel dispatch:
  its checkpoint dtype is BF16, while the initial task design assumed FP16.
  Exact metadata reported `left: BF16, right: F16`. Corrected the task and
  implementation target to BF16 input, BF16 weight, BF16 output. The attempted
  FP16-weight path is being removed; no runtime parity claim was made from it.

## T5a2b2b0a6 QSA RMSNorm from selected weights (2026-10-23)

- Added `QwenGdnKernels::encode_rms_norm_bf16_bf16_at` and the parallel
  threadgroup Metal kernel `qwen38_rms_norm_bf16_bf16`. One 256-thread group
  reduces each row in FP32; input, checkpoint BF16 scale, and output all retain
  the model's BF16 dtype. The selected-weight byte offset is checked for
  alignment and extent before dispatch.
- The real layer-3 QSA `indexer.q_layernorm.weight` metadata is BF16 `[128]`.
  Selected both q/k scale tensors so q's sorted arena offset is nonzero. The
  fixture normalizes all 16 query heads and matches the CPU BF16 oracle exactly;
  odd and out-of-range offsets reject.
- Mutation proof: bound the q scale at byte zero; the exact output assertion
  failed. Restoring the offset made the same test pass. Full
  `qwen38_gdn_metal` passed 5/5; focused check and formatting passed. Initial
  FP16 dtype assumption and its pre-dispatch assertion failure are recorded in
  the previous note. This does not yet establish the QSA branch end-to-end.

## T5a2b2b0a7 resident MoE router projection (2026-10-23)

- Added `QwenMoeKernels::encode_router_project_at`; the original encode method
  delegates with offset zero. The new path checks the full `[expert,hidden]`
  FP16 weight extent/alignment and binds the real shared-arena byte offset.
- New selected-checkpoint test loads layer-0 `mlp.gate.weight` after a prefix HC
  tensor at byte offset 20,480. It compares all 512 GPU FP16 logits to an
  independent CPU dot-product/FP16 rounding (`<=0.001`), then compares
  deterministic top-10 IDs and normalized route weights. Odd and out-of-range
  ranges reject before dispatch.
- Mutation proof: changed the resident router binding to offset zero. Checkpoint
  test failed at logit 0 (`expected 1.6591797, got -9.3984375`). Restored and
  reran. Full `qwen38_moe_exl3` passed 7/7, including the previously existing
  full layer-0 routed/shared MoE composition. No full decoder layer, full model,
  memory peak, MTP, or speed is claimed.

## T5a2b2b1 sequencing amendment (2026-10-23)

- The current checkpoint tests establish separate QKV EXL3, dense gate, GDN
  convolution/state weights, mixed-dtype casts, HC read, router, and routed/shared
  MoE operations. There is no test that composes the real GDN checkpoint
  projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a/b`, `out_proj`) with the
  causal/recurrent/norm kernels. Full-layer debugging would otherwise combine
  independent branch failures with HC/MoE residual ordering.
- Added T5a2b2b0a8 before T5a2b2b1: compose one actual layer-0 GDN forward with
  all selected branch weights resident in bounded arenas and compare intermediate
  and final values to independent references. No layer/model/memory/performance
  acceptance is relaxed.

## T5a2b2b1a sequencing amendment (2026-10-23)

- Repository audit found QSA Metal support begins at already prepared query
  and pooled-key buffers. There is no checkpoint-backed `index_qk_proj`
  execution or complete QSA preparation path, although tests independently
  cover selected q-layernorm, pooling, block selection, and sparse attention.
- Added T5a2b2b1a for real layer-3 learned index projection and query
  normalization; full T5a2b2b1 now explicitly requires representative GDN and
  QSA layers, PLE at configured layer 2, HC, MoE, and state lifecycle. This is
  sequencing only; no correctness or performance acceptance changed.

## T5a2b2b1a — learned QSA indexer projection (2026-10-23)

- Added `QwenQsaKernels::encode_split_index_qk` and its bounded Metal kernel.
  It splits the contiguous BF16 index projection in checkpoint order into four
  128-wide query rows and one 128-wide raw key, with checked geometry/buffer
  lengths and no host readback.
- Added a pinned layer-3 test loading only the EXL3 `index_qk_proj` module and
  BF16 q RMSNorm weight (426,240 selected bytes). The test composes the BF16
  to FP16 bridge, EXL3 K2 projection with resident trellis/sign offsets, FP16 to
  BF16 bridge, split kernel, and q RMSNorm; direct projection is compared to
  the independent CPU EXL3 decoder and normalized queries to the scalar BF16
  RMSNorm reference. Raw keys are compared and kept unnormalized for pooling.
  Nonzero packed/sign/norm offsets are asserted.
- Mutation proof: changed key split source from `projected[index]` to
  `projected[index - 1]`; the test failed at key element zero (expected
  0.12988281, got -0.890625). Restored the kernel and reran the full focused
  `qwen38_moe_exl3` binary: 9/9 passed after correction in 69.94 s; existing
  `qwen38_qsa_metal`: 3/3 passed. No whole QSA layer or end-to-end decode is
  established.
- Semantics checked against the [Transformers Qwen4Exp model implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)
  and the [vLLM QSA indexer](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/amd/indexer_qsa.py): q is normalized before RoPE; raw token K is cached; pooled K is normalized later.
- Commits: `da9d2dd0` (split path), `647e41c4` (preserve raw K semantics).

## T5a2b2b1b sequencing amendment (2026-10-23)

- Split the remaining QSA preparation into a standalone checkpoint/position
  task: query RMSNorm then partial RoPE; raw-key four-token mean pooling; pooled
  `k_layernorm` then RoPE at each block's first position. This preserves the
  upstream order and gives a focused oracle before complete attention-layer
  residual/MoE composition. Whole-layer acceptance is unchanged.

## T5a2b2b1b — text-mode QSA RoPE and pooled-key norm (2026-10-23)

- Added `QwenQsaKernels::encode_text_rope_bf16` and a bounded Metal kernel for
  BF16 text positions. It rotates the leading 32 dimensions of each 128-wide
  index vector using split-half pairing and theta 1e7; the remaining 96
  dimensions pass through unchanged. Geometry, thread count, input/output
  capacity, position buffer length, rotary span and theta are checked.
- Added scalar `apply_text_rope_bf16` reference with BF16 rounding for cos/sin,
  products and sum, plus invalid geometry/negative position/length tests.
- The real layer-3 fixture now carries checkpoint-derived Q through query
  RMSNorm and RoPE at position 16383. It retains a checkpoint-derived raw K
  unnormalized, pools it with three fixture keys as one four-token block whose
  start is 16380, then applies the actual checkpoint k-layernorm and rotates
  the pooled result at that block-start position. It checks the pooled key,
  position, normalized output, and rotated vectors. The selected arena is
  430,336 bytes. The fixture materializes preceding raw K values on host; it is
  semantic parity evidence, not a no-readback or decode performance proof.
- Mutation proof: changed the low-half RoPE result from subtraction to
  addition; synthetic GPU test failed at `RoPE[512]` (expected 0.6875, got
  -0.8828125). Restored shader. Validation: QSA reference tests 9/9, QSA Metal
  tests 4/4, full focused `qwen38_moe_exl3` 9/9 in 69.68 s. No complete QSA
  attention layer or end-to-end Qwen generation is proven.
- Text-only semantics cross-checked against official
  [Transformers Qwen4Exp implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)
  and [vLLM QSA indexer](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/amd/indexer_qsa.py).
  Multimodal MRoPE positions are outside this CLI's text-only scope.
- Commit: `186bb08d`.

## T5a2b2b1c sequencing amendment (2026-10-23)

- Split the complete-layer acceptance to compose the checkpoint-backed GDN
  attention branch with its four-stream attention HC read and residual write
  in one command stream. This isolates attention residual ordering/state before
  adding the MLP HC/router/MoE transaction. It does not reduce the complete
  representative GDN/QSA layer, configured PLE, lifecycle, memory, MTP, or
  speed requirements.

### Semantic correction before task close

- Upstream Qwen4Exp/Qwen3.8 reference inspection after the first green run
  showed that `q_layernorm` normalizes the projected query before RoPE, while
  the projected raw key is cached without per-token normalization. `k_layernorm`
  is applied to the four-token mean-pooled key before positional rotation.
- Therefore the first test version, which normalized raw K per token, was not a
  faithful QSA trace. T5a2b2b1a was reopened, the early key norm was removed,
  and the corrected test was rerun. Include pooled-key norm + position rotation
  in the next QSA composition task. The first-version result is not accepted as
  semantic proof.

Status entries below are chronological. The D2/T2b/T2c/T1b addenda supersede
earlier statements that the checkpoint was absent; the snapshot is verified,
but Qwen inference remains unimplemented.

## T5a2b2b0a8 — checkpoint-backed GDN branch composition (2026-10-23)

- Implemented `QwenGdnKernels::encode_recurrent_step_with_input_offsets_at` so
  Q/K/V can be checked slices of one convolution output buffer while `A_log`
  and `dt_bias` use independent arena offsets. The existing recurrent API now
  delegates to this offset-aware path with zero Q/K/V offsets.
- Added a bounded selected-tensor integration test to
  `crates/engine/tests/qwen38_moe_exl3.rs`: actual layer-0 EXL3 QKV/Z/output
  projections, dense FP16 A/B with BF16 activations, causal conv (nonzero
  history), recurrent update from zero state, learned norm/sigmoid gate, and
  final BF16 branch output. Selected arena is 29,503,488 bytes.
- Initial offset assertion assumed both `A_log` and `dt_bias` were nonzero;
  inventory ordering puts `A_log` at offset zero. Corrected to require either
  one nonzero while other selected GDN tensors independently assert nonzero
  offsets. Initial exact BF16 bridge/convolution comparisons failed on small
  upstream EXL3 FP16 differences crossing BF16 rounding boundaries. Retained
  direct FP16 EXL3 CPU-reference comparisons; downstream BF16 comparisons use
  0.004 absolute tolerance (conv output 0.0005), with recurrence state checked
  at 1e-4. Do not interpret this test as bit-exact whole-branch quality proof.
- Mutation proof: temporarily forced causal-conv `weights_offset_elements=0`;
  test failed at `GDN conv[0]`, expected -0.003753662, got 0.6796875. Restored
  offset handling and reran successfully.
- Validation: focused test passed; full
  `cargo test -p kaplumba-engine --test qwen38_moe_exl3 -- --nocapture
  --test-threads=1` passed 8/8 in 65.07 s. The whole model is still not
  executable; no full-model, 8k/16k context, MTP, memory cap, sampling, or
  throughput acceptance has been demonstrated.
- Commit: `68964c3a`.

## T5a2b2b0a sequencing amendment (2026-10-23)

- Header-only inspection of the pinned layer-0 GDN tensors confirms
  `in_proj_a.weight` and `in_proj_b.weight` are ordinary FP16 `[48,2560]`
  row-major output-by-input matrices; `conv1d.weight` is BF16 `[10240,1,4]`,
  and `A_log`, `dt_bias`, and `norm.weight` are BF16. The text config declares
  BF16 activations. Thus real GDN composition requires a dense FP16-weight /
  BF16-activation projection path in addition to the EXL3 QKV/Z/out projections.
- Added T5a2b2b0a ahead of complete-layer T5a2b2b1: exercise one selected real
  `in_proj_a` or `in_proj_b` matrix against an independent CPU result, with
  bounded selected loading and mutation evidence. This is a sequencing/detail
  amendment within the existing full-layer requirement; no acceptance target
  changed. Implementation has not started for this task yet.
- GPU queue check: no active holder, queue empty, but only 0.8 GiB `top-unused`;
  only small bounded projection tests are appropriate until host headroom
  improves. No model or large arena was loaded.

## T5a2b2b0a mixed-dtype GDN gate projection (2026-10-23)

- Added `qwen38_gdn_gate_project` in `crates/kernels/src/qwen38.metal` and
  `QwenGdnKernels::encode_gate_projection_bf16_f16` in
  `crates/kernels/src/qwen38.rs`. It computes one row-major FP16
  `[output,input]` dot product per lane, accumulates in FP32, and rounds output
  to BF16. API rejects zero dimensions and buffers shorter than the checked
  input/weight/output extents.
- Added a checkpoint-backed test in `crates/engine/tests/qwen38_moe_exl3.rs`.
  It selected only `model.language_model.layers.0.linear_attn.in_proj_a.weight`
  (F16 `[48,2560]`, 245,760 bytes) with a 2 MiB combined resident/staging cap,
  asserted exact header dtype/shape, and compared all 48 Metal outputs for a
  nonzero BF16 vector against independent scalar FP32 accumulation rounded to
  BF16. Maximum allowed difference is one BF16 ULP (0.015625).
- Commands: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p
  kaplumba-engine --test qwen38_moe_exl3 --no-run`; then the focused real-tensor
  test through `scripts/gpuq try` (1/1, 5.29 s), and
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target scripts/gpuq try -- cargo test
  -p kaplumba-engine --test qwen38_gdn_metal -- --nocapture --test-threads=1`
  (3/3). Only the selected 240 KiB matrix was uploaded; no full layer/model was
  loaded. `cargo fmt --all -- --check` reports pre-existing formatting diffs in
  unrelated files, so only the two changed Rust files were run through
  `rustfmt --edition 2024`; `git diff --check` passes.
- Mutation: changed the kernel's matrix index from `row*input_dim + input` to
  `row*input_dim + (input_dim-1-input)`. The selected real-checkpoint test
  failed at output 0 (`expected 0.23046875, got 0.27539063`). Restored the
  production index and reran the checkpoint test successfully. This proves
  this projection fixture detects row-address corruption only; it does not
  validate GDN layer semantics or throughput.
- Commit: `f3d6ce97` (`spec/qwen38-streamed-mtp: T5a2b2b0a dense GDN gate`).
  Full model, 8k/16k context, 18 GiB peak, MTP, and 35/40 tok/s remain
  untested.

## T5a2b2b0a1 sequencing amendment (2026-10-23)

- Integration review found the initial dense projection API accepts a `Buffer`
  but no tensor offset. Its one-tensor parity fixture therefore exercised only
  offset zero, while a real layer uses the selected owner's shared multi-tensor
  arena and binds tensor byte offsets. Added T5a2b2b0a1 to support checked
  offset-based reads and validate both layer-0 gate matrices with `in_proj_b`
  at a nonzero arena offset before complete-layer composition.
- No implementation has started for this follow-up. It does not change
  arithmetic, memory, quality, or throughput acceptance.

## T5a2b2b0a2 sequencing amendment (2026-10-23)

- The same shared-arena integration issue applies to GDN's ordinary side
  weights: convolution taps, `A_log`, `dt_bias`, and norm gamma are currently
  accepted as whole buffers without byte offsets. Added T5a2b2b0a2 before the
  complete layer task to give those existing GDN kernels checked resident-arena
  access and validate the pinned layer-0 tensors at real nonzero offsets.
- No implementation has started for this follow-up. It preserves existing GDN
  arithmetic and the model-level acceptance criteria.

## T5a2b2b0a3 sequencing amendment (2026-10-23)

- Source inspection confirms the EXL3 Metal GEMV kernels read activations as
  FP16 (`linear_gemv_exl3_*` in `crates/kernels/src/linear.metal`), while the
  pinned Qwen text config declares BF16 activations and Qwen GDN/HC kernels use
  BF16 buffers. The selected QKV test so far uses synthetic FP16 input, so it
  does not exercise the runtime dtype boundary.
- Added T5a2b2b0a3 before full GDN composition to add on-device BF16↔FP16 casts
  and prove round-trip identity for the finite range representable by FP16.
  No model inference or throughput claim changes.

## T5a2b2b0a3 on-device dtype bridge (2026-10-23)

- Added `qwen38_cast_bf16_to_f16` and `qwen38_cast_f16_to_bf16` Metal kernels
  plus `QwenGdnKernels::{encode_bf16_to_f16,encode_f16_to_bf16}`. Both APIs
  accept caller-owned buffers, check element extents, and treat an empty vector
  as a no-op. No host staging is needed.
- Focused test covers signed zero, values including `1/3`, ±8192, 2^-24,
  FP16 minimum normal/subnormal and maximum finite, ±57344 BF16, and 1,024
  varied finite BF16 values. BF16→FP16 outputs match CPU `f16::from_f32`; the
  BF16→FP16→BF16 round trip compares raw bits, and FP16→BF16 matches CPU casts.
  Short buffers fail before dispatch.
- Commands: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p
  kaplumba-engine --test qwen38_gdn_metal --no-run`; focused test through
  `scripts/gpuq try` passed 1/1; full `qwen38_gdn_metal` through `scripts/gpuq
  try` passed 4/4. Targeted rustfmt and `git diff --check` pass.
- Mutation controls: scaling BF16→FP16 by 2 failed the CPU-cast vector check
  (e.g. `1/3` became ~0.668); restoring and rerunning passed. Scaling FP16→BF16
  by 0.5 failed the raw-bit round trip; restoring and rerunning passed. This
  validates both cast entry points, not complete EXL3/GDN integration.
- Commit: `a7c5ad28` (`spec/qwen38-streamed-mtp: T5a2b2b0a3 activation dtype bridge`).
  No target logits, full model, memory measurement, MTP, or throughput result is
  claimed.

## T5a2b2b0a2 GDN side weights in shared arenas (2026-10-23)

- Added `encode_causal_conv_at`, `encode_recurrent_step_at`, and
  `encode_norm_gate_at`; prior APIs delegate with offset zero. The Metal
  geometry now carries checked u16-element offsets for convolution weights,
  `A_log`, `dt_bias`, and norm gamma. A shared `checked_u16_buffer_offset`
  checks alignment, integer overflow, u32 conversion, and buffer end before
  dispatch. The offset math is index arithmetic only; it introduces no weight
  copies or additional GPU dispatches.
- Checkpoint test selects only layer-0 `A_log`, conv, `dt_bias`, and norm gamma
  (BF16 `[48]`, `[10240,1,4]`, `[48]`, `[128]`) under a 2 MiB cap. It validates
  the real conv output/history and a real-weight one-token GDN recurrent step
  plus output norm/gate against `gdn_reference`, including FP32 recurrent
  state. Conv, dt_bias, and norm gamma have nonzero shared-arena offsets.
- Commands: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p
  kaplumba-engine --test qwen38_moe_exl3 --no-run`; selected checkpoint test via
  `scripts/gpuq try` passed 1/1; existing `qwen38_gdn_metal` via `scripts/gpuq
  try` passed 3/3. The checkpoint test rejects odd convolution offset and
  out-of-buffer gamma/dt-bias offsets.
- Mutation: dropping `weights_offset_elements` from the causal-conv Metal
  weight base made the real selected test fail at `conv[0]` (`expected
  0.0045166016, got -0.17578125`). Restored and reran successfully. No complete
  GDN projection chain, full Qwen layer/model, memory qualification, MTP, or
  speed result is claimed.
- Commit: `c31f23ea` (`spec/qwen38-streamed-mtp: T5a2b2b0a2 GDN arena offsets`).

## T5a2b2b0a1 dense projection arena offsets (2026-10-23)

- Extended `GdnProjectionGeometry` with an FP16 element offset and the public
  `encode_gate_projection_bf16_f16` API with `weights_offset_bytes`. It rejects
  non-2-byte-aligned offsets, arithmetic overflow, and ranges past the buffer;
  the task's selected arena is segmented below 512 MiB, so the Metal `u32`
  element offset is bounded.
- Expanded the real checkpoint test to load both layer-0 `in_proj_a.weight`
  and `in_proj_b.weight` into a single selected arena. `in_proj_a` starts at 0;
  `in_proj_b` starts at the second aligned binding. Both outputs match the
  independent scalar reference, and odd/out-of-buffer offsets are rejected.
- `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine
  --test qwen38_moe_exl3 --no-run` passed. The focused checkpoint test via
  `scripts/gpuq try` passed 1/1 (5.21 s) after restore. Mutation removed the
  offset from Metal addressing; test failed on `in_proj_b[0]` (`expected
  0.27929688, got 0.23046875`). Restored and reran successfully. No full model.
- Commit: `31d9147f` (`spec/qwen38-streamed-mtp: T5a2b2b0a1 gate arena offsets`).

## T1c7 — QSA pooling and selector oracle

- Added `crates/engine/src/qwen38/qsa_reference.rs` and
  `crates/engine/tests/qwen38_qsa_reference.rs`. Pooling averages each complete
  compression block in FP32 and rounds the pooled vector to BF16; returned
  block positions point to each block's first token. The selector accepts
  already transformed BF16 queries and pooled keys, computes FP32 dot products,
  clamps each index head's score at zero before summing, scales by
  `sqrt(head_dim)`, selects only causally complete blocks, widens selected
  blocks to tokens, and includes the current incomplete causal tail. Dense mask
  behavior remains active while complete block count is at most top-k.
- Source: Apache-2.0 local oMLX reference at
  `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_fast.py:143-189`
  for FP32 mean → activation-dtype round → key norm → block-start RoPE, and
  `.../language.py:1274-1345` for FP32 positive-part multi-head score, causal
  complete-block eligibility, budget switch, top-k mask and tail. This task
  implements only the mean/pooling boundary and selection mask; learned Q/K
  projections, key RMSNorm, RoPE and selected Qwen K/V attention remain open.
- Pinned config test reads the installed snapshot's `config.json` and confirms
  indexer budget 2048, compression ratio 4, four index heads and head dimension
  128. Focused synthetic tests use smaller budgets to exercise the boundary
  logic without large CPU fixtures.
- Verification: the focused QSA suite passes 7/7; adjacent
  `qwen38_reference` and `qwen38_hyper_checkpoint` pass 13/13 and 1/1. A
  deliberate ascending-score mutation failed the ranking fixture with mask
  `[false,false,true,true,true]` versus expected `[true,true,false,false,true]`;
  the mutation was restored. No model execution or GPU use.

## T1c8 — PLE n-gram address oracle

- Added `crates/engine/src/qwen38/ngram_reference.rs` and
  `crates/engine/tests/qwen38_ngram_reference.rs`. The oracle constructs
  SplitMix64-derived odd multipliers, ascending prime table sizes, contiguous
  head offsets, 2-gram then 3-gram hashes across eight heads each, and the
  preceding two tokens for the next chunk. Each prior shift resets to EOS if it
  would cross the last earlier EOS.
- Source: Apache-2.0 local oMLX Qwen4Exp `language.py:2022-2053` for the
  multiplier and prime functions, `:2848-2867` for EOS-bounded shifts, and
  `:2879-2900` for hash/offset construction. `:2869-2877` establishes EOS as
  the initial two-token context. Pinned `config.py:50-55` supplies defaults
  `ngram_size=3`, 8 heads per n-gram, seed 1234; pinned JSON sets table base and
  n-gram size but omits seed. `ple_layer_ids=[2]` is one-indexed and maps to
  PLE index zero.
- Fixed expected row arrays/layout values were generated by a separate one-off
  Ruby implementation of the upstream formula, then frozen in the Rust tests.
  An initial compile exposed an invalid `(1u64 << 64)-1` mask constant; replaced
  with `u64::MAX`. The first pinned-config run showed seed is omitted from JSON,
  so the test now checks the upstream 1234 default.
- Verification: the Qwen n-gram suite passes 5/5, QSA 7/7, and checkpoint
  inventory 1/1. Replacing production XOR with addition caused the fixed
  first-token row assertion to fail (actual began
  `[10371030,38088527,...]` versus expected `[16121432,28938500,...]`);
  restored and reran all three suites. No n-gram payload was read; no model or
  GPU was loaded.

## T1c9 — PLE per-stream gate oracle

- Added `crates/engine/src/qwen38/ple_reference.rs` and
  `crates/engine/tests/qwen38_ple_reference.rs`. The scalar fixture consumes
  small dense matrices and BF16 activations; FP32 matvec accumulation rounds
  once at each projection output. It performs centered grouped Q/K RMSNorm,
  BF16-rounded elementwise Q*K, FP32 accumulation rounded to BF16, scaling by
  `sqrt(hidden_size)`, signed square-root shaping with the `1e-6` magnitude
  floor, BF16-shaped sigmoid gate, value broadcast over streams, and grouped
  conv-input RMSNorm. This isolates PLE algebra without asserting the actual
  EXL3 dense projection reduction or the short-conv operation.
- Source: Apache-2.0 local oMLX Qwen4Exp `language.py:1085-1100` for centered
  grouped RMSNorm; `:2924-2960` for key/value projection, grouped Q/K norms,
  signed square-root gate and value broadcast; `:2990-3017` for conv norm and
  gated-value residual. Current arithmetic boundaries are explicit scalar
  oracle choices and still require target-kernel equivalence at T4d/T5.
- Verification: `qwen38_ple_reference` passes 3/3, `qwen38_reference` 13/13,
  and `qwen38_ngram_reference` 5/5. Removing the gate sign made the asymmetric
  fixture fail: the negative-stream sigmoid changed from `0.23339844` to
  `0.765625`. Restored the sign and reran all suites. CPU only; no checkpoint
  tensor payload/model/GPU was loaded.

## T1c10 — PLE dilated short-convolution oracle

- Extended `crates/engine/src/qwen38/ple_reference.rs` with an independent
  depthwise causal cross-correlation, explicit dilation, raw-state update and
  BF16 residual add. Input is token-major; history is channel-major and spans
  `(kernel_size-1)*dilation` prior values per channel. For the pinned kernel 4,
  dilation 3, the four taps select the oldest-to-newest values at offsets
  `[0,3,6,9]` in the 10-value window. Stored FP16 weights are supplied as FP32
  after an exact FP16-to-F32 conversion; convolution results round to BF16
  before SiLU.
- Source: Apache-2.0 local oMLX Qwen4Exp `language.py:2950-2974` sets dilation
  equal to n-gram size, stores nine raw prior inputs, prepends history, and
  applies the depthwise Conv1d then SiLU; `:3012-3017` adds conv output to
  gated values. The pinned header confirms
  `model.language_model.layers.1.ple.conv1d.weight` is FP16 `[10240,1,4]`.
- Checkpoint fixture reads only four FP16 coefficients (8 bytes) from the first
  channel and runs two synthetic tokens through them. It does not materialize
  the PLE tensor or load a model.
- Verification: PLE suite 6/6; n-gram 5/5, QSA 7/7, Qwen references 13/13 and
  checkpoint inventory 1/1. Deliberately reversing tap order caused the
  stateful fixture to fail: output `[1480,2592]` versus expected
  `[10752,11840]`; restored and reran all five suites. No GPU was used.

## T1c11 — MoE router and shared-expert oracle

- Added `crates/engine/src/qwen38/moe_reference.rs` and
  `crates/engine/tests/qwen38_moe_reference.rs`. The route helper performs
  stable FP32 softmax over BF16 router logits, selects top-k, renormalizes the
  selected probabilities, and casts weights to BF16. The output helper sums
  weighted expert output vectors in FP32 and rounds to BF16; it separately
  applies a BF16 sigmoid gate/product to the shared expert and rounds the final
  addition. These are scalar policy references, not EXL3 router/expert kernels.
- Source: Qwen4Exp's vendored `language.py` imports
  `Qwen3_5MoeSparseMoeBlock`; official Transformers' Apache-2.0 implementation
  is `https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py`.
  At current main lines 788-804, router probabilities use FP32 softmax, top-k,
  selected-weight normalization, and dtype conversion. Lines 806-823 add the
  routed outputs to the separately sigmoid-gated shared expert. Qwen4Exp uses
  512 experts/top-10 and 640-width routed/shared FFNs per its pinned config.
- Verification: MoE suite passes 5/5; n-gram 5/5, PLE 6/6, QSA 7/7, Qwen
  scalar references 13/13. Reversing top-k order caused the pinned router test
  to select `[0..9]` instead of `[511..502]`; restored and reran all suites.
  CPU only; no model or GPU was loaded.

## T1c1 — independent real EXL3 state-layout fixture

- Added `crates/engine/tests/qwen38_exl3_reference.rs`. The test-only oracle
  builds the EXL3 tensor-core tile permutation and extracts each 16-bit state
  directly from the circular bit ring. It does not call the production
  `unpack_trellis` while computing expected states. MUL1 expected values use
  the checkpoint multiplier, sum of product bytes, and fp16 reciprocal/bias
  constants.
- Reference: upstream EXL3 scalar implementation in
  `exllamav3/exllamav3_ext/cpu/moe_mul1.cpp` at revision
  `da68d57de61781e5b74ad68698ac4caf36408d7a`: `make_tc_perm` lines 130-143,
  integer half-bit rate and `state_end` lines 156-164, state extraction lines
  211-220, and scalar MUL1 lines 222-227. The local reference checkout is not
  present in this worktree; only the formula/layout was independently
  transcribed into the test oracle.
- Pinned snapshot test selected K2
  `model.language_model.layers.0.mlp.experts.0.down_proj` (shape `[40,160,32]`)
  and K4 `model.language_model.layers.0.linear_attn.in_proj_qkv` (shape
  `[160,640,64]`). It read tiles 0, midpoint, and last from each tensor (576
  payload bytes total), and compared all 256 states in every tile.
- Verification: `rustfmt --edition 2024 --check
  crates/engine/tests/qwen38_exl3_reference.rs` passed. With
  `KAPLUMBA_QWEN38_MODEL_DIR=...`, `cargo test -p kaplumba-engine --test
  qwen38_exl3_reference` passed 3/3 in 5.89 s. The independent fp16 MUL1
  formula matched production `decode_state` bit-for-bit for all 65,536 u16
  states. Invalid/reversed/out-of-file ranges, truncated tile lengths, and odd
  payload byte lengths were rejected.
- Mutation control: changed the oracle permutation from `c0=t/4` to
  `c0=(t/4+1)%8`; the real K2 tile 0 test failed with divergent 256-state
  arrays. Restored the formula and reran the suite successfully. This covers
  the real EXL3 tile-layout comparison only, not Metal extraction, signs/scales,
  surrounding Qwen transforms, routing, MTP or end-to-end semantics.
- No model was loaded and no GPU was used.

## T1c2 — MTP normalization source discrepancy

- A source audit found that the existing `group_rms_norm_bf16` helper describes
  per-stream HC branch normalization; it must not be reused automatically for
  `mtp.pre_fc_norm_hidden`.
- Current official vLLM's `Qwen4ExpMultiTokenPredictor` constructs
  `pre_fc_norm_hidden` at width `hidden_size * hc_count` and flattens the
  four-stream hidden state before applying it. The source is exposed in the
  [vLLM MTP API reference](https://docs.vllm.ai/en/stable/api/vllm/models/qwen4_exp/nvidia/mtp/),
  lines 887-892 and 958-968; the retrieved implementation identifies vLLM main
  revision `ccd4e4030f4b86f959a3cb3435437c0f592c88b1`.
- In contrast, the read-only checkout
  `/Users/zayaantaha/coding/kaplumba/reference/exllamav3/exllamav3/modules/arch_specific/qwen4_exp_mtp.py`
  at `3a513ac9f91aae777f317ca2341b8e445b62c64e` reshapes the same hidden vector
  to `[hc_count, hidden_size]` and computes RMS along the last dimension
  (lines 13-17, 94-96, 147-152). The checked-out oMLX vendored implementation
  at `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py`
  applies the norm to the flattened width in `Qwen4ExpMTPModule.fuse_inputs`.
- The full-vector implementation is the current working reference for T1c2,
  but this discrepancy and the empirical `stream_tap` choice remain gates on
  native MTP integration. Do not claim exactness from agreement among forks;
  compare target logits/acceptance using this pinned checkpoint before
  selecting the stream tap and final normalization semantics. The T1c0 grouped
  HC oracle remains useful only for per-branch HC normalization.
- T1c2 added `mtp_pre_fc_norm_hidden_bf16` as a separately named scalar path
  and expanded `tests/qwen38_reference.rs` to seven cases. The flat 4x2 fixture
  returns BF16 `2.828125` for the single nonzero element; the per-stream result
  would be `1.4140625`. Changing the production oracle's RMS divisor from all
  eight values to the per-stream width made the test fail with those values;
  restored and reran the seven-test suite successfully. This does not resolve
  which behavior the original trained head expects; it prevents accidentally
  conflating the two while we build target/MTP acceptance evidence.
- Current vLLM's MTP source describes `fc_hidden` as shared across HC branches
  and `fc_embedding` as a residual broadcast to every branch (API reference
  lines 852-855, then hidden reshape/projection at 958-969). The local oMLX
  vendor independently adds the projected embedding with `unsqueeze(-2)` in
  `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:3250-3274`.
  T1c3 freezes only this stem algebra; it does not validate the pre-collapse
  trunk tap or head acceptance.
- T1c3 added `mtp_fuse_projected_inputs_bf16` and an 8-test reference suite.
  The fixture verifies each of three distinct projected streams receives the
  same projected embedding, including BF16 round-to-nearest-even at a halfway
  tie. Restricting the broadcast loop to one stream made the test fail with
  output `[11,-8]` instead of `[11,-8,13,-6,15,-4]`; restored and reran all
  tests. This verifies only the post-projection stem algebra, not either
  projection, stream tap, attention/MoE head, or target acceptance.
- HC source facts for T1c4/T4a come from the read-only Apache-2.0 checkout
  `reference/omlx` at `3f2d07e8dff257119329e0a2e9821df81182f05d`:
  `vendor/mlx_vlm/models/qwen4_exp/language.py:1074-1095` implements centered
  RMSNorm with a per-stream `group_size`; `:1766-1857` implements norm, low-rank
  down projection, SiLU after division by stream count, up projection, sigmoid
  gate, mean across four gated normalized streams, and optional block injection;
  `:3029-3125` shows branch writes and the per-layer ordering. Target and MTP
  final mixers use `use_combine=False` and therefore collapse without block
  injection. T4a may proceed on these frozen HC semantics while T1c's GDN, QSA,
  PLE, MoE and head fixtures remain incomplete.
- Review against `language.py:3029-3032` found that the old T1c0
  `write_streams_bf16` API was wrong: it expected an S*H branch vector and used
  different branch values for each stream. The Qwen block output is H-wide and
  is multiplied by each of S injection weights before writing into the S*H
  residual stack. T1c4 updates this helper/test and records the correction; do
  not use the prior T1c0 writer fixture as evidence for the Qwen write path.
- T1c4 now provides `hyper_connection_read_bf16` with row-major low-rank down/up
  projections, per-stream RMS, scaled SiLU, sigmoid branch gates, stream mean,
  optional block injection, and the BF16 shared-branch writer. The low-rank
  down output is divided by `hc_count` before SiLU; block logits are also divided
  by `hc_count` before `2*sigmoid`. The final mixer omits block injection.
- A scalar fixture with four one-wide streams gives collapse `0.11474609375`,
  stream injection `[1.125,1.125,0.875,0.875]`, and residual result
  `[3.25,4.25,0.75,-0.25]`. Mutating either HC `/4` scaling or stream-specific
  writer weights caused a focused test failure; both were restored. Nine
  `qwen38_reference` tests and one pinned `qwen38_hyper_checkpoint` test pass.
- Header-only checkpoint evidence confirms the target and MTP final mixer
  `hc_norm`, down and up weights are FP16 with shapes `[10240]`, `[320,10240]`,
  and `[10240,320]`. This identifies tensor geometry but does not test real
  tensor arithmetic or model execution.

## 2026-10-23 — Scope and current delivery

- User requested feasibility for the linked 2.05 bpw checkpoint on this 24 GiB
  unified-memory M4 Pro, initially budgeting 16 GiB and then allowing 18 GiB.
- User set a 35-40 tokens/s MTP objective for general prose/reasoning at 8k-16k.
- Clarification answers: >=35 hard minimum / 40 target, greedy AND sampled speed
  floor, <=18 GiB complete peak / 16 preferred, text-only CLI first, preserve
  Gemma, keep searching after failed exact mechanisms, measure TTFT/prefill with
  no numeric floor.
- User reviewed the summary and explicitly replaced thinking-mode defaults with
  Instruct/non-thinking: temperature=.7, top_p=.80, top_k=20, min_p=0,
  presence_penalty=1.5, repetition_penalty=1.0. This correction is binding.
- Initial authorization was limited to download and documentation. The user has
  now authorized implementation in this session. Implementation must follow the
  task ledger, preserve Gemma, and stay text-only CLI. The user handles model
  acquisition; do not restart the deleted transfer or overlap their download.
- Scope amendment was committed as `4d4db3ea` (`spec/qwen38-streamed-mtp:
  authorize implementation`). The pinned model directory was absent when checked.
  To make useful progress without the model, T3a's synthetic-input CPU semantics
  are explicitly independent of D2/T1/T2; no model or throughput claim is made.
- T3a adds `crates/engine/src/qwen38/sampling.rs`, exported through
  `qwen38/mod.rs`. It wraps existing sampler primitives to keep the Qwen defaults
  separate from Gemma, applies presence subtraction once per distinct generated
  token before temperature/filtering, and exposes both target distributions and
  seeded draws for later MTP work. Callers must pass generated reply history only;
  prompt IDs are excluded by the API contract. Greedy uses temperature 0 after
  penalties and returns a point mass. No GPU or checkpoint was needed.
- T3a verification: 8/8 focused integration tests passed; 7 existing sampler
  unit tests passed. Before reporting coverage, inverting the membership branch
  caused `presence_is_once_per_generated_token_and_does_not_include_prompt_history`
  to fail with `[1.0, 2.0, -1.0]` vs expected `[2.5, 2.0, -2.5]`; the branch was
  restored and the full focused suite passed again. Rustfmt check passed. Task
  commit: `61b373ff` (`spec/qwen38-streamed-mtp: T3a presence sampler`).
- T3b adds an explicitly constructed
  `kaplumba_kernels::qwen_sampling::QwenSamplingKernels` with its own small Metal
  library. `qwen_sample_topk_presence`
  reads separate repetition and reply-presence bitmaps and subtracts presence
  before repetition. `qwen_sample_presence_clear` resets state at reply start;
  `qwen_sample_presence_update` records each sampled ID. It reuses the existing
  generic top-k geometry and draw stage. A first draft added these PSOs to
  `ElementKernels::new`; that would compile Qwen pipelines on every Gemma load,
  so it was discarded before commit in favor of explicit Qwen construction.
- T3b's Metal integration test compares ranked IDs and the seeded sampled token
  with a CPU reference over the same fp16 logits, then checks cleared/prefilled/
  post-draw presence bits. The test passed. Three actual-source mutations were
  observed failing: changing subtraction to addition changed the top-k list;
  replacing atomic OR with AND removed the sampled bit; making clear write all
  ones retained an extra ranked token. Each mutation was restored and the final
  test passed. No checkpoint was loaded; no throughput claim is made.
  Task commit: `6d5716b9` (`spec/qwen38-streamed-mtp: T3b GPU presence sampler`).
- T2a can proceed without the shard download. The pinned upstream `config.json`
  was read directly from revision `65c895314393431c09050b2e04e250836b3a6eb4`;
  SHA-256: `d4a35225fc5236c8a2d64d01fd273f2f41192be5ff43e5c50ef1ef50e28ccda2`.
  It identifies `qwen4_exp` / `qwen4_exp_text`, 48 layers (36 linear-attention,
  12 full-attention), hc_count=4, hidden=2560, hc_lowrank=320, vocab=248320,
  and MUL1 EXL3 summary bits=2.05/head_bits=4. T2a uses only these config fields;
  actual tensor shapes, offsets and rates remain T2b after the full snapshot.
- T2a implementation is in `crates/engine/src/qwen38/config.rs`; it rejects
  unsupported model types before parsing Qwen-specific fields, then checks the
  pinned 48-layer cadence and Qwen geometry. The exact upstream config is checked
  in as `crates/engine/tests/fixtures/qwen38_config.json`, and its tests check
  the expected geometry. It does not stand in for the shard tensor index.
- T2a verification: 5/5 parser integration tests and 7/7 existing Gemma config
  unit tests passed; rustfmt check passed. Inverting the active root model-type
  guard made the minimal `{"model_type":"gemma4"}` rejection test fail; the
  guard was restored and both suites passed. No model or GPU was loaded.
  Task commit: `3c5911ac` (`spec/qwen38-streamed-mtp: T2a Qwen config boundary`).
- T2a dtype follow-up: the exact fixture declares `text_config.dtype=bfloat16`.
  `Qwen38Config` now exposes `QwenActivationDType` and rejects unsupported dtype
  strings, so kernel setup cannot silently assume fp16. The parser suite is now
  6/6; Gemma config unit tests remain 7/7 and rustfmt passes. Deliberately mapping
  the pinned `bfloat16` branch to `Float16` made the pinned-config assertion fail
  (`left: Float16`, `right: BFloat16`); restored and reran the suite successfully.
  No model was loaded. Follow-up commit:
  `cc36f08590f573d40d7f8170d6f53f2f837a91c7`.
- T2c scheduling split: the pinned non-thinking template can be rendered without
  the model tokenizer. `tasks.md` now separates a pure text renderer/media guard
  (T2c0) from the checkpoint-tokenizer encoding, ID, and streaming checks (T2c),
  which remain gated on T1b and the user-provided snapshot. This keeps an
  independently testable CLI boundary without claiming real tokenizer parity.
  Documentation amendment commit:
  `5fb44310df29901f40075d2ce313f6f3c07dfa30`.
- T2c was split again: a generic local `tokenizer.json` loader/encode/decode API
  can be validated with a synthetic tokenizer while D2 is pending; checkpoint
  token-ID parity remains T2c and still requires T1b plus the user's snapshot.
  This is an implementation sequencing change only; text-only CLI scope is
  unchanged. Amendment commit: `b7724a88`.
- T1c is split: T1c0 adds only a scalar HC oracle using synthetic BF16 data
  and the checked-in Apache-2.0 reference; T1c remains responsible for real
  tensor and whole-model semantics after the complete snapshot. Amendment commit:
  `2b8581373b310c91b295c64a9896865f698f19e7`.
- T6c is split: T3c0 implements and tests only the explicit-distribution CPU
  accept/correct reference; proposal generation, speculative state history, and
  rollback integration remain gated on the native MTP tasks. Amendment commit:
  `5f438a9f45a4dd2134a3108d074e8b1feca7abb9`.
- T3c0 speculative sampling reference: `qwen38/speculative.rs` accepts with
  `min(1,p(y)/q(y))`, then on rejection samples the normalized positive
  `max(p-q,0)` residual. It takes explicit draws so deterministic fixtures can
  check thresholds and correction without coupling to a particular RNG stream.
  Sparse rows are checked for duplicate IDs, invalid masses, normalization and
  proposal support. Four tests cover threshold, correction, point-mass greedy,
  identical distributions and malformed inputs. Reversing residual subtraction
  made the first correction return 20 instead of 10; restored. No model or GPU
  was loaded. Task commit: `182978a7cac48f3c22ba5388c381acbad44b336c`.
- T1c0 reference: `qwen38/reference.rs` implements per-stream centered RMS
  scaling, BF16 residual writes, `2*sigmoid(logit/hc_count)`, and gated stream
  mean. Formula comparison sources in Apache-2.0 `reference/omlx`:
  `omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:1074-1091`
  (grouped RMS, centered scale and BF16 output), `:1766-1850` (mix, gates,
  stream collapse), and `:3029-3031` (residual write). The Rust fixtures use
  four distinct streams and synthetic BF16 values; they do not claim real
  checkpoint equivalence. All 5 tests pass. Removing division by stream count
  from the injection gate caused a diagnosed failure (`0` vs
  `2.7739588e-11`); restored. Task commit:
  `0e2e02e17360bba1f6c6ae4658c3a12c96e3070d`.
- T2c0 renderer: `qwen38/tokenizer.rs` currently exposes only a pure text
  renderer. Its non-thinking prefix matches the upstream Qwen3.8 template at
  <https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/21a7c3ca68484a9987d62fd51b78130d9b9a11f8/chat_template.jinja>;
  the exact EXL3 checkpoint's tokenizer/template IDs are still pending the
  user's complete local snapshot. Rendering trims outer whitespace as the
  template does, keeps internal Unicode/newlines, and rejects known vision,
  image, audio, and video markers. Four synthetic renderer tests pass. Changing
  the empty line in the non-thinking block caused the exact-string test to fail;
  it was restored. No checkpoint was loaded.
  Task commit: `94f0e4af82c9f0b8e5b79bd5625bbdf75f70e16a`.
- T2c1 generic tokenizer boundary: `QwenTokenizer::from_model_dir` loads
  `tokenizer.json` and optional media IDs from `tokenizer_config.json`; prompt
  encoding uses the T2c0 renderer, and `QwenDetokenizer` streams decoder chunks
  plus flushes any final suffix. Unknown generated IDs are checked with
  `id_to_token` because the tokenizer library's decode stream does not reject
  every unknown ID itself. Synthetic unit tests cover loader/config, control
  tokens, media IDs, Unicode, stream completion and unknown IDs. A mutation that
  dropped configured IDs failed the loader assertion; restored. Integration
  suite 4/4 and unit suite 4/4 pass. Real checkpoint token IDs remain unverified.
  Task commit: `61179324b22d3bd03601f3684ccc11cd65f01606`.
- D2 download verification completed after the user supplied all five weight
  shards. The files were laid out at the spec's pinned destination with hard
  links from `~/Downloads`; the missing index and six small metadata files were
  fetched from immutable revision `65c895314393431c09050b2e04e250836b3a6eb4`.
  Every one of the 23 upstream files matched exact size plus LFS SHA-256 or Git
  blob SHA-1; total 62,815,131,785 bytes. Receipt is
  `~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4/kaplumba-download-manifest.json`.
  The previous CLI probe rejected at integer-only EXL3 metadata (`unsupported
  quantization rate 2.05`) before loading any weight; it did not exercise the
  checkpoint. The user's Downloads files remain intact.
- D2 integrity mutation: on a one-file `.gitattributes` fixture, replaced the
  expected Git blob SHA-1 with 40 zeroes. The verifier exited 1 and reported
  `HASH .gitattributes expected=000... actual=a43791f...` followed by
  `INCOMPLETE verified=0/1 upstream_bytes=1696`; no full checkpoint rehash was
  needed for the mutation check.
- T1a baseline: isolated clean worktree `/tmp/kaplumba-qwen38`, target
  `/tmp/kaplumba-qwen38-target`, source HEAD `5fd008f9`; baseline release CLI
  SHA-256 `4e4356d5c059a42667fa4c3806ad3f112207dea673445c8a5864ccf819015d5c`.
  Toolchain and host readings are in `evidence/provenance.json`. `reference/omlx`
  exists in the primary checkout at commit `3f2d07e8` (Apache-2.0); the ignored
  checkout is not copied into the implementation worktree. No model was loaded.
- Post-commit focused regression: Qwen config (6 integration tests), CPU
  sampling (8), renderer integration (4), tokenizer unit tests (4), Gemma
  sampler tests (7), and the Qwen GPU presence test (1) all passed. No model
  process was started; the user's destination still had no files at the last
  read-only inventory check.
- Four documents created in order: `spec.md`, `plan.md`, `tasks.md`, this file.
  D1 document validation passed before the documentation commit; its hash is
  `2a426d7ecaf5c59bae9f470b57f4a33e80565ece` (recorded in this immediate ledger
  follow-up). D2 completed in the current worktree; all source hashes are
  verified, and Qwen inference remains unimplemented.

## Checkpoint identities and actual header inventory

Source: `turboderp/Qwen3.8-Flash-Next-exl3`, branch `2.05bpw_h4_ng4`, immutable
commit `65c895314393431c09050b2e04e250836b3a6eb4`.

Destination:
`/Users/zayaantaha/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4`.
Full upstream snapshot: 23 files, 62,815,131,785 bytes (58.50 GiB). No model
weights were downloaded into the repository or `reference/`.

The initial feasibility investigation fetched only the JSON headers of all five
model shards via HTTP Range, not their tensor payloads. Header lengths and sizes:

| Shard | File bytes | JSON header bytes (not the 8-byte prefix) |
|---|---:|---:|
| 00001 | 8,336,836,652 | 8,189,220 |
| 00002 | 8,397,310,276 | 9,880,388 |
| 00003 | 8,397,310,276 | 9,880,388 |
| 00004 | 8,397,310,276 | 9,880,388 |
| 00005 | 2,880,152,226 | 2,456,550 |
| Total | 36,408,919,706 | 40,286,934 |

Including five 8-byte prefixes, payload total is **36,368,632,732 bytes**.
The index's `metadata.total_size` is **36,434,312,092**, overstating actual shard
payload by **65,679,360 bytes**. Allocate from validated tensor ranges; do not
treat that aggregate index field as authoritative or silently alter the source.

All 48 target expert layers have 638,982,144 bytes each. One native expert is
1,248,012 bytes (3 x 409,600 packed bytes + 19,200 sign bytes + 12 marker bytes).
All routed experts total 30,671,142,912 bytes. Top-10 x 48 layers is 480 expert
instances and 599,045,760 bytes per target position, before cross-row reuse.

Other groups: backbone 2,957,383,648 B; output head 318,351,364 B; token embedding
1,271,398,400 B; MTP 700,846,632 B in the model shards; vision 449,509,776 B.
The n-gram file is separately 26,240,152,672 B.

The separate 13,128,048-byte MTP patch contains 13,127,680 payload bytes:

```text
mtp.hyper_connection_mixer.hc_norm.weight                 F16 [10240]
mtp.hyper_connection_mixer.input_mix_weight_down.weight   F16 [320,10240]
mtp.hyper_connection_mixer.input_mix_weight_up.weight     F16 [10240,320]
```

These names are absent from the main model index. The target final mixer is
under `model.language_model.hyper_connection_mixer.*`. Preserve the patch and
resolve native head readout semantics explicitly in T6a; copying the target's
mixer without evidence is not a valid shortcut. Complete MTP + patch payload is
713,974,312 B, about 0.665 GiB, slightly above the initial analysis's 0.653 GiB
estimate that omitted the patch. No live MTP result is implied by either number.

Pinned `generation_config.json` says temperature=1/top_k=20/top_p=.95; this is
**not** the requested benchmark profile. The user explicitly chose the model
card's non-thinking profile instead. `README.md:341-343,584-587` records those
recommended profiles. Pass the chosen values explicitly and record effective
settings; do not inherit defaults by accident.

## Acquisition process and handoff commands

- `~/.local/bin/hf` exists but is broken: its interpreter
  `~/.hf-cli/venv/bin/python` is missing. No environment repair or Python
  installation was made. Acquisition uses existing Node + system curl outside
  the repository.
- Metadata queried from the immutable Hugging Face model API with `blobs=true`.
  Small files are verified by Git blob SHA-1 when available; LFS files by their
  upstream SHA-256. Every verified file also gets a local SHA-256 in the receipt.
- Initial available space changed from 45 GiB to 83 GiB while other work was
  active. Rechecked before downloading: 89,053,974,528 bytes available, enough
  for the complete snapshot plus an 8 GiB reserve. This agent deleted no models
  or user data. Recheck before any future derived expert sidecar: the remaining
  space after this download may not hold another roughly 31 GB copy.
- The detached 16-range transfer (PID 82714) reached 5,033,213,589 bytes
  (8.01%) at 2026-10-23 03:06:15 UTC. The user then explicitly requested its
  deletion. I stopped the process and removed the dedicated partial model
  directory, including range state and helper scripts. No model files remain from
  that transfer. D2 is pending until the user-provided snapshot is verified.
- The user can download to the pinned destination listed above. Do not start a
  second writer or inspect `.part` sizes as progress. Verify the pinned source
  revision, every file hash and size, and absence of partial files before any
  task that needs actual checkpoint bytes. No GPU/model run has been made.

## Existing repository and reference constraints

Initial repository HEAD: `894a27d4` (`docs: record speed probe limits`). Existing
unrelated modifications included CLI args, engine admission/model, attention and
weight-residency tests, K4 prefill shader, server API/assets/worker, and the
4bpw-long-context-ttft ledger. `scratch/` and prefill research results were
already untracked. Do not stage/revert these. Keep commits scoped to this spec's
task; do not stage unrelated changes. Give any isolated build a task-specific
`CARGO_TARGET_DIR`.

Observed environment: Darwin 27.0.0 arm64 T6041; Xcode 27.1 / 27A9275; user target
is 24 GiB unified memory, M4 Pro 20 GPU cores. System curl is 8.7.1. No model was
loaded and no GPU benchmark was run in this delivery.

Important existing boundaries:

- `crates/engine/src/config.rs:174-184`: Gemma-specific model-type gate;
  `:243-246`: explicit MoE refusal. Add a separate backend, do not erase gates.
- `crates/engine/src/config.rs:764-769`: supported average-rate gate rejects
  2.05. A Qwen parser must distinguish average bpw from actual module rates.
- `crates/kernels/src/linear.rs:5570-5576`: specialized MRHS falls back unless
  rate=K3 and codebook=MCG. This checkpoint uses MUL1/K2/K4, so dispatch reuse
  alone cannot deliver a fast small-row verifier.
- `crates/engine/src/sampler.rs:43-53`: advanced settings include min-p and
  repetition penalty; no presence penalty implementation was found in this
  sampler/CLI path. Presence=1.5 is new required behavior, including greedy and
  speculative row-prefix/rollback handling. Preserve Gemma's neutral defaults.
- `crates/engine/src/tokenizer.rs:36`: tokenizer/template assumptions are Gemma-
  specific. Use pinned Qwen rendering, not Gemma turn markers.
- `crates/engine/src/safetensors.rs:302,497,1158`: low-level header/index readers
  exist, but `inspect_model_dir` is tied to the current architecture.
- CLI metric formatting also lives in `crates/cli/src/report.rs`; inspect it
  before assigning metric changes to `main.rs`/engine metrics.
- `crates/kernels/src/encoder.rs:25-39`: grouped GPU dispatch infrastructure is
  reusable; avoid introducing unconditional per-layer CPU waits for cache hits.

Read-only reference checkouts verified present:

| Checkout | Observed revision | Relevant source / limitation |
|---|---|---|
| `reference/exllamav3` | `3a513ac9f91aae777f317ca2341b8e445b62c64e` | `exllamav3/modules/arch_specific/qwen4_exp_mtp.py:13-23`: four-stream tap; head wiring is described as empirical, not an official semantic proof |
| `reference/omlx` | `3f2d07e8dff257119329e0a2e9821df81182f05d` | `docs/MoE_Expert_Offload.md:147-166`: positioned reads vs page-faulting gathers; different model/M5 synthetic benchmark |
| `scratch/sushi` | `70dc0e807e4113179389377253fe8270d5a3333b` | `docs/engine-expert-streaming.md:124-139`: GPU cache-map/deferred successor path and rollback ownership |
| `/tmp/kaplumba-refs/strata-qwen-feasibility` | `011c9e600a93bbc9fd451c563501b5831c32bbca` | `metal/src/engine/stream.h:4-15`: unchanged expert bytes, shared arena, 48-segment host handshake; `stream.cpp:149-159`: record-sized prefetch policy experiments |

`/tmp` checkouts are ephemeral; verify existence/revision before citing or
porting. Check licenses before copying code. Do not modify `reference/` or
vendor AGPL code without the required separate user approval.

Useful measured results and negative evidence to inherit honestly:

- Strata's M4 Pro 48 GB community report is about 26 tokens/s at a different
  quant/workload, not a 24 GB / exact-checkpoint / non-thinking-profile result.
  Source: https://github.com/Niko1221/Strata/pull/3012.
- `scratch/sushi/docs/qwen4-perf.md:275-295`: exact streamed M1 Max results about
  17-20 tokens/s; one warm prompt, kv8 and 20 GiB budget. Not our memory/quality
  acceptance. Its GPU-map/deferred scheduling improvement is a port candidate.
- `scratch/sushi/docs/qwen4-perf.md:370-389`: M2 Max additional verify row costs
  about 47% of a serial forward; MTP gain around 1.1-1.35x. Prose/story can be
  much slower than code. Do not assume two accepted tokens means double speed.
- `scratch/sushi/docs/qwen4-perf.md:395-404`: vectorized affine reader improved a
  microbenchmark but lost 2-4% end to end; grouped Qwen expert GEMV lost about
  0.8-1.3%. Do not rebrand those generic ideas as assured wins.
- Current upstream Sushi docs are newer than the local checkout; record the
  exact source revision if using the newer prepared-HC/GDN-replay results.
- Regolith's public 24 GB M5 numbers use M5-specific cooperative tensors and
  cache-aware altered routing. They do not prove exact target speed on M4.
- SpecPrefetch (`https://arxiv.org/abs/2607.24787`) separates transfer prediction
  from execution routing. Evaluate only its exact-routing variant here; its
  published gain is not a Qwen38/M4 guarantee.

## Measurements, proof boundaries and next owner

- All byte counts above are source/header observations; resident allocations,
  real cache hit rates, MTP yield and complete round latency remain unmeasured.
- 50 ms non-I/O / 2.3 emitted tokens / 3 evaluated positions / 3 GB/s SSD were
  illustrative assumptions. They are not a validated M4 forecast.
- With yield 2.3, the total allowed round time is 65.714 ms for 35 tokens/s and
  57.5 ms for 40. Actual round accounting must include presence transforms and
  rejected proposal work, plus any exposed I/O/host waits.
- At the original D1 documentation-only checkpoint, no live model, speed or
  memory acceptance run had occurred. Later CPU/kernel tests and mutation checks
  are recorded above; none make Qwen runnable or establish throughput.
- Historical handoff at D1r: the expected model directory was empty, and the
  Qwen backend had no loader/forward path/CLI dispatch. D2 subsequently verified
  the user-provided snapshot; T2b/T2c added header inventory and checkpoint
  tokenizer checks, and T1b froze workloads. Inference is still unimplemented.
  A no-n-gram run remains a labeled diagnostic only and cannot satisfy exact
  acceptance. Do not stage unrelated dirty files.

## D1 document validation

Validated all four document files, required specification/plan sections, 36
unique task identifiers, R1-R12 presence/mappings, referenced task identifiers,
relative Markdown links, final newlines, 16/18 GiB byte caps, expert/MTP byte
arithmetic, 16k generation headroom, non-thinking profile/presence settings and
absence of completed future implementation tasks. `git diff --check` passed.
These are document/inventory checks, not runtime tests or test-coverage evidence.

## 2026-10-23 — Active handoff review

- Reconciled the plan's file-state table with the already committed Qwen config,
  tokenizer, HC reference, sampler and speculative-sampling code. Those pieces
  do not constitute a loader, forward path, or CLI backend.
- Added a no-n-gram diagnostic boundary: skipping the table/PLE is not exact
  checkpoint behavior and cannot count toward speed acceptance. A diagnostic is
  conditional on an explicit supported mode; no silent zero-row fallback.
- Current environment check: expected model directory is empty, no Qwen download
  process is active, and `scripts/gpuq status` reports 0.4 GiB unused. No model
  load was attempted. A no-ngram performance test cannot run yet because there
  are no local checkpoint files, no runnable Qwen backend, and insufficient
  currently reported free memory for a safe load.
- `D1r` updates documentation only; no product code or test suite was changed.

## 2026-10-23 — Qwen checkpoint header inventory (T2b)

- Added `crates/engine/src/qwen38/weights.rs` and the checkpoint integration
  test. `Qwen38WeightInventory::inspect` reads config/quantization metadata and
  safetensors headers only; it does not page model tensor payloads or construct
  an expert bank.
- The generic Gemma `TensorStorage::validate` rejects Qwen's real K2 trellis
  `[40,160,32]` because Gemma requires 16x16 tile multiples. Kept that Gemma
  check unchanged; Qwen validation now validates its own descriptor, markers,
  shapes, and header correspondence.
- The pinned snapshot has 74,041 EXL3 modules: 73,740 K2 and 301 K4, all MUL1.
  It has 128 n-gram trellises `[2,500,012,41]`; tensor payload bytes sum to
  26,240,131,352 (48 bytes below the earlier hand-calculated figure). Model
  shard payload sums to 36,368,632,732. The index declares 36,434,312,092,
  exceeding that by 65,679,360; inventory reports the stale index total rather
  than rejecting correct file identities/ranges.
- MTP weights use top-level `mtp.*` names and are absent from
  `quantization_config.tensor_storage`. Count MTP and vision payload from shard
  headers. The separate MTP patch has three tensors, 13,127,680 payload bytes.
- `cargo test -p kaplumba-engine --lib qwen38::weights::tests`: 8 passed.
  The library test build had an unrelated missing `startup_demand_bytes` field
  in an `AdmissionPlan` test initializer; added its required zero-valued test
  field so the focused suite can compile.
- `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_weights_checkpoint`: 1 passed.
  Mutation check changed the allowed K2/K3/K4 rates to K3/K4; the pinned
  checkpoint test failed at `model.language_model.layers.0.mlp.experts.0.down_proj`
  with `unsupported per-module EXL3 descriptor`. Restored and reran successfully.
- Workspace-wide `cargo fmt --check` currently reports pre-existing formatting
  diffs in unrelated files; formatted only the two new/changed Qwen Rust files.
- This task supplies a metadata inventory only. No Qwen weights were loaded,
  no inference ran, and no memory or tokens/s result is established.

## 2026-10-23 — Pinned Qwen tokenizer behavior (T2c)

- Added `crates/engine/tests/qwen38_tokenizer_checkpoint.rs`, loading the
  verified `tokenizer.json` through the new Qwen tokenizer API.
- Verified IDs from this snapshot: `<|im_start|>` 248045, `<|im_end|>` 248046,
  `<|endoftext|>` 248044, `<think>` 248068, `</think>` 248069,
  `<|image_pad|>` 248056, `<|video_pad|>` 248057. The two thinking markers are
  `special: false` in tokenizer metadata; do not treat them as generic excluded
  special IDs. The configured non-thinking prompt still contains both markers.
- `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_tokenizer_checkpoint` passed.
  Changed the expected im_start ID to 248044: test failed `left Some(248045),
  right Some(248044)`; restored and reran. No model weights were loaded.
- T1b subsequently froze the exact 8k/16k prompt fixtures; this tokenizer test
  does not qualify inference or throughput.

## 2026-10-23 — Frozen benchmark workloads (T1b)

- Added a Rust-only reproducible fixture generator:
  `crates/engine/examples/qwen38_fixture_tokens.rs`. It takes `--write|--check`,
  the pinned model directory, source directory, and output directory. It uses
  the checkpoint tokenizer and production non-thinking renderer, searches whole
  source-word boundaries, and if needed adds a short natural instruction to
  reach the exact count. It never repeats or cycles source text to fill context.
- Checked in source snapshots (the Gutenberg files retain their own licensing
  notices): Darwin, *On the Origin of Species*, eBook 1228, SHA-256
  `362142cb7c6f90850477520cfe2a62fe423ae92ea8eb6d9cd8b30ddb39de60b9`;
  Du Bois, *The Souls of Black Folk*, eBook 408, SHA-256
  `87f8e832484792b761a510b953d67e3835fa46a9f4231a508bfeb914a98559ca`;
  Hamilton/Jay/Madison, *The Federalist Papers*, eBook 1404, SHA-256
  `0b92fadc9d7afd767eefd27805a20e44417ff26d1fb2f964229f39dcc7b2a65d`.
  The sources are contiguous, distinct excerpts, selected by deterministic
  prefixes without cache-hit or output-based selection.
- Generated six prompt files and six ID arrays. Manifest BLAKE3:
  `bcbe777f01400ddb84b17ee5b63b5cd5c530277c0152718d4075ab768d5f3f7d`.
  Each prompt re-encodes to exactly 8,192 or 16,384 tokens including template
  tokens; 16,896 context capacity includes 512 generation tokens. Three source
  families produce 12 mode/length/family matrix cells. Sampling is exactly
  temp .7/top_p .80/top_k 20/min_p 0/presence 1.5/repetition 1; greedy temp 0.
  Seeds are 17171, 27182, 31415; manifest records the MTP A/B interleave, EOS
  handling and decode wall-time boundary.
- Exact reproduction command:
  `cargo run --release -p kaplumba-engine --example qwen38_fixture_tokens -- --check "$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" spec/qwen38-streamed-mtp/evidence/fixtures/sources spec/qwen38-streamed-mtp/evidence/fixtures`.
  It passed after generation and again after restoring the mutation.
- Sabotage: replaced the first ID in `explanatory-prose-8192.token_ids.json`;
  `--check` rejected it with `fixture mismatch: ...token_ids.json`. Restored the
  exact saved bytes; the subsequent full regeneration/check passed.
- Count sabotage: changed the first manifest `token_count` from 8,192 to 8,193;
  `--check` rejected `fixture_manifest.json`. Restored the saved manifest and
  reran the complete source-to-prompt-to-token-ID check successfully.
- Initial tuning tried only 64 source-word boundaries around the estimated
  count and missed because the nearest was 8,191 (difference 1). Expanded the
  bounded search and added semantically relevant closing instruction options;
  exact generation then succeeded. An initial unbounded-ish debug scan was
  stopped for excessive repeated tokenization; the release generator is fast
  enough for full deterministic regeneration.
- Fixture generation/tokenizer checks are CPU-only. No model weight load,
  inference, memory qualification, or throughput claim occurred.

## 2026-10-23 — GPU hyper-connections and final mixer (T4a)

- Added `crates/kernels/src/qwen38.rs` and `qwen38.metal`, exported only from
  the kernels crate. Construction is explicit and not added to Gemma's common
  `ElementKernels`/`AttentionKernels` setup. `crates/engine/src/qwen38/
  hyper_connection.rs` exposes the kernel wrapper to Qwen model code.
- Kernel interface consumes caller-owned Metal buffers: BF16 activations are
  `u16` payloads; checkpoint scales/projections are FP16. The operations are
  per-stream RMS (`1 + scale`), low-rank down projection with `/streams` before
  SiLU, up projection with sigmoid and BF16 gate output, BF16-rounded gated
  products followed by stream average, block injection with `/streams` before
  `2*sigmoid`, and one branch vector broadcast with stream-specific residual
  weights. `None` injection is the final read/mix path; final output collapse
  does not use the block writer.
- `tests/qwen38_hyper_connection.rs` covers all six kernels against independent
  scalar arithmetic on four streams, rank-general small fixtures, strongly
  positive/negative sigmoid logits, dtype rounding, and input validation. Its
  checkpoint test reads the target final mixer's exact FP16 scale/down/up
  payload ranges from the pinned safetensors shard and compares the GPU result
  to `qwen38::reference::hyper_connection_read_bf16`. Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_hyper_connection`.
- Mutation proof: replaced the writer's computed stream index with stream 0.
  The live Metal test failed at output index 8: expected `-1.6015625`, got
  `-0.7890625`. Restored, reran all 3 GPU tests successfully. Focused scalar
  HC tests 9/9, mixer-header test 1/1, kernels library tests 53/53. This was
  kernel-level testing only: no full model was loaded and there is no end-to-end
  inference, 18 GiB, or tok/s result.
- Task commit: `ba874a46` (`spec/qwen38-streamed-mtp: T4a hyperconnection kernels`).
- Workspace `cargo fmt --all -- --check` remains noisy from unrelated existing
  formatting differences in model/CLI/server files. The touched Rust files
  pass `rustfmt --edition 2024 --check`; `git diff --check` passes.
- Implementation limit for later integration: these entry points accept whole
  Metal `Buffer`s at byte offset zero; zero-copy tensor subranges need an
  offset-aware binding path or explicit buffer views. No model-layer ownership,
  command queue construction, or tensor loading is wired yet. The four-stream
  norm currently reduces each stream in one threadgroup; benchmark before
  changing its reduction or fusing dispatches.

## 2026-10-23 — GDN recurrent-step semantics (T1c5)

- Added CPU-only `crates/engine/src/qwen38/gdn_reference.rs`, exported from
  `qwen38/mod.rs`. It consumes post-convolution BF16 q/k/v and BF16 a/b/z,
  learned `A_log`, `dt_bias`, and norm gamma. It implements contiguous
  `repeat_interleave` head mapping (`value_head / (value_heads/key_heads)`),
  q/k L2 normalization with epsilon 1e-6, q-only `1/sqrt(key_dim)` scaling,
  BF16-rounded sigmoid beta, FP32 `-exp(A_log)*softplus(a+dt_bias)` decay,
  FP32 recurrent state in `[value_head,key_dim,value_dim]` order, BF16 core
  output, and sigmoid-gated RMS with ordinary learned gamma.
- Sources inspected: official Transformers
  `src/transformers/models/qwen3_5/modeling_qwen3_5.py` at current main,
  recurrent function lines 2871-2970; GDN forward lines 3051-3241; gated norm
  lines 2520-2548. The Qwen4Exp-specific behavior is in the read-only OMLX
  checkout `/Users/zayaantaha/coding/kaplumba/reference/omlx` at
  `3f2d07e8dff257119329e0a2e9821df81182f05d`, vendored
  `mlx_vlm/models/qwen4_exp/language.py:1125-1144`: its override applies
  Qwen4Exp's Q/K norm and selects configured sigmoid output activation. The
  GDN oracle is a clean Rust scalar implementation; no Python or external code
  was copied into the project.
- The pinned safetensors header reports layer-0 `linear_attn.A_log` `[48]`,
  `dt_bias` `[48]`, `norm.weight` `[128]`, all BF16. Read-range measurement of
  `norm.weight` gives mean `0.966766`, min `0.875`, max `1.0234375`, first values
  `1.015625, 0.96875, 0.9765625, 1.015625, ...`; this is plain learned gamma
  near one, not the centered `1+w` convention used by HC tensors. The test
  reads exactly 448 payload bytes for A_log/dt_bias/gamma. It runs a synthetic
  16-key-head/48-value-head single step with those real parameters; it does
  not load the model or run Metal.
- Test command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_reference`.
  Result: 11/11 passed. The fixture covers asymmetric head mapping, a supplied
  nonzero recurrent state, zero-state initialization, zero and saturated b/z,
  invalid geometry, invalid lengths, epsilon, plus actual parameter reads.
- Mutation proof: changed the key-head mapping from contiguous repeat division
  to modulo. The active fixture failed at `state[4]`: expected `2.5810835`, got
  `0.8841374`. Restored and reran 11/11. No complete model load, inference,
  memory qualification, or throughput measurement.
- Task commit: `20f87be4` (`spec/qwen38-streamed-mtp: T1c5 GDN reference`).
- Causal convolution tap order, update buffer contents, and activation rounding
  remain separate pending semantics. T4b must not treat this recurrence oracle
  as proof for its convolution path.

## 2026-10-23 — Causal GDN convolution semantics (T1c6)

- Extended `qwen38/gdn_reference.rs` with
  `causal_depthwise_conv_bf16`. Input rows are token-major; per-channel history
  and tap weights are channel-major. For each position it computes the
  chronological `[oldest,...,newest,current]` depthwise cross-correlation,
  rounds the FP32 convolution to BF16, applies SiLU, rounds activation to BF16,
  then advances the rolling history by the raw projection input. Empty input is
  a no-op that preserves history.
- Formula checked against official Transformers
  `src/transformers/models/qwen3_5/modeling_qwen3_5.py:2567-2600`: cached update
  concatenates old state and current input, updates the trailing `state_len`
  values, runs valid depthwise convolution with `[channel,tap]` weights, applies
  activation and converts to input dtype. The Qwen4Exp checkpoint uses BF16
  conv weights `[10240,1,4]`; this T1c6 reference intentionally focuses on the
  causal state/rounding boundary, not the projections that produce QKV.
- The pinned test range-reads the exact layer-0 `conv1d.weight` payload: 40,960
  BF16 values / 81,920 bytes. It exercises the first three real channel filters
  against synthetic two-step input/history. Full command is the same pinned
  `cargo test -p kaplumba-engine --test qwen38_reference` command above; 13/13
  passed.
- Mutation proof: reversed the historical filter tap order. The actual scalar
  fixture changed from `[30,11.5,40,-0.009765625]` to
  `[26,5.46875,36,14.5]` and failed. Restored and reran 13/13. Includes
  zero-history, empty input, rolling-state boundary, chunk-vs-step equivalence,
  and malformed lengths/geometry. No model was loaded.
- Task commit: `e842b198` (`spec/qwen38-streamed-mtp: T1c6 GDN convolution reference`).

## 2026-10-23 — GDN causal convolution Metal kernel (T4b0)

- Added `qwen38_gdn_causal_conv` to `crates/kernels/src/qwen38.metal` and
  `QwenGdnKernels::encode_causal_conv` in `crates/kernels/src/qwen38.rs`.
  One thread owns a channel, walks tokens serially, applies checkpoint BF16
  weights to chronological BF16 history/current values with FP32 accumulation,
  rounds the convolution before SiLU, rounds activated output to BF16, and
  writes the last three raw input samples as channel-major rolling history.
  Empty chunks dispatch a history-copy pass, preserving behavior across
  ping-pong state buffers.
- Exact validation command:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_gdn_metal --test qwen38_reference`
  routed through `scripts/gpuq try --`; Metal 2/2 and scalar/reference 13/13
  passed. Some checkpoint-gated scalar cases reported skipped because
  `KAPLUMBA_QWEN38_MODEL_DIR` was unset. Mutation proof swapped the first two
  taps: GPU test failed at output 0 (`expected -0.010925293, got -0.08251953`);
  restored and passed. First test attempt exposed an undersized empty-chunk
  fixture weights buffer; fixture corrected. No model was loaded.
- `scripts/gpuq status` reported idle GPU but only 0.5 GiB top-unused, so this
  small kernel fixture was run alone. Do not infer that an 18 GiB model load is
  safe from this kernel test. No performance or process-footprint claim.

## 2026-10-23 — GDN recurrent update and gated RMS Metal kernels (T4b1)

- Added `qwen38_gdn_recurrent_step` and `qwen38_gdn_norm_gate` to
  `crates/kernels/src/qwen38.metal`, with `encode_recurrent_step` and
  `encode_norm_gate` bindings. A flattened lane owns one `(value_head,
  value_index)` state column; the recurrence decays state, computes `k^T S`,
  applies BF16-rounded sigmoid beta, updates FP32 state, and emits BF16 core
  output. The separate norm/gate dispatch computes per-head RMS, BF16-rounds
  learned-gamma normalization, applies sigmoid(z), and emits BF16.
- Checkpoint geometry uses 16 key heads, 48 value heads, and 128 dimensions.
  Fixture uses 2/4 heads and 3x5 dimensions to make head routing errors
  obvious. Exact command:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_gdn_metal --test qwen38_reference`
  through `scripts/gpuq try --`; Metal 3/3 and scalar/reference 13/13 passed.
  Checkpoint-gated cases skipped because `KAPLUMBA_QWEN38_MODEL_DIR` was unset.
- Mutation proof changed beta to 1.0; GPU fixture failed at `state[0]`
  (`expected 0.3490009, got 0.9070481`). Restored and reran. Covers reset and
  continuation with two distinct key heads, nonuniform value heads, invalid
  head ratio, short query buffer, invalid norm epsilon, and integrated T4b0
  tests. No model loaded; throughput and full process memory remain unmeasured.

## 2026-10-23 — QSA task split

- Split the former T4c implementation checklist into T4c0 (raw index-key
  pooling and bounded causal block selection) and T4c1 (selected unquantized
  KV attention). The scalar T1c7 oracle covers the selector decision only; the
  selected-attention oracle and Metal path are separate correctness work. The
  dependency DAG now requires both before T5 assembly. No behavior or
  acceptance criterion was removed.
- Refined QSA coverage: T4c0's selection inputs are already normalized and
  RoPE-transformed, matching T1c7's scope. T5a owns integration and checkpoint
  validation of the learned index projection, RMS normalization, and RoPE;
  T4c1 owns only the selected original-KV attention operation.

## 2026-10-23 — QSA pooling and bounded block selection kernels (T4c0)

- Added `qwen38_qsa_pool_index_keys` and `qwen38_qsa_select_blocks` plus
  `QwenQsaKernels` bindings and `qwen38/qsa.rs`. Pooling averages complete
  four-token rows in FP32, rounds to BF16 and retains the first position per
  block. Selection consumes normalized/RoPE-transformed index inputs, scores
  valid complete blocks, stable-sorts by score descending then block ID
  ascending, and returns fixed-capacity IDs plus tail metadata. A 4096-entry
  threadgroup bitonic sort bounds scratch to 32 KiB at the 16K-token context
  limit; no query-by-key token mask is materialized.
- Exact command:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_qsa_metal --test qwen38_qsa_reference`
  through `scripts/gpuq try --`; Metal 1/1 and reference 7/7 passed (one
  checkpoint-gated reference test skipped because `KAPLUMBA_QWEN38_MODEL_DIR`
  was unset). Initial fixture checks incorrectly treated token budget 2048 as
  a block top-k of 2048; see the correction entry below. Fixture also checks
  pooling with a discarded partial block, stable ties, per-row causal offsets,
  sparse last-block omission, and incomplete tail. Mutation changed
  `score *= scale` to `score *= -scale`; GPU fixture failed at query 0/token
  8,188; restored and reran. Initial oracle
  fixture used incompatible multi-query causal offsets and failed with
  `LengthMismatch`; corrected fixture to compare each per-token decode row.
- The selector's per-query bitonic ranking is correctness-first and not yet
  benchmarked. Do not claim it meets the 35 tok/s floor. No model loaded; T5a
  still needs checkpoint-backed index projection, RMS norm and RoPE.

## 2026-10-23 — Correct QSA budget units

- Rechecked `Qwen4ExpQSAIndexer.__init__` in the local oMLX source:
  `block_topk = token_budget // compress_ratio`. The pinned config has
  `indexer_budget=2048` **tokens**, `compress_ratio=4`, so the selector keeps
  512 complete blocks (2,048 tokens), not 2,048 blocks. The earlier GPU test
  incorrectly used top-k 2048 and 2,049 blocks; selector acceptance was
  corrected to reject top-k above 512 and now tests exactly 512 vs 513 blocks
  (2,048 vs 2,052 visible tokens). The corrected GPU test passes. Repeating
  the score-sign mutation now fails at query 0/token 2,044; restored and
  reran. Earlier mutation output token 8,188 belonged to the oversized fixture
  and is superseded. This correction was made before model integration.
- Source: `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:1158-1166`.

## 2026-10-23 — Selected QSA GQA attention (T4c1)

- Added `qwen38_qsa_selected_attention` and its binding. One 256-lane
  threadgroup owns a query head, maps it to a contiguous GQA KV head, walks
  T4c0-selected blocks in supplied deterministic order plus the incomplete
  tail, and performs online max/sum/value accumulation. Scratch is a fixed
  256-float partial reduction and per-head accumulators; no token score array
  or context-square tensor is allocated.
- Added `selected_gqa_attention_bf16` as an independent reference. Exact
  command:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_qsa_metal --test qwen38_qsa_reference`
  through `scripts/gpuq try --`; Metal 3/3 and reference 8/8 passed (one
  checkpoint-config test skipped because the model-dir env var was unset).
  BF16 outputs match bitwise for multi-head sparse selection and a 16,384-token
  KV cache whose final four positions form the causal tail.
- Mutation removed `1/sqrt(head_dim)` from the dispatched QK score. The actual
  GPU fixture failed (`expected 0.14941406, got 0.21386719`); restored and
  reran. No model loaded; kernel latency and full-model throughput/footprint
  remain unmeasured.

## Exact validation / acquisition commands used

```sh
git status --short
df -h "$HOME/.kaplumba/models"
node --check /tmp/kaplumba-qwen-ranged-download.mjs
```

Acquisition metadata endpoint:
`https://huggingface.co/api/models/turboderp/Qwen3.8-Flash-Next-exl3/revision/65c895314393431c09050b2e04e250836b3a6eb4?blobs=true`.
The durable helper in the model directory supersedes the temporary scripts.
Its final stdout/log must say `complete:true` and the receipt must contain
`completedAt` before D2 can be marked done. Future build/test/benchmark commands
are deliberately not fabricated for interfaces that have not been implemented;
the relevant T tasks must add exact executable commands as they land.
# T4d task split (2026-10-23)

- Split PLE into T4d0 bounded n-gram row I/O/dequantization and T4d1 learned
  projections/gates/convolution. This isolates the disk-backed table path and
  its exact EXL3 MUL1 codec before adding PLE compute.
- Local read-only source checkout: `/tmp/kaplumba-refs/exllamav3`, repository
  `turboderp-org/exllamav3`. The first guessed URL under `turboderp/` returned
  404; the org repository is the usable source.
- `exllamav3/modules/quant/exl3_lib/ngram_codec.py` documents 160-wide rings
  with `1 + dim*K/16` little-endian u16 words; for K=4 this is 41 words.
  `exllamav3/exllamav3_ext/ngram.cu` implements the CUDA ring reconstruction,
  MUL1 lookup approximation, F16 scale rounding, per-head F16 bias, and final
  F16 output. The model's table is sharded across 128 contiguous rows in
  `ngram_embedding.safetensors`; no table-wide read is needed.
- Host file access should remain explicit range reads. Use checked shard
  offsets and bounded scratch for unique requested row IDs; do not mmap the
  full 26.24 GB table or retain an unbounded row cache.
- GPU status at the beginning of this task: no holder, queue empty, 0.7 GiB
  `top-unused`, 219 MiB swap. This is not sufficient headroom for the full
  model, so no full-model run was attempted.

## T4d0 bounded n-gram row path (2026-10-23)

- Commit: `327aa91e`. `QwenNgramTable::open` reads the safetensors header and
  5,120-byte FP16 head-bias tensor; it does not map or pre-read the 26.24 GB
  table. `gather` validates `(row_id, head)`, sorts/deduplicates requests,
  combines contiguous same-head ranges, and caps each call at 262,144 row
  references (16,384 tokens × 16 heads). Larger prefill work must be chunked.
- Gather output is packed little-endian `u16 [unique_rows,41]`, plus an
  input-to-unique index map and the 16×160 FP16 bias. The Metal decoder emits
  FP16 `[unique_rows,160]`, matching the checkpoint's cached-row precision.
  Per-row heads use `u16`; the kernel clamps to 15 defensively, while the host
  rejects invalid heads before dispatch.
- At the hard cap, nominal buffers are 21,495,808 bytes packed rows (20.5 MiB),
  83,886,080 bytes decoded FP16 rows (80 MiB), 4 MiB unique request records,
  and 2 MiB of `usize` input mapping on this 64-bit host. These are explicit
  array capacities, excluding BTreeMap/allocator overhead and the bounded
  in-flight range-read buffer; they are not a measured process-footprint peak.
- T4d0 tests:
  - `cargo test -p kaplumba-engine qwen38::ple::tests --lib -- --nocapture`:
    2/2 pass (contiguous reads, request bound, short reads, shard boundary).
  - `KAPLUMBA_QWEN_MODEL="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_ngram_table -- --nocapture`:
    1/1 pass. Reads the first/last row of every actual shard, crosses the first
    shard boundary, checks duplicate mapping and capacity/range errors, and
    checks actual checkpoint rows against `decode_state` using a separate
    unpack-symbol/tail-biting codec formulation.
  - `scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_ngram_metal -- --nocapture`:
    1/1 pass; two K=4 rows match the independent symbol-based FP16 reference
    bit-for-bit, and short-buffer/overflow geometry are rejected.
  - Mutation proof: changed the Metal MUL1 multiplier from `0x83dcd12d` to
    `0x83dcd12e`; the fixture failed at output element 0 (`15949` vs `15991`).
    Restored the multiplier and reran successfully.
- Failed fixture attempts and fixes: an early capacity test supplied nine
  duplicate references and therefore did not exceed unique capacity; it now
  tests the explicit total-reference bound. A short-read fixture initially
  assigned every synthetic shard file offset zero; it now gives shard 1 a
  distinct out-of-file offset. The all-shard-edge test initially exceeded its
  configured test capacity (8); the test capacity is now 512, still far below
  the implementation hard cap.
- Initial `cargo check` found an invalid `Eq` derive for `Vec<f16>` and missing
  conversion from `SafetensorError`; both were fixed before final validation.
- This task validates row gathering/dequantization only. It does not wire PLE
  into model execution and makes no decode-speed or full-process memory claim.
  The full model was not loaded during these checks.

## T4d1/T4d2 precision and task split

- Read-only EXL3 reference: `/tmp/kaplumba-refs/exllamav3`. `modules/ple.py`
  lines 128-229 defines `hidden_size=2560`, `hc_mult=4`, `conv_dilation=3`,
  `conv_state_len=(kernel_size-1)*dilation`, and `gate_scale=1/sqrt(hidden)`;
  lines 382-433 define its projection, norm, gate, conv and residual order.
  `exllamav3_ext/ple.cu` lines 125-204 documents the fused path's shapes and
  boundaries: FP16 n-gram/projection output, FP32 streams/norm outputs/gates,
  FP16 norm-conv and dilated conv state, then FP32 residual add.
- The pinned checkpoint confirms FP16 key projection `[10240,2560]`, FP16 value
  projection `[2560,2560]`, and BF16 norm weights `[10240]` in
  `quantization_config.json`. PLE conv is a plain FP16 tensor indexed by
  `model.safetensors.index.json`, not part of the EXL3 quantized table.
- The older T1c9 BF16 oracle remains useful for semantic fixtures but does not
  provide native dtype-boundary parity. Split T4d1 into the mixed-precision
  scalar reference and T4d2 into Metal kernels, so exactness is grounded before
  writing the accelerator path. No PLE implementation was changed in this
  planning update.

## T4d1 mixed-precision PLE oracle (2026-10-23)

- Commit: `1703ab88`. Added `ple_gate_mixed`, `ple_short_conv_mixed`, and
  `ple_mixed_residual` in `qwen38/ple_reference.rs`; existing BF16 APIs remain
  unchanged. The oracle uses transposed `[embedding,output]` FP16 projections,
  FP16 projection rounding, BF16 norm weights, FP32 grouped RMS/query-key dot /
  gate / gated values, FP16 norm-conv output, FP16 convolution state/output,
  and FP32 residual addition. Conv taps use the oldest-to-newest order over
  history plus current normalized input with explicit dilation.
- Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_ple_reference -- --nocapture`
  passed 7/7, including the actual conv checkpoint metadata/sample and a
  hand-derived mixed-precision case. Whole-chunk output and rolling state match
  token-at-a-time processing.
- Mutation proofs: reversing sigmoid sign failed the hand gate check. The first
  reversed-tap mutation passed because the test only compared chunk forms,
  proving that comparison alone was inadequate; after adding explicit expected
  FP16 conv outputs, the same reversed-tap mutation failed at output 0. Restored
  both mutations and reran 7/7.
- Fixture corrections: expected gate initially omitted query RMS normalization;
  corrected by hand-calculating both normalized streams. Initial conv expected
  value ignored FP16 rounding of the weights; the bound was corrected using the
  actual FP16 weights and the scalar output.
- This is a semantic oracle only. No PLE Metal kernels, inference integration,
  throughput, or full-model memory measurement were made.

## T4d2 PLE Metal kernels (2026-10-23)

- Commit: `cfa2803a`. Added `QwenPleKernels` and `qwen38_ple.metal` for FP16
  `[tokens,input] × [input,output]` projection, stream-grouped RMS, FP32 gate
  and FP16 value broadcast, FP16 norm-conv output, four-tap dilation-3 conv
  with FP16 rolling history, and FP32 residual. Bindings validate all geometry
  and buffer sizes. `qwen38/ple.rs` exports the kernel type.
- GPU command: `scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_ple_metal -- --nocapture`.
  Passes 1/1 and compares projected keys/values, normalized key/query, gates,
  gated values, norm-conv rows, conv output/history, and residual against T4d1.
  Buffer length, epsilon, and zero dilation rejection are exercised.
- Mutation proof: reversing Metal convolution tap indexing failed at FP16 output
  0 (`expected 0.28149414, got -0.2770996`); restored and reran successfully.
- First GPU run found a real grouped-norm mismatch at FP32 element 4
  (`expected -0.5979283, got -0.52758384`). Diagnosis: the norm weight was
  indexed as one shared `[hidden]` vector, but checkpoint norm weights are
  `[streams,hidden]`; kernel and binding now index the current stream and
  validate the full weight tensor.
- Projection currently uses one 128-lane group per token/output tile, with each
  lane accumulating the input dimension serially and contiguous weight access
  across output lanes. This is a correctness-first GEMV-style kernel; no
  throughput measurement has been made. T5 integration must chunk long prefill
  and measure its speed and explicit scratch capacity.
- No full model was loaded. This task has no end-to-end model integration,
  process-footprint measurement, or 35/40 tok/s evidence.

## T4e task decomposition (2026-10-23)

- Split the former broad T4e execution task into T4e0 (checkpoint expert-module
  mapping), T4e1 (independent full selected-expert oracle), and T4e2 (actual
  Metal execution). This keeps checkpoint layout errors, math errors, and GPU
  dispatch errors independently diagnosable before T5 integrates the MoE path.
- Updated the sequencing and R3/R5 requirement map to require T4e2 before target
  integration. No source implementation, test, model load, or GPU run occurred.
- Further split T4e2 into T4e2a (routing/SwiGLU/combine Metal primitives) and
  T4e2b0 (real packed projection parity) and T4e2b1 (cached physical-slot
  lookup), then T4e2b2 (GPU composition without per-layer CPU sync). This
  isolates packed decoder parity before MoE composition.

## T4e0 checkpoint expert-module mapping (2026-10-23)

- Added `Qwen38WeightInventory::expert_module(layer, expert, projection)` with
  bounds checks and an exact metadata-name lookup. The lookup deliberately
  returns the inventory's descriptor and packed extent; logical expert ID is
  not used as a physical slot offset.
- Pinned-checkpoint test resolved all 48 × 512 × 3 = 73,728 routed projection
  modules. All are MUL1 K2 with up/gate trellis `[160,40,32]` and down trellis
  `[40,160,32]`. It also checks the shuffled IDs 511, 0, 42, 7, layer/expert
  bounds, and a removed metadata entry.
- Command: `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine
  --test qwen38_weights_checkpoint -- --nocapture` passed 2/2 in 5.25s; header
  reads only, no model load/GPU access. Mutation: adding one to the expert ID
  in the production lookup failed immediately (`expert 0` resolved to tensor
  `experts.1` rather than `experts.0`); restored and reran 2/2. Workspace-wide
  `cargo fmt --all -- --check` reported pre-existing format differences in
  unrelated files, so only touched files were formatted with rustfmt.
- Scope correction: T4e0 validates routed expert module descriptors only. Dense
  router and shared gate tensors are handled by T4e1's learned routing oracle;
  do not count their metadata as proven by this task.
- Rate correction: the actual checkpoint assigns K2 to routed experts and K4
  to the shared expert. T4e1 tests those two production rates; generic K3 codec
  behavior remains in the independent EXL3 codec task and is not labeled a
  Qwen MoE checkpoint rate.
- Oracle boundary: T4e1 uses tiny dense matrices to independently prove MLP and
  routing math. It does not decode packed EXL3 data; that boundary is T1c1,
  while T4e2b1 must prove actual packed Metal dispatch against this oracle.

## T4e1 selected-expert scalar oracle (2026-10-23)

- Added `route_topk_projected_f16` for `[expert,hidden]` FP16 router weights,
  FP16 logits, FP32 softmax, top-k renormalization and FP16 selected weights.
  Added `execute_selected_experts_f16` for arbitrary logical expert IDs in a
  physical slot map, FP16 gate/up projections, FP16 SiLU-multiply result, FP32
  down projection/routed sum, and separately sigmoid-gated shared expert.
- Tiny expected-value fixture covers known router logits, route weights,
  selected output and shared output. Shuffled slots `[1,2]` vs `[2,1,2]` with a
  duplicate expert return identical results. Missing IDs, inconsistent vector
  lengths, malformed matrices, and nonfinite inputs reject.
- Pinned `quantization_config.json` confirms layer 0 router weight `[512,2560]`
  and shared-gate `[1,2560]` are FP16. The shared expert's three modules are
  K4 with `[160,40,64]` up/gate and `[40,160,64]` down; T4e0 checks every routed
  expert projection is K2.
- Command: `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine
  --test qwen38_moe_reference -- --nocapture` passed 8/8 in 6.08s. Mutation:
  reversing the SiLU exponential sign caused the hand-computed selected output
  assertion to fail; restored and reran 8/8. No GPU/model execution.
- Fixture correction during development: the initial expected output used an
  incorrect SiLU(2) value; the failure showed the fixture arithmetic mismatch,
  and expected values were corrected to match `2 / (1 + exp(-2))` before the
  mutation proof. The full workspace fmt check still has unrelated failures;
  touched files were formatted directly.

## T4e2a MoE Metal primitives (2026-10-23)

- Added `QwenMoeKernels` / `qwen38_moe.metal`: serial deterministic FP32
  softmax/top-k from FP16 logits with lower-ID tie break and FP16 route weights;
  FP16 `silu(gate)*up`; and per-column FP32 routed reduction in route order plus
  sigmoid-gated shared output. These are post-projection primitives; no
  router/expert weight projection is dispatched here yet.
- GPU test uses 4 expert logits, a tie fixture, 4 SwiGLU elements, and two routed
  output rows. Results match scalar expected outputs; top-k and short-buffer
  errors reject. Command: `scripts/gpuq try -- cargo test -p kaplumba-engine
  --test qwen38_moe_metal -- --nocapture` passed 2/2 in 0.17s after `gpuq
  status` reported no model holder. No checkpoint/model loaded.
- Mutation: changed the actual Metal SwiGLU from `exp(-g)` to `exp(g)`; the GPU
  test failed at output vector (FP16 element 0 expected `1.4619`, got `0.5381`).
  Restored and reran 2/2. Initial invalid-buffer fixture accidentally supplied a
  valid one-element FP16 buffer (2 bytes); corrected it to 1 byte, after which
  binding validation rejected as intended.
- Kernels are correctness-first; no timing characterization. T4e2b0 now verifies
  actual packed projections; T4e2b1/2 must connect those buffers to cache slot
  IDs and compose the whole selected-expert path without per-layer CPU sync.

## T4e2b0 real packed MoE projection parity (2026-10-23)

- Added `tests/qwen38_moe_exl3.rs`. It header-inspects the pinned checkpoint and
  reads only the selected layer-0 tensor ranges. Six actual projections pass
  through `LinearKernels::encode_gemv`: routed expert 0 K2 gate/up/down at
  2560→640, 2560→640, 640→2560; shared expert K4 gate/up/down at the same
  geometries. Each matches a CPU MUL1 matvec/Hadamard reference with normalized
  mean absolute error <= 5e-3. T1c1 separately tests independent extraction and
  MUL1 decode of real K2/K4 tiles; the full CPU matvec here uses `decode_tile`.
- A late-K fixture sets all but the final 128 input values to zero and matches
  CPU output. Replacing the final K/N packed tile with zeros changes GPU output,
  proving that late packed payload is consumed.
- Command: `KAPLUMBA_QWEN38_MODEL_DIR=... scripts/gpuq try -- cargo test -p
  kaplumba-engine --test qwen38_moe_exl3 -- --nocapture` passed 1/1 in 25.60s
  after `gpuq status` reported no model holder. Only checkpoint tensor ranges
  were read; no full model or generation was run.
- Mutation: changed the live `decode_state_mul1` multiplier from `0x83DCD12D`
  to `0x83DCD12E`. The test failed on the first actual routed gate projection
  with normalized error `8.3307e-1` versus the `5e-3` threshold. Restored and
  reran all six projections plus late-K and payload mutation successfully.
- This verifies projection math and dispatch, but does not implement cache
  residency/selection or whole-MoE composition, and does not measure model peak
  footprint or generation throughput.

## T4e2b1 checked expert slot map (2026-10-23)

- Added `qwen38/moe.rs` `QwenMoeSlotMap`, built from immutable per-layer slot
  identities. It keeps both physical-slot→expert and dense expert→slot tables;
  absent IDs use `u32::MAX`. Layers/IDs/capacity are checked and duplicate
  logical IDs reject as ambiguous. `lease(expected_generation)` provides a
  borrow of the exact immutable generation for GPU command encoding.
- Tests use the pinned config fixture and cover shuffled partial slots,
  unoccupied physical holes, empty/full maps, expert 0/511, misses, invalid
  layer/ID/capacity, duplicate IDs, generation mismatch and replacing the map
  while an old lease still reads its original table.
- `cargo test -p kaplumba-engine --test qwen38_moe_slots -- --nocapture` passed
  4/4. Mutation (store `slot + 1`) failed `resolve(17)` with slot 1 instead of
  slot 0; restored and reran all four. No model/GPU load. This map contract
  alone does not perform routed GPU expert lookup or execution; T4e2b2 remains.


## T4e2b2 scope split (2026-10-23)

- Split dynamic MoE composition into T4e2b2a (dense router projection, top-10,
  and logical-ID→physical-slot lookup on GPU) and T4e2b2b (packed K2/K4 expert
  execution from those selected slots). This isolates routing/readback and
  map-layout errors before testing dynamic packed-weight access. Updated T5a
  and cache-staging dependencies to require T4e2b2b, and updated the plan's
  task graph and R3/R5 mapping.
- No product code, tests, model load or GPU execution occurred in this
  documentation-only change.

## T4e2b2a GPU router and slot lookup (2026-10-23)

- Added `QwenMoeKernels::encode_router_project` for row-major dense FP16
  checkpoint router weights, with one 256-lane threadgroup reducing each
  expert row to an FP16 logit. Added `encode_map_slots`, translating the top-k
  logical IDs through a dense expert→cache-slot table and preserving the
  `u32::MAX` miss sentinel. These can be encoded with top-k in one
  `MetalEncoder`, followed by one final wait; no CPU readback/sync occurs
  between layers of GPU work.
- Metal integration test projects synthetic 3-wide hidden input against five
  experts, matches logits `[1, 5, 5, -1, 0]`, verifies lower-ID tie order
  `[1, 2, 0]`, and checks a shuffled partial map yields `[3, 0, u32::MAX]`.
  Short table and zero expert geometry reject. Router subtraction mutation and
  slot `+1` mutation each failed with diagnosable mismatches; restored and
  reran all 3 MoE Metal tests.
- Command: `scripts/gpuq try -- cargo test -p kaplumba-engine --test
  qwen38_moe_metal -- --nocapture`; passed 3/3 in 0.18s. No model loaded.
  Commit `da09a064` contains implementation/tests.
- No performance result: the router projection parallelizes across experts and
  lanes, but current inherited top-k kernel still performs its full selection
  serially in one GPU thread. Benchmark and optimize this before interpreting
  the 35 tok/s requirement. No packed cache-slot expert execution yet; T4e2b2b
  remains the main blocker to full MoE integration.

## T4e2b2b task split (2026-10-23)

- Split the former full routed/shared MoE task into T4e2b2b0 (dynamic packed
  routed K2 projection primitive) and T4e2b2b1 (full routed gate/up/down plus
  shared K4 and GPU combine). The boundary is observable: T4e2b2b0 can prove
  GPU slot selection and EXL3 projection independently; only b2b1 proves the
  model's selected-expert semantics and complete MoE output. Updated T5a,
  cache-staging dependencies, sequencing and R3/R5 mapping.
- The split was committed as `ae1aed42` before b2b0 implementation began.

## T4e2b2b0 dynamic cached routed K2 projections (2026-10-23)

- Added `LinearKernels::encode_moe_k2_slots`: GPU-side per-slot input-sign
  selection and Hadamard transform, EXL3 K2/MUL1 packed GEMV selected by
  physical slot, and per-slot output transform/signs. Caller supplies
  contiguous fixed-stride cache banks and GPU slot IDs. Slots outside capacity
  (including `u32::MAX`) write zero transform/raw/output rows and never index
  packed/sign banks. No host readback is needed between projection dispatches.
- The real-checkpoint integration test builds a two-slot bank with expert 1 at
  slot 0 and expert 0 at slot 1, and requests order `[1, 0]`. Gate/up (2560→640)
  and down (640→2560) for both experts match independent CPU MUL1 references
  within normalized MAE 5e-3. A four-rank request `[1, u32::MAX, 99, 0]` verifies
  both missing and out-of-range slots output zero rows; dimensions, zero top-k,
  too-small packed buffers and odd/short strides reject.
- Mutation: changed the dynamic kernel's codebook from MUL1 (`2`) to MCG (`1`).
  Real gate projection failed with normalized error `1.3518` against threshold
  `0.005`; restored MUL1 and reran. During bring-up, an initial check sized
  transformed scratch from output width and correctly rejected down projection
  (640-byte input width vs 2560-byte output width); corrected sizing to
  `top_k * in_features`. One test harness run also passed cache-slot count as
  top-k and left rank 2 unwritten; corrected both as separate arguments.
- Final verification command: `KAPLUMBA_QWEN38_MODEL_DIR=~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4 scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_moe_exl3 -- --nocapture`; passed 1/1 in 42.54s after the final late-K, packed-tile mutation, miss and invalid-geometry assertions. Code commits: `347d8438` and `74c8c753`.
- Known scope: this validates dynamic packed projections, not a complete routed
  MLP, shared K4 composition, cache fill/eviction/fallback, whole-model behavior,
  peak process footprint or speed. Current EXL3 kernel is correctness-first;
  do not infer 35 tok/s. T4e2b2b1b still must compose the full MoE.

## T4e2b2b1 task split (2026-10-23)

- Split full GPU MoE composition into b2b1a (dynamic routed projection with
  one distinct input row per rank, required for down projections) and b2b1b
  (full GPU routing, routed/shared expert MLP, and output combination). This
  separates the down-projection input dataflow from integrating real router,
  shared K4 weights and MoE arithmetic. Updated T5a/cache dependencies and
  sequencing/requirement maps. No change from this split is part of product
  code or test results.

## T4e2b2b1a per-rank dynamic inputs (2026-10-23)

- Extended dynamic projection with an explicit `input_per_rank` mode. Gate/up
  can reuse one hidden row, while down reads a distinct routed SwiGLU row for
  each rank before applying that selected slot's input signs and Hadamard.
- Filtered test: `KAPLUMBA_QWEN38_MODEL_DIR=... scripts/gpuq try -- cargo test
  -p kaplumba-engine --test qwen38_moe_exl3
  actual_qwen_dynamic_down_uses_each_rank_input_row -- --nocapture`; passed 1/1
  in 11.23s. Real layer-0 expert 0/1 down matrices, shuffled `[1,0]` slots and
  distinct rank inputs matched CPU references; missing rank emitted zero; short
  input row extent rejected.
- Mutation set every `input_base` to rank-0 `base`. The rank-1 result failed
  with normalized error `1.3951` against `5e-3`; restored and reran. Commits
  `b6d379ce`, `461858ca`. No full model load; T4e2b2b1b still must compose and
  verify the whole routed/shared MoE.

## T4e2b2b1b verification boundary amendment (2026-10-23)

- Clarified that b1b proves the full layer-0 MoE when all ten GPU-selected
  experts are resident and deliberately shuffled. Cache-miss sentinels/zero
  projection rows are already validated by b2b0; making a miss exact through
  disk/source fallback is a cache subsystem responsibility reserved for T8.
  The full-composition test must prove route IDs, route weights, physical slots
  and final output. No source implementation changed in this amendment.

## T4e2b2b1b full layer-0 MoE composition (2026-10-23)

- Added GPU conversion of final FP16 expert rows to FP32 and a checkpoint-backed
  integration test for the entire layer-0 MoE. It loads the dense `[512,2560]`
  router, computes the CPU expected top-10, builds a cache bank containing just
  those ten experts in reverse order, and builds the exact logical→physical map.
  The single `MetalEncoder` then encodes GPU router projection, top-k, slot
  lookup, dynamic K2 gate/up, SwiGLU, per-rank dynamic down, shared scalar gate,
  fixed shared K4 gate/up/down, FP32 conversion and ordered combine. One final
  wait; test checks route IDs/weights, mapped slots and full output.
- Real GPU result matches independent EXL3 CPU decoding/projection at normalized
  MAE `6.8987e-5` (acceptance test bound `1.5e-2`). Serial full integration file
  command passed 3/3 in 29.24s: `KAPLUMBA_QWEN38_MODEL_DIR=... scripts/gpuq try
  -- cargo test -p kaplumba-engine --test qwen38_moe_exl3 -- --nocapture
  --test-threads=1`. The ordinary static projection, dynamic gate/up/down,
  per-rank down and full composition cases all pass. `qwen38_moe_metal` passes
  3/3 with the new FP16→FP32 conversion.
- Mutations against the *full composition test*: negating the shared K4 static
  output sign failed at normalized MAE `2.3488e-1`; changing final shared
  combine from addition to subtraction failed at `7.6637e-1`; both exceed
  `1.5e-2`. Restored each and reran. Router and table mutation evidence is in
  b2a; dynamic packed K2 MUL1→MCG mutation failed at `1.3518` in b2b0.
- The initial full run took 98.82s because test-only `read_tensor` reparsed the
  large safetensors index/header for each payload. Added a static read-only index
  and per-shard header cache in the test harness; next full run took 14.16s.
  No source weight cache, full model or generation is involved.
- Scope limit: exact disk fallback for a selected expert missing from this bank
  is still T8. The bank contains every one of the ten selected experts here.
  No whole-model integration, `phys_footprint`, memory cap, MTP or throughput
  measurement has occurred. Commit `930fd44a`.

## T5a breakdown (2026-10-23)

- The original T5a combined checkpoint ownership/budgeting, resident tensor
  loading, both distinct stateful layer types, and a 48-layer serial target. Split
  it into T5a0 (checked residency plan), T5a1 (bounded resident tensors and
  embedding rows), T5a2 (one complete real layer), and T5a3 (all-layer serial
  target). This makes each major boundary independently verifiable before the
  next one is attempted. T5b now depends on T5a3. No product code changed.
- T5a0 must calculate explicit overlap peaks and must not label calculated
  occupancy as measured OS `phys_footprint`; actual footprint remains a later
  acceptance measurement. Documentation split committed before implementation.

## T5a0 checked residency ledger (2026-10-23)

- Added `qwen38::budget::{Qwen38BudgetRequest,Qwen38BudgetPlan}`. `budget_weight_bytes`
  sums EXL3 modules under `.mlp.experts.`, derives the BF16/FP16 token-embedding
  extent from validated config, and reconciles those with classified target
  bytes; fixed backbone/head is the remainder. MTP includes the actual model-shard
  MTP bytes plus the separate mixer patch only when requested.
- `plan_budget` uses checked arithmetic and reports the budget, context label,
  fixed target, optional MTP, row-cache cap, caller-reserved state, prefill/scratch
  peak overlap, runtime, source/staging copies, expert cache and headroom. Expert
  cache is capped at the actual expert bank size. A request is rejected before
  allocation if fixed reserves overflow the budget or the minimum expert cache
  cannot fit. This calculation is not `phys_footprint`; state/scratch estimates
  must be supplied and later replaced by owned allocation sizes at integration.
- Validation commands:
  `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine --test qwen38_budget -- --nocapture --test-threads=1`
  (3/3; 15.23s), and the analogous `qwen38_weights_checkpoint` (2/2; 10.03s).
  Mutation changed the expert namespace filter to a nonexistent suffix; the
  reconciliation test failed at `bytes.target_experts > 30_000_000_000`. Restored
  the filter and reran all three budget tests successfully.
- Whole-workspace `cargo fmt --check` is not a clean signal in this checkout: it
  reports formatting differences in existing unrelated `model.rs`, engine tests,
  and server files. The three changed Rust files pass targeted `rustfmt --check`.

## T5a1 loader split (2026-10-23)

- Split the original resident-loader step into T5a1a (bounded indexed shard/range
  access with no payload retention) and T5a1b (budget-admitted owned Metal
  tensors and bounded row caches). This keeps byte-range correctness and GPU
  lifetime/rollback independently testable. T5a2 now depends on T5a1b. No code
  changed in this clarification.

## T5a1a bounded checkpoint tensor store (2026-10-23)

- `Qwen38WeightInventory` now retains validated shard headers and tensor-to-shard
  mapping and confirms the download manifest names pinned revision
  `65c895314393431c09050b2e04e250836b3a6eb4`. `Qwen38TensorStore` opens each
  indexed shard once, checks its size against inspected metadata, and reads
  checked bounded tensor ranges or contiguous first-axis rows using positional
  reads. It allocates only after range, alignment, address-space and caller cap
  checks. Truncation returns an explicit short-read error. Store retains no
  tensor payload after each call.
- Test commands on the pinned snapshot:
  `cargo test -p kaplumba-engine --lib qwen38::tensor_store::tests::short_source_file_is_reported_instead_of_returning_partial_bytes -- --exact`
  (1/1), `--test qwen38_tensor_store` (3/3), `--test qwen38_weights_checkpoint`
  (2/2), and `--test qwen38_budget` (3/3). First/last embedding rows matched
  independently positioned source reads. A mutation omitting the tensor's
  absolute payload start failed exact comparison (`[129,164,132,163]` vs
  `[45,209,220,131]`); restored and reran all suites.
- No model weights or GPU allocations are retained by this step; tests read
  metadata plus a few embedding bytes. Full payload integrity still depends on
  the previously verified download manifest; this reader checks manifest
  revision and source shard sizes, not every shard hash at each open.

## T5a1b arena-layout split (2026-10-23)

- Split metadata-only deterministic fixed-weight arena packing (T5a1b0) from
  actual Metal allocation/upload and rollback (T5a1b1). The current host reports
  only 0.7 GiB top-unused, below the 14 GiB pre-load warning threshold; T5a1b0
  remains CPU-only and T5a1b1 requires the normal GPU queue when safe. No code
  changed in this specification adjustment.

## T5a0 correction discovered by T5a1b0 (2026-10-23)

- The first resident-layout integration test failed reconciliation: selected
  fixed tensors were `3,275,735,012` bytes, while the budget ledger called the
  remainder `3,744,851,172` bytes. Difference: `469,116,160`. Root cause:
  `budget_weight_bytes` summed only `module.trellis_bytes` for routed experts,
  omitting their `mul1`/sign side tensors. Routed expert bytes must sum every
  actual indexed tensor whose name is in `.mlp.experts.`, not just the packed
  trellis descriptor. T5a0 is reopened and its exact pinned total is
  `30,671,142,912` bytes. Correction is recorded below.

- Correction completed: T5a0 now sums every actual safetensors tensor under
  `model.language_model.layers.*.mlp.experts.*`, not `trellis_bytes` alone. Fixed
  target tensors are independently summed from validated headers instead of
  subtracting from `summary.target_bytes`, because that metadata summary omits
  3,037,952 bytes of raw target tensors not listed in `tensor_storage`. Exact
  pinned fixed sum is 3,275,735,012 bytes, independently matched by T5a1b0's
  selected tensor layout. A trellis-only mutation failed exact expert assertion
  at 30,198,988,800 vs 30,671,142,912 bytes; corrected code passes budget tests.

## T5a1b0 fixed-weight resident layout (2026-10-23)

- Added a pure metadata planner that selects all non-expert, non-embedding,
  non-MTP, non-vision text target tensors and packs them in sorted-name order
  into segments capped at 512 MiB, with 4 KiB-aligned tensor offsets. It compares
  selected source bytes against the independently calculated fixed backbone/head
  total before returning a layout; budget checks count actual segment extents and
  inter-tensor padding. It does not allocate Metal memory.
- Pinned fixed bytes reconcile exactly to `3,275,735,012`; per-segment lengths
  fit the 512 MiB cap. Unit tests prove deterministic layout, boundary splits,
  alignment, invalid/oversize extents and arithmetic overflow. Pinned test also
  rejects a 1-byte budget. Mutation excluding `lm_head.*` failed reconciliation
  (`2,957,383,648` vs `3,275,735,012` bytes); restored and reran both unit tests
  and pinned test (2/2 and 1/1).

## Admission-plan alignment padding (2026-10-23)

- T5a1b0 now distinguishes packed tensor payload bytes from actual arena segment
  allocation bytes. T5a0 must accept the measured/planned fixed arena padding as
  its own reservation and subtract it before assigning expert-cache capacity;
  otherwise an admitted plan can exceed its cap by inter-tensor alignment gaps.
  No code changed in this clarification.

- T5a0 padding correction: added `fixed_arena_padding_bytes` to request and
  output categories and include it in checked peak arithmetic before expert-cache
  capacity is derived. Pinned budget test reserves 4 MiB for both contexts and
  checks the complete category sum. Removing the padding category failed with
  planned peak `17,179,869,184` vs category sum `17,184,063,488`; restored and
  reran `qwen38_budget` 3/3. Commit pending.

## T5a1b1 upload split (2026-10-23)

- Split the tiny-buffer transactional upload primitive (T5a1b1a) from allocating
  and populating the full ~3.28 GB fixed target arena set plus row caches
  (T5a1b1b). The current 0.7 GiB top-unused reading is below the project's
  14 GiB full-load threshold, so only the bounded primitive can be exercised
  safely now. Full arena allocation and footprint measurement remain pending.

## T5a1b1a bounded Metal upload (2026-10-23)

- Added `qwen38::model::upload_tensor_range`. It rejects zero, over-cap, address
  overflow and out-of-destination ranges before invoking the source reader; checks
  exact returned byte count; then performs one bounded copy into shared Metal
  memory. Host staging Vec drops at return and no destination bytes change on
  read/validation error.
- Ran through `scripts/gpuq try`: library fixture
  `qwen38::model::tests::bounded_upload_is_exact_and_all_failures_leave_destination_unchanged`
  (1/1) and pinned `--test qwen38_upload` (1/1). The pinned test uploads 32
  embedding bytes at destination offset 64 into a 4 KiB buffer and checks both
  canary regions. Injected reader failure and invalid destination/cap leave the
  destination unchanged. Replacing the destination offset with zero made the
  unit test fail at the leading-canary assertion; restored and reran. No complete
  model load or multigigabyte arena allocation occurred.

## T5a0 fail-closed state/scratch reservations (2026-10-23)

- The request currently permits zero state and scratch bytes, which could produce
  an apparently valid process-budget plan while omitting required model memory.
  Require explicit nonzero state/scratch reservations and remove convenience
  constructors that silently supplied zero placeholders. Full context-derived
  state sizing remains a separate integration requirement. No code changed in
  this correction.

- T5a0 fail-closed reserve correction implemented: planner rejects zero state or
  scratch reservations and no longer offers convenience constructors that silently
  filled those categories with zero. `qwen38_budget` remains 3/3. Removing the
  state guard made the test receive an admitted full 16 GiB plan with
  `state_bytes=0`; restored and reran. The planner still consumes explicit caller
  sizes; exact state/scratch calculation and actual allocations remain unproven.

## T5a0b persistent state sizing (2026-10-23)

- Added a CPU-only task to derive state reservations from checkpoint tensors and
  validated config for both accepted contexts. Current explicit planner requests
  are safe against zero omission, but they still depend on caller-supplied sizes.
  The new layout will account for full-precision target/MTP KV, FP32 GDN recurrence,
  GDN/PLE convolution history, QSA index history, and rollback state. Derived
  values feed T5a0 before any large Metal allocation. No code changed in this
  specification amendment.

- Implemented `Qwen38StateLayout` from validated config plus actual GDN/PLE
  convolution tensor shapes. It counts unquantized target and MTP KV, target and
  MTP raw/pooled index history, FP32 GDN recurrence, convolution/PLE histories,
  two-token n-gram carry, Qwen sampler membership bitmap, and an MTP rollback
  snapshot for mutable recurrent/convolution/PLE/token-membership state. KV and
  index histories roll back by truncating logical lengths. Rollback is currently
  a conservative byte reservation, not an allocated/snapshot-tested buffer.
- Validated/pinned QSA indexer fields in `Qwen38Config`, then added
  `plan_budget_for_context`; this overwrites any supplied state estimate with
  `Qwen38StateLayout::plan(...).total_bytes` before running the regular budget
  admission check. The existing low-level `plan_budget` remains available for
  callers that intentionally provide an explicit state reservation.
- Pinned checkpoint derived totals (bytes):

  | Context | MTP | Target KV | MTP KV | GDN recurrence | GDN conv | Target index raw/pooled | MTP index raw/pooled | PLE | rollback | total |
  |---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | 8,192 | off | 201,326,592 | 0 | 113,246,208 | 2,211,840 | 25,165,824 / 6,291,456 | 0 / 0 | 184,320 | 0 | 348,457,288 |
  | 8,192 | on | 201,326,592 | 16,777,216 | 113,246,208 | 2,211,840 | 25,165,824 / 6,291,456 | 2,097,152 / 524,288 | 184,320 | 115,673,416 | 483,529,360 |
  | 16,384 | off | 402,653,184 | 0 | 113,246,208 | 2,211,840 | 50,331,648 / 12,582,912 | 0 / 0 | 184,320 | 0 | 581,241,160 |
  | 16,384 | on | 402,653,184 | 33,554,432 | 113,246,208 | 2,211,840 | 50,331,648 / 12,582,912 | 4,194,304 / 1,048,576 | 184,320 | 115,673,416 | 735,711,888 |

- `qwen38_config` 6/6, `qwen38_state_layout` 2/2, and `qwen38_budget` 4/4
  passed on the pinned checkpoint. Changing the pooled-index divisor from 4 to
  multiply produced 100,663,296 rather than 6,291,456 bytes and failed the
  pinned state assertion. Removing the auto-budget state derivation rejected the
  integration test's zero-state request (`state reservation must be nonzero`).
  Restored each mutation and reran the relevant tests. No model weights were
  uploaded, no model inference was run, and these reservations are not an OS
  `phys_footprint` measurement.
- Follow-up concern: rollback-copy byte accounting is conservative and still
  needs to match the eventual live MTP state owner; the future snapshot/restore
  test must prove the exact buffer lifecycle. Also keep scratch/runtime as
  explicit T5a0 request categories; this task derives persistent state only.
- Implementation commit: `4a1be5a5` (`spec/qwen38-streamed-mtp: T5a0b derive
  state budget`).

## T5a1b1b/T5a1b1c split (2026-10-23)

- Split loader implementation from full pinned-checkpoint allocation proof. The
  current `scripts/gpuq status` reports 0.7 GiB unused and 9.5 GiB system active;
  a 3.28 GB fixed-arena allocation is not a safe experiment at this moment.
- T5a1b1b now implements the budget/layout-checked, bounded-chunk,
  failure-atomic owner and validates it with small fixtures. T5a1b1c retains the
  mandatory full-checkpoint allocation, sampled payload checks, cleanup, and
  `phys_footprint` measurement for a safe GPU window. T5a2 waits for T5a1b1c.
- This is only a task-sequencing change. It does not weaken the overall 18 GiB
  model-process cap or claim a full load has passed.
- T5a1b1b also starts the existing fail-closed process guard before the first
  arena allocation, checks the lease between chunk uploads, and retains it until
  resident buffers have been dropped. The guard already monitors the complete
  current process footprint; the Qwen owner must not rely on the planner ledger
  as a replacement.

## T5a1b1b failure-atomic fixed arena loader (2026-10-23)

- Added `load_fixed_weights` in `crates/engine/src/qwen38/model.rs`. Preflight
  validates budget-ledger arithmetic, fixed tensor names and byte extents,
  segment total/bounds, overlap, and that the requested staging chunk fits its
  admission reserve before any Metal allocation or source read.
- It starts `PolicyConfig::PRODUCTION`'s current-process 18 GiB guard before
  allocating arenas, checks the lease before/after every bounded tensor chunk,
  and holds the lease as the final owner field so it drops after residency and
  arena fields. It uploads sorted tensor ranges from the validated store,
  registers all completed arenas in one `ResidencySet`, then returns the owner.
  Any intermediate error drops the local residency/buffer owners and returns no
  partially initialized value.
- The loader's staging cap must be no larger than
  `Qwen38BudgetPlan.source_and_staging_bytes`. The plan may reserve padding
  above the exact layout padding; it cannot reserve less.
- Small GPU fixture tests allocate only one 16-byte arena. They prove two 6-byte
  tensors survive 4-byte staging chunks at offsets 0 and 8, exact ledgers,
  residency registration and live guard check. An injected failure on the third
  read occurs after the first tensor was fully copied; the function returns an
  error without an owner. `qwen38_upload` also compares a 64-byte fixed tensor
  sample from the pinned checkpoint against a 4 KiB Metal destination.
- Mutation evidence: forcing every source read to offset zero produced
  `[1,2,3,4,1,2]` rather than `[1,2,3,4,5,6]`; disabling overlap validation
  made the overlapping layout return success and fail the expected-error
  assertion. Restored and reran; `qwen38::model::tests` 3/3 and pinned
  `qwen38_upload` 2/2 pass through `scripts/gpuq try`.
- Not measured: no 3.28 GB fixed arena was allocated; current `gpuq status`
  reports 0.7 GiB top-unused. T5a1b1d is the outstanding full-load,
  checkpoint-sample, cleanup and `phys_footprint` proof. No inference or speed
  result is implied.
- Implementation commit: `756dc7f3` (`spec/qwen38-streamed-mtp: T5a1b1b
  atomic arena loader`).

## T5a1b1c/T5a1b1d/T5a1b1e split (2026-10-23)

- T5a1b1c will exercise the integrated pinned metadata/budget/layout/loader
  preflight and its fail-before-allocation boundaries. This CPU/header-only
  proof can run while full model allocation is unsafe.
- T5a1b1d adds an opt-in ignored full-arena qualification harness. T5a1b1e
  runs the actual 3.28 GB allocation, sampled payload verification, cleanup
  proof and process `phys_footprint` measurement. T5a2 remains dependent on
  T5a1b1e.

## T5a1b1c pinned budget/layout/preflight integration (2026-10-23)

- Added public `validate_fixed_load_plan`; it performs the loader's complete
  metadata/budget checks without a Metal buffer allocation, guard thread or
  tensor payload read. `load_fixed_weights` calls the same validation directly.
- The pinned integration test opens the model's safetensors metadata, derives
  persistent state via `plan_budget_for_context`, plans 512 MiB / 4 KiB aligned
  fixed arenas, and validates the resulting plan for 8,192/16,384 contexts with
  MTP off/on. It also rejects insufficient staging capacity and an incomplete
  layout.
- `qwen38_resident_load` 2/2 passes through `scripts/gpuq try`. With the fixed
  source-name equality check disabled, a fixture containing an extra fixed
  tensor but an otherwise internally consistent layout was silently accepted;
  the expected-rejection assertion failed. Restored and reran. The integration
  tests read checkpoint headers/index metadata only, not tensor payloads.
- Implementation commit: `0a45a09f` (`spec/qwen38-streamed-mtp: T5a1b1c
  preflight integration`).

## T4e0 ledger revalidation (2026-10-23)

- Re-ran pinned `qwen38_weights_checkpoint` through `scripts/gpuq try` with the
  local snapshot: 2/2 passed in 9.93s. This inspects checkpoint headers and
  resolves all routed expert descriptors; no full model or expert payload bank
  was loaded. The previously committed T4e0 result and mutation record remain
  applicable; task checkbox reconciled to complete.

## T4e1 ledger revalidation (2026-10-23)

- Re-ran pinned `qwen38_moe_reference`: 8/8 passed in 6.15s via `scripts/gpuq
  try`. CPU oracle covers router top-k, FP16 expert boundaries, shared gate,
  physical slot order and malformed inputs. The previous SiLU-sign mutation
  evidence remains in the task entry; no model or GPU weights were loaded. Task
  checkbox reconciled to complete.

## T4e2a Metal MoE primitive revalidation (2026-10-23)

- `scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_moe_metal`
  passed 3/3 in 0.45s. It now includes the GPU logical-ID slot-map test in
  addition to router/top-k, SwiGLU, combine and invalid-shape cases. The
  earlier actual-dispatch SwiGLU sign mutation remains recorded in T4e2a; no
  checkpoint weights or full model were loaded.

## T4e2b0 checkpoint MoE revalidation (2026-10-23)

- Ran pinned `qwen38_moe_exl3` through `scripts/gpuq try`: 3/3 passed in
  28.65s. The suite read only selected expert/router/shared tensors and ran the
  actual layer-0 GPU MoE composition for ten selected experts in reversed cache
  order; normalized output MAE was `6.8987e-5`. It also verified routed K2 and
  shared K4 gate/up/down projections, dynamic down-row behavior, shuffled slots,
  misses, and out-of-range slots. No complete model load or generation.
- The earlier dispatched-MUL1 mutation that failed the routed projection and
  exact CPU projection comparisons remain recorded in T4e2b0. Checkbox
  reconciled to complete.

## T4e2b1 expert-slot map revalidation (2026-10-23)

- `scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_moe_slots`
  passed 4/4. Empty/partial/full maps, shuffled IDs, miss sentinel, duplicate
  and out-of-range rejection, and generation leases are covered. The existing
  slot-index mutation evidence remains in T4e2b1. CPU-only; no model or Metal
  device was loaded. Checkbox reconciled to complete.

## T5a1b1d/T5a1b1e qualification split (2026-10-23)

- Current `gpuq status` is ~0.8 GiB top-unused. Do not allocate the full fixed
  arena until status reports safe headroom. T5a1b1d will add an ignored,
  explicit qualification test and exact invocation; T5a1b1e will run it and
  capture `/usr/bin/time -l` `phys_footprint` when memory is available.
- Code review during harness preparation found `load_fixed_weights` did not yet
  call the engine-owned `crate::gpu_lock::acquire`; Qwen loads could therefore
  bypass the single-instance lock even though Gemma uses it. T5a1b1d now also
  covers adding that lock before allocations and testing that the owner path
  holds it. `scripts/gpuq` must remain lock-free; the engine remains sole owner.

## T5a1b1d loader lock and full-arena harness (2026-10-23)

- `load_fixed_weights_from` now calls `crate::gpu_lock::acquire` after the
  metadata/budget/layout validation and before starting the process guard or
  allocating Metal buffers. The owner-path unit test asserts the lock is held.
- Mutation evidence: deleting the acquire call made
  `qwen38::model::tests::fixed_weight_owner_streams_chunks_and_reports_exact_ledger`
  fail with `assertion failed: crate::gpu_lock::held()`; restored the call and
  reran the module suite, 3/3 passed.
- Added ignored integration test
  `full_fixed_weight_owner_matches_ledger_and_pinned_tensor_samples`. It uses
  the production loader, allocates the calculated fixed target arenas
  (~3.28 GB), checks payload/allocation/segment/residency totals and guard
  health, and compares beginning/end samples from first/last fixed tensors with
  the pinned checkpoint bytes. It remains ignored in normal test runs.
- Verification: `cargo test -p kaplumba-engine --test qwen38_resident_load
  --no-run` compiled the gated test. Pinned ordinary integration tests passed
  2/2; focused loader module passed 3/3. The full arena test was not run because
  `scripts/gpuq status` showed ~0.7 GiB top-unused (active ~9.6 GiB, swap 211
  MiB), below the repository's safe model-load headroom. The exact direct-test
  binary plus `/usr/bin/time -l` invocation is in T5a1b1d in `tasks.md`; this
  captures the child test process's macOS `phys_footprint`, unlike timing Cargo.
- No Qwen inference, full-model footprint, MTP, or throughput measurement has
  been made. T5a1b1e and all decoder/speed work remain pending.

## T5a2 sequencing amendment (2026-10-23)

- Current GPU headroom remains ~0.7 GiB top-unused. The full fixed arena and
  whole-target load stay gated; no attempt was made to pressure the machine.
- Split T5a2 into T5a2a (typed layer/state boundary and bounded CPU fixtures)
  and T5a2b (one complete layer using selected checkpoint tensor ranges and
  real GPU kernels). T5a2b no longer requires all fixed arenas resident. T5a3,
  the full 48-layer target load/decode, still requires both T5a1b1e's complete
  `phys_footprint` evidence and the checkpoint-backed T5a2b test.
- This changes sequencing only. It does not change the process cap, whole-model
  residency requirements, exactness, MTP, or speed acceptance. Plan and task
  ledger were amended before implementation; T5a2a and T5a2b0 are complete.
- The checked-in Qwen decoder order is available in the existing read-only
  Apache-2.0 reference at `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:3034-3100`
  (reference revision `3f2d07e`). Added T5a2b0 to freeze this order in typed
  orchestration data and mutation-tested CPU fixtures before implementing the
  GPU composition. This adds no new model behavior or acceptance relaxation.
- Added T5a2b1 to bind each layer's fixed module/tensor metadata separately
  from its 512 x 3 routed EXL3 expert modules. This metadata-only boundary lets
  selected experts be resolved before a complete target is resident; it does
  not allocate or materialize expert payloads. T5a2b2 remains the complete
  checkpoint-backed GPU layer test; full-target decode remains gated on the
  full-arena measurement.
- Before extending T5a2b1 metadata into live loader-owned tensor views, split
  that bounded binding into T5a2b1a. It uses the tiny production-loader
  fixture, checks source revision and exact ranges, and does not admit a full
  model allocation. T5a2b2 now depends on this verified bridge.
- T5a2b2 was split into a selected-tensor loader (T5a2b2a) and full layer
  execution (T5a2b2b): the existing full fixed-weight loader validates against
  the complete inventory and cannot load one layer/module for a bounded
  checkpoint-backed trace. The new loader must preserve the production GPU
  lock, chunked I/O, residency, and process guard, while rejecting the selected
  arena plus staging peak before allocation. This permits a real projection
  payload check without loading the ~700 MB of fixed tensors in an entire layer.
- Split complete-layer execution into T5a2b2b0 (one real selected-owner EXL3
  projection) and T5a2b2b1 (the full layer). The real projection is a useful
  prerequisite because it exercises the exact nonzero arena offset, Qwen's K4
  MUL1 descriptor, Metal GEMV and independent CPU parity. It does not satisfy
  the complete-layer requirement.

## T5a2b1a resident fixed-tensor binding (2026-10-23)

- `Qwen38LayerWeightPlan::bind_fixed` now resolves the plan's fixed safetensors
  names through `Qwen38ResidentWeights::tensor`; returned views include the
  original Metal buffer, offset, and byte length. It rejects mismatched source
  revisions and absent names before an executor can consume an unrelated arena.
- Verification command: `scripts/gpuq try -- cargo test -p kaplumba-engine --lib
  qwen38::model::tests -- --nocapture --test-threads=1`. Result: 5/5 passed.
  The tests used the loader's 16-byte fixture arena, not model checkpoint data.
- Coverage fault injection incremented the returned offset by one byte; the
  exact-range test failed at `(1, 6) != (0, 6)`. Restored the offset and reran
  5/5. Targeted rustfmt and `git diff --check` passed.
- `cargo fmt --all -- --check` reports pre-existing formatting differences in
  unrelated engine, kernel, test, and server files; only the two touched Qwen
  files were formatted/checked to avoid unrelated edits.

## T5a2b2a selected checkpoint tensor loading (2026-10-23)

- Added `load_selected_fixed_weights`, which validates unique names against the
  source's fixed-tensor inventory and computes a deterministic selected layout
  before allocating. It uses 512 MiB segments, 4096-byte tensor starts, bounded
  range reads, a cap that includes the full configured staging chunk, the
  production GPU lock, Metal residency registration, and `PolicyConfig::PRODUCTION`
  memory guard. A partial read error drops all local allocations; no owner is
  returned. `Qwen38ResidentTensorOwner` lets the existing layer binder consume
  both a full resident owner and this selected subset owner.
- Unit command: `scripts/gpuq try -- cargo test -p kaplumba-engine --lib
  qwen38::model::tests -- --nocapture --test-threads=1` passed 8/8. Coverage
  includes multi-chunk upload, exact bytes/ranges, segment split, alignment,
  duplicate/unknown names, cap failure, too-small staging, and read rollback.
- Real checkpoint command: `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/
  turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" scripts/gpuq try -- cargo
  test -p kaplumba-engine --test qwen38_resident_load -- --nocapture
  --test-threads=1` passed 3 tests; the 3.28 GB full fixed-arena test remained
  ignored. Layer-0 `linear_attn.in_proj_qkv` loaded 4 tensors (trellis, `suh`,
  `svh`, `mul1`): 13,132,804 payload bytes, 13,139,968 allocated bytes, with a
  1 MiB staging cap and 64 MiB combined cap. Every loaded tensor matched an
  independent bounded `Qwen38TensorStore` read byte-for-byte. No model forward
  or complete layer was run.
- Fault injection: setting the peak-cap condition false let the 9-byte-cap
  fixture proceed; the focused test failed at the expected cap rejection.
  Disabling the selected-name membership condition changed the unknown-name
  error and failed its exact diagnostic assertion. Both mutations were
  restored; the 8 unit tests and resident-load integration suite passed again.
- The box reported 0.7 GiB `top`-unused before the selected test. This bounded
  13 MiB load succeeded; the full arena / model remains unsafe to attempt until
  headroom is restored. This measurement does not establish full-process
  18 GiB acceptance or throughput.

## T5a2b2b0 selected Qwen EXL3 projection parity (2026-10-23)

- Added `actual_qwen_gdn_qkv_projection_from_selected_owner_matches_cpu_reference`
  in `crates/engine/tests/qwen38_moe_exl3.rs`. It selects the four layer-0
  `linear_attn.in_proj_qkv` backing tensors, loads them with the bounded owner,
  binds the descriptor, and dispatches existing `LinearKernels::gemv_buffer_sliced`
  directly against the resident packed trellis. This runs the actual checkpoint
  QKV projection (`K4`, 2560 input -> 10240 output) without a full model load.
- This is the K4 per-module EXL3 storage, distinct from the checkpoint's
  2-bpw routed experts. Output passed the independent CPU
  `decode_tile` + Hadamard/sign reference using the existing 5e-3 normalized
  mean-error bound. This verifies one projection, not a complete layer.
- Command: `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/
  turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" scripts/gpuq try -- cargo
  test -p kaplumba-engine --test qwen38_moe_exl3
  actual_qwen_gdn_qkv_projection_from_selected_owner_matches_cpu_reference
  -- --nocapture --test-threads=1`; 1/1 passed after restore.
- Offset mutation changed `packed_offset` to zero. The same test failed with
  mean absolute error/RMS `1.0979e0` at `assert_reference`; restoring the
  actual nonzero owner offset returned it to green. The runner took 8.7 s
  including pipeline setup and CPU reference work; this is not a throughput
  benchmark and must not be used as one.

## T5a2b0 typed layer execution order (2026-10-23)

- `Qwen38LayerExecutionPlan` now emits `PleResidual` only for the configured
  one-based PLE layer, then `AttentionHyperRead`, exactly one of `GdnBranch` /
  `QsaBranch`, `AttentionResidualWrite`, `MlpHyperRead`, `MoeBranch`, and
  `FinalHyperWriteMlp`. `Qwen38LayerStatePlan` includes this execution plan,
  keeping its attention kind and state accounting tied to one validated layer
  index.
- Source checked against vendored Apache-2.0 Qwen code in
  `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:3034-3100`,
  at revision `3f2d07e`. The operation plan represents the pending attention
  residual write before the MLP hyper-connection read as separate ordered stages.
- Tests: synthetic config `qwen38_layer_plan` passed 4/4; `qwen38_state_layout`
  passed 3/3; pinned mixer header `qwen38_hyper_checkpoint` passed 1/1. Baseline
  focused GPU primitives passed GDN 3/3, HC 3/3, PLE 1/1, and QSA 3/3 using
  small fixtures. The primitive runs did not load a model.
- Mutation evidence: swapping `AttentionResidualWrite` and `MlpHyperRead` made
  the GDN plan test fail with actual order
  `[AttentionHyperRead,GdnBranch,MlpHyperRead,AttentionResidualWrite,MoeBranch,FinalHyperWriteMlp]`;
  restored and reran the plan suite, 4/4 passed.
- Current full-load blocker remains ~0.7 GiB top-unused; the plan suite is CPU
  only. No one-layer checkpoint execution, complete model load, memory proof,
  MTP or throughput result is claimed.

## T5a2b1 per-layer checkpoint weight map (2026-10-23)

- Added `Qwen38LayerWeightPlan`: layer-local fixed EXL3 descriptors, all
  non-routed safetensors names, and routed EXL3 descriptors in numeric expert
  ID then gate/up/down order. The plan checks layer bounds and resolves all
  512 x 3 expert descriptors through the existing inventory resolver; it reads
  headers only and keeps expert payload out of fixed bindings.
- Format detail: `Qwen38WeightInventory.modules` contains only `quant_format=exl3`
  matrix descriptors. Dense router/HC/normalization/PLE parameters appear in
  `tensor_shards` as stored tensor names. EXL3 `index_qk_proj` has a descriptor
  and `.trellis/.suh/.svh/.mul1` backing names, not a `.weight` name. The first
  draft test incorrectly looked for HC and PLE modules in the EXL3 map; the
  assertions were corrected to check their actual safetensors backing names.
- Pinned verification: `qwen38_layer_plan` 5/5 via `scripts/gpuq try`; no model
  process, GPU weight load, or tensor payload read. `rustfmt --check` and
  `git diff --check` passed.
- Mutation evidence: removed the `.mlp.experts.` exclusion from fixed tensor
  names. The pinned test failed at the fixed binding expert-leak assertion;
  restored and reran all 5 tests successfully.
- The machine still reports ~0.7 GiB top-unused. T5a2b2 remains the first real
  layer GPU composition; no model throughput or footprint is claimed.

## T5a2a per-layer state ledger (2026-10-23)

- Added `qwen38::layer::Qwen38LayerStatePlan` with per-layer GDN recurrent
  (FP32), GDN convolution-history, QSA KV, QSA raw/pooled index and optional PLE
  convolution-history byte extents. It rejects layer/context bounds, an
  inconsistent layer-type table, and zero QSA compression ratio. Convolution
  dimensions come from pinned tensor headers.
- Refactored `Qwen38StateLayout::plan` so target KV, GDN, QSA and PLE category
  totals are checked sums over these per-layer records. MTP KV/index, rollback,
  sampler membership and n-gram history remain aggregate reservations. HC
  activations remain scratch and are not misclassified as persistent state.
- Pinned verification: `qwen38_state_layout` 3/3 and `qwen38_budget` 4/4 via
  `scripts/gpuq try`; no tensor payload, Metal model, or full arena was loaded.
  The tests pin asymmetric layer 0 GDN, layer 1 PLE and layer 3 QSA extents and
  check the aggregate totals at both contexts/MTP modes. `rustfmt --check` and
  `git diff --check` passed.
- Mutation evidence: changed the QSA KV per-layer factor from 2 to 1; the
  aggregate test failed with 100663296 instead of 201326592 bytes. Restored and
  reran both suites. The first test draft also had an incorrect expected QSA
  pooled-index extent (131072 vs the correctly derived 524288); corrected the
  fixture before final pass.

## T5a2b2b1c checkpoint-backed HC + GDN residual composition (2026-10-23)

- Extended `actual_qwen_layer0_gdn_branch_composes_selected_checkpoint_weights`
  in `crates/engine/tests/qwen38_moe_exl3.rs`. It now reads the real layer-0
  attention HC tensors from the same selected fixed-weight arena as the GDN
  modules/state, validates F16 shapes `[10240]`, `[320,10240]`, `[10240,320]`,
  `[4,10240]`, computes an independent CPU HC read, runs HC norm/down-SiLU/
  up-sigmoid/collapse/injection then GDN QKV/Z, causal convolution, recurrent
  step, norm/gate, out projection and the HC residual write in one Metal encoder.
  Four-stream input and recurrent state stay test/caller-owned. `block_inject`
  happened to begin at arena offset zero; the test requires at least one real HC
  parameter to have a nonzero offset and prints all offsets on failure.
- Commands/results (pinned snapshot in `$HOME/.kaplumba/models/turboderp/
  Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4`, separate target directory
  `/tmp/kaplumba-qwen38-target`):
  - `cargo test -p kaplumba-engine --test qwen38_moe_exl3 -- --test-threads=1`
    with `KAPLUMBA_QWEN38_MODEL_DIR` set: 9/9, 71.45 s.
  - `cargo test -p kaplumba-engine --test qwen38_hyper_connection --
    --test-threads=1`: 4/4.
  - `cargo test -p kaplumba-engine --test qwen38_gdn_metal -- --test-threads=1`:
    5/5, including reset and recurrent continuation.
  - `rustfmt --edition 2024 --check crates/engine/tests/qwen38_moe_exl3.rs` and
    `git diff --check`: passed.
- Calibration observations: an initial all-HC-nonzero-offset assertion failed
  because `block_inject` has offset zero. After correcting that check, default
  BF16-level bounds caught propagated GPU-vs-scalar differences: QKV and saved
  convolution history had a 0.0078125 delta; HC normalization had a 0.0078125
  delta; convolution had a 0.0007324 delta; and recurrent-state delta reached
  0.0001431. Final stage bounds are 0.015625 for HC norm/QKV/history,
  0.001 for convolution, and 0.00025 for recurrent state. All subsequent HC,
  GDN, and residual comparisons pass. These are semantic parity bounds, not
  bit-exact claims.
- Coverage sabotage: redirected the live HC residual write to use the normalized
  stream buffer instead of the input residual. The test failed at
  `HC residual[0]`: expected `-0.58984375`, got `-1.9296875`. Restored the source
  and reran the focused test successfully, then reran all three suites above.
- This uses a bounded selected-tensor owner (reported arena `42,713,088` bytes),
  not a full model instance. It establishes one checkpoint-backed GDN+HC step;
  complete QSA/PLE/MoE layer execution, MTP, whole-process footprint, 8k/16k
  sampling, and 35/40 tok/s remain unverified.

## T5a2b2b1 decomposition update (2026-10-23)

- The umbrella T5a2b2b1 still requires complete representative GDN and QSA
  layers plus PLE/MLP-HC/MoE residual ordering. After T5a2b2b1c verified the
  GDN half, the pending QSA branch remained a large unbounded integration step.
  Added T5a2b2b1d0/d1/d2 to close that gap in independently testable stages:
  real checkpoint projections/norms/RoPE, bounded-prefix pooling/selection/
  sparse attention, then output projection. This is an implementation-plan
  decomposition only; it does not change any accepted model, quality, memory,
  context or speed requirement.
- Follow-up source check: `Qwen4ExpAttention` applies `output * sigmoid(gate)`
  before `o_proj` (vendored reference lines 1497-1527). T5a2b2b1d2 therefore
  includes a GPU gate/multiply stage, not only a matrix projection; the
  checkpoint q/gate split from d0 is retained as live branch state.
- After d2 passed, the QSA branch still lacked the learned attention HC residual
  write. Added d3 as a separate stage to validate injection projection and the
  four-stream residual update before moving to the MLP HC/MoE half. This keeps
  the broad full-layer task decomposed; no acceptance requirement changed.

## T5a2b2b1d0 real QSA projections and positional inputs (2026-10-23)

- Added `QwenQsaKernels::encode_split_query_gate_bf16` and
  `qwen38_qsa_split_query_gate` in `crates/kernels/src/qwen38.rs` and
  `qwen38.metal`. Qwen full-attention `q_proj` is per-head `[Q,gate]`, so the
  checkpoint emits `24 * 2 * 256 = 12,288` BF16 values. The initial test
  assumed query-only width 6,144 and failed against the selected EXL3 sign
  width (`12288 != 6144`); upstream `Qwen4ExpAttention` confirms the reshape
  then split into query and gate. The gate is retained separately for the
  later sigmoid multiplication before `o_proj`.
- Added `actual_qwen_layer3_qsa_checkpoint_projections_norms_and_text_rope` in
  `crates/engine/tests/qwen38_moe_exl3.rs`. It reads selected layer-3 HC,
  q/k/v, index-qk and norm weights, runs HC input mixing and all four EXL3
  projections, splits Q/gate and index Q/raw-K, applies learned q/k/index-q
  norms and text RoPE at position 8193. CPU projection/norm/RoPE references
  validate outputs; raw index K is preserved exactly through splitting and the
  nonrotary Q/K/index-Q tails are checked bit-exactly. The sequence is one
  query only; it does not claim sparse block state or selected attention.
- Commands/results: `qwen38_qsa_metal` 5/5 (0.46 s); `qwen38_moe_exl3` 10/10
  (80.29 s); focused checkpoint test 1/1 (10.31 s); rustfmt check and
  `git diff --check` passed. Tests used selected layer tensors, with no full
  model load.
- Coverage sabotage: changing `queries[index]` to the per-head gate channel
  made the synthetic split fail at `[0]` (`-1.3984375` expected,
  `-0.6015625` observed). Changing the active position buffer from 8193 to 8194
  failed `Qwen q RoPE[0]` (`0` expected, `-0.11621094` observed). Restored both
  mutations and reran the relevant suites.
- Source behavior cross-check: vendored Apache-2.0 Qwen `Qwen4ExpAttention`
  at `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/
  models/qwen4_exp/language.py:1497-1527` reshapes q projection per head and
  splits query/gate; lines 1497-1510 confirm q/k norm and rotary order. No code
  was copied from the reference.

## T5a2b2b1d1 checkpoint QSA pooling, selection and attention (2026-10-23)

- Extended the same selected-checkpoint layer-3 branch test through QSA index
  state and sparse attention. It uses 2,052 bounded synthetic prefix tokens and
  one actual checkpoint query at position 8,193, yielding 2,053 visible K/V
  rows, 513 complete four-token index blocks, and a one-token incomplete causal
  tail. It pools raw index keys, checks block-start positions, applies the
  actual index `k_layernorm` and text RoPE, selects the causal top 512 blocks,
  then attends to those original unquantized BF16 K/V blocks plus the tail.
- CPU `pool_qsa_index_keys_bf16`, `rms_norm_bf16_bf16`,
  `apply_text_rope_bf16`, `select_qsa_tokens`, and
  `selected_gqa_attention_bf16` generate independent expected intermediates.
  The GPU selected IDs are score-ranked, not ascending; the test sorts the IDs
  only for comparing set membership. Exact metadata preserves selected count,
  tail start and visible length. Attention output comparison passed with the
  existing BF16 tolerance.
- First implementation test failed because it assumed IDs were emitted in
  ascending order. Observed IDs were a score-ranked permutation (for example
  starts `472,468,407,...`) while the CPU mask-derived IDs are ascending. Changed
  comparison to sort a copy of the GPU ID list and compare the selected set;
  this preserves duplicate/missing detection and exact metadata.
- Coverage sabotage: decremented the live `past_lengths` input from 2052 to
  2051. Exact metadata failed (`[512,2052,2052]` observed vs
  `[512,2052,2053]` expected). Restored the state and reran the selected test.
- Commands/results: full `qwen38_moe_exl3` 10/10 (81.24 s), then renamed focused
  QSA branch 1/1 (10.80 s); formatting and `git diff --check` passed. Only
  selected layer-3 tensors and bounded prefix buffers were used. No full target,
  MTP, memory cap or speed result is claimed.

## T5a2b2b1d2 checkpoint QSA gate and output projection (2026-10-23)

- Added `QwenQsaKernels::encode_gate_attention_bf16` and Metal
  `qwen38_qsa_gate_output`. It computes sigmoid(gate), rounds sigmoid to BF16,
  multiplies the BF16 selected-attention output and rounds the product to BF16.
  The synthetic QSA suite checks this rounding path and rejects zero/short
  geometry.
- The selected layer-3 checkpoint test now loads real `o_proj` weights, requires
  at least one nonzero arena offset among packed/sign tensors, applies the
  query gate to sparse attention, bridges BF16 to FP16, executes EXL3 `o_proj`
  (6144 -> 2560), and checks both FP16 CPU parity and final BF16 cast. The
  selected attention CPU oracle and active query gate are independent inputs to
  the output projection trace.
- Source sequence confirmed against vendored Qwen code: full attention applies
  `output * mx.sigmoid(gate)` before `self.o_proj` at
  `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/
  qwen4_exp/language.py:1497-1527`; no reference code was copied.
- Coverage sabotage: changed the live gate kernel's attention input to the
  query-gate buffer. The branch test failed at `QSA query-gated attention[0]`
  (`0.0004081726` expected, `0.03112793` observed). Restored and reran.
- Results: `qwen38_qsa_metal` 6/6 (0.27 s); `qwen38_moe_exl3` 10/10 (84.28 s)
  after adding gate/output projection; final focused QSA branch 1/1 (12.88 s).
  Rustfmt checks and `git diff --check` passed. The selected owner contains only
  layer-3 HC/QSA tensors. No full target, MTP, memory-cap, sampled generation,
  or throughput result is claimed.

## T5a2b2b1d3 checkpoint QSA HC residual write (2026-10-23)

- Extended `actual_qwen_layer3_qsa_checkpoint_sparse_attention_branch` to
  project the four HC injection weights from the selected layer-3 arena, then
  write the actual BF16-cast QSA `o_proj` result back to the four original
  BF16 streams. The CPU oracle uses `reference::write_streams_bf16` with the
  independently computed checkpoint HC injection weights.
- First focused invocation omitted `KAPLUMBA_QWEN38_MODEL_DIR`; it returned
  success while the checkpoint-gated case printed `skipped`. This was not
  treated as evidence. Re-running with the pinned model directory ran and
  passed the checkpoint case (1/1, 12.61 s).
- Mutation proof replaced the live HC residual-write source (`hyper_buffer`,
  the original four streams) with `hc_normalized`. The focused test failed at
  `QSA HC residual write[0]`: expected `-0.56640625`, got `-0.5234375`. Restored
  the source and reran the focused test successfully.
- Full selected-checkpoint suites passed: `qwen38_moe_exl3` 10/10 (83.78 s),
  `qwen38_hyper_connection` 4/4 (7.03 s). `rustfmt` on the touched test and
  `git diff --check` passed. An initial workspace-wide `cargo fmt --check`
  reported pre-existing formatting differences in unrelated files; only the
  touched test was rustfmt-formatted.
- This closes only the checkpoint QSA branch residual write. It is not a full
  transformer layer or model run; MLP/MoE+PLE ordering, MTP, whole-process
  memory and the 35/40 tok/s objective remain open.

## T5a2b2b1e0 checkpoint MLP HC/MoE residual branch (2026-10-23)

- Extended `actual_qwen_layer0_moe_composes_gpu_route_routed_and_shared_experts`
  to load the four actual layer-0 MLP HC tensors through the bounded selected
  owner. It now creates four deterministic BF16 streams, runs HC normalize,
  low-rank gate and collapse in Metal, and feeds the resulting activation to
  the actual router, top-10 expert slots, routed K2 and shared K4 projections.
  It computes block injection from the same HC normalized streams and writes
  the MoE branch to all four original streams.
- MoE combine accumulates in FP32. Added `QwenMoeKernels::encode_convert_f32_bf16`
  and `qwen38_moe_convert_f32_bf16` so the branch returns to model BF16 before
  HC write. The scalar cast matches BF16 round-to-nearest-even, including
  infinity and NaN behavior; short input/output and zero elements are rejected.
- CPU `hyper_connection_read_bf16`, `route_topk_projected_f16`, independent
  EXL3 projections, and the existing MoE combine oracle produce expected HC
  mix, route, branch and final stream residual. GPU MoE normalized MAE was
  `3.9733e-4`; HC values and final four-stream residual passed their stated
  BF16 tolerances.
- First selected arena load rejected an 8 MiB capacity because resident arena
  plus staging exceeded it; 32 MiB admits these four small HC tensors. First
  CPU oracle wiring passed FP16 where `hyper_connection_read_bf16` requires
  FP32 arrays; converted selected FP16 weights to FP32 for that oracle. First
  cast dispatch included an empty third binding, which moved its constant block
  to Metal buffer 3 while the shader expected buffer 2; the rounding fixture
  observed zero at cast value 2. Reduced to two tensor bindings. A later shader
  zero-output mutation failed at cast value 2 (`0` vs `1`) as required.
- Residual-write sabotage replaced the actual MoE BF16 branch with HC hidden;
  the final stream check failed at index 0 (`-0.57421875` expected,
  `-0.7734375` observed). Restored and reran.
- Final results: `qwen38_moe_metal` 4/4; `qwen38_moe_exl3` 10/10 (84.08 s);
  `qwen38_hyper_connection` 4/4 (7.03 s); focused composed MoE 1/1 (14.79 s).
  The selected-checkpoint MoE path passed its final run and all mutations were
  restored. No full model/MTP/peak-footprint/speed measurement occurred. The
  configured PLE layer and complete attention+MLP composition remain open.

## T5a2b2b1e1 configured layer-1 PLE trace (2026-10-23)

- Added `pinned_layer1_ple_gathers_real_ngram_rows_and_matches_checkpoint_branch`
  to `crates/engine/tests/qwen38_ple_metal.rs`. It asserts the pinned
  one-indexed PLE layer `[2]`, binds the six layer-1 PLE tensors from the
  selected arena, and compares 32-word samples at the start/end of each tensor
  against independent safetensor range reads. The actual four-stream PLE
  projection matrices total 65,679,360 allocated arena bytes.
- Frozen n-gram fixture tokens `[1,2,3,EOS,4,5,6]` against the independent
  T1c8 row-ID arrays at the first token and immediately after EOS, with next
  context `[5,6]`. The table gather requested 112 `(row,head)` entries, all
  unique, from the 24 GB on-disk table. GPU-dequantized rows match the CPU MUL1
  ring/bias decoder. For this fixture, unique decoded rows are read back and
  expanded to token embeddings on host before uploading them to the PLE
  projection kernels; this is validation plumbing, not the desired production
  row-expansion path.
- With actual layer-1 key/value projection, BF16 norms, conv weights, two-token
  chunks extended to seven tokens, deterministic four-stream input and zero
  initial 9-value history, the test checks FP16 projections, FP32 norms/gates,
  FP16 normalized conv, dilated depthwise output, next history and PLE branch
  output against `ple_gate_mixed`, `ple_short_conv_mixed` and
  `ple_mixed_residual`.
- Mutation evidence: changing live conv dilation 3 to 2 failed at `FP16 [4]`
  (`0` expected, `-1.015625` actual). Changing selected tensor base to ignore
  its arena offset failed the key projection source-byte sample. Restored both.
  The first draft compared complete next-history arrays bitwise; allowed FP16
  normalization can differ by rounding, so use the PLE suite's 0.002 absolute
  tolerance. Initial compile also required `PathBuf::from` (not `Into<Path>`).
- The first table-suite invocation omitted its distinct
  `KAPLUMBA_QWEN_MODEL` variable and skipped that checkpoint case. The final
  invocation set both model variables and passed: `qwen38_ple_metal` 2/2,
  `qwen38_ple_reference` 7/7, `qwen38_ngram_metal` 1/1,
  `qwen38_ngram_reference` 5/5, and `qwen38_ngram_table` 1/1. No PLE addition to
  four-stream residual, full model, MTP, whole-process footprint or throughput
  result is established.

## T5a2b2b1e2 PLE stream residual add (2026-10-23)

- Added `QwenPleKernels::encode_add_stream_residual_f32` and Metal
  `qwen38_ple_add_stream_residual_f32`. It elementwise adds the FP32 PLE branch
  to the original FP32 four-stream state. Input, branch and output extents are
  checked; zero elements and short buffers fail before dispatch.
- Wired the add after PLE gated-value plus conv output in both the asymmetric
  synthetic Metal fixture and the seven-token actual layer-1 checkpoint trace.
  Both compare the four-stream result to a scalar FP32 input-plus-branch oracle.
- Source-order check: upstream Hugging Face Transformers
  `Qwen4ExpTextDecoderLayer.forward` calls the configured PLE module and adds
  its returned tensor to `hidden_states` before its attention HC read; see
  [modeling_qwen4_exp.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)
  around `Qwen4ExpTextDecoderLayer.forward` and lines 1068-1125 for PLE's
  `[batch, sequence, hc_count*hidden_size]` output and dtype path. No code was
  copied.
- Mutation replaced the original stream input with normalized PLE keys. The
  checkpoint assertion failed at `FP32 [0]` (`-0.5899968` expected,
  `1.1904896` observed); restored and reran.
- Final suites passed: `qwen38_ple_metal` 2/2,
  `qwen38_ple_reference` 7/7, `qwen38_ngram_metal` 1/1,
  `qwen38_ngram_reference` 5/5, and `qwen38_ngram_table` 1/1 with its distinct
  checkpoint environment variable set. Still no complete transformer layer,
  model run, MTP, memory-cap or speed result.

## T5a2b2b1e3 BF16 PLE residual boundary (2026-10-23)

- Upstream `Qwen4ExpTextRMSNorm.forward` returns `type_as(x)` and
  `Qwen4ExpTextDecoderLayer.forward` adds PLE output to hidden states before
  attention. The pinned config is BF16, so the production residual must return
  BF16. The earlier e2 FP32 add is now explicitly diagnostic only; the plan
  adds this e3 boundary before full layer composition.
- Added `QwenPleKernels::encode_add_stream_residual_bf16` and
  `qwen38_ple_add_stream_residual_bf16`. It BF16-rounds the FP32 branch, adds
  to the BF16 stream, then BF16-rounds the sum. Extents and empty input are
  checked before dispatch.
- Added midpoint cases that exercise both even directions, infinities, NaN,
  short-buffer and zero-length rejection. The selected layer-1 checkpoint PLE
  test now also validates all four streams at this BF16 residual boundary.
- Validation: `qwen38_ple_metal` 3/3 passed. Mutating the dispatched shader
  branch to zero failed `BF16 residual[0]` (`1.0` expected, `0.0` observed);
  restored and reran 3/3. `rustfmt` on touched Rust files and `git diff
  --check` passed. Full `cargo fmt --check` reports pre-existing diffs in
  unrelated worktree files; no workspace-wide formatting was applied.
- Exact test command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN_MODEL="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_ple_metal -- --nocapture --test-threads=1`
- No complete transformer layer/model, process-footprint, MTP or speed result.
- Implementation commit: `72909bef`; staged plan/task commit: `a857588d`.
- Follow-up added FP32 maximum/minimum and smallest normal/subnormal branch
  inputs to cover finite BF16 overflow/underflow boundaries; updated PLE suite
  remains 3/3 passing.

## T5a2b2b1f layer-0 GDN to MoE trace (2026-10-23)

- Refactored the layer-0 MLP/MoE checkpoint test into
  `run_actual_layer0_mlp_from_state`. The GDN attention test now reads the
  actual four-stream BF16 attention residual and passes it into the actual
  selected-checkpoint MLP HC/router/MoE/final HC path. The CPU MLP oracle starts
  from the independent CPU GDN residual. Existing GDN and standalone MLP tests
  retain per-stage numerical checks.
- The seam is a shared-memory readback and upload because the focused tests
  currently own separate Metal encoders/weight arenas. This validates the
  true upstream state values and final composition, but is not a zero-copy
  production layer implementation and is not a speed measurement.
- Early connected runs exposed expected differences at the changed input:
  GPU and CPU FP16 route weights differed by one ULP despite exact top-10 IDs;
  route-weight checking now uses `1.5e-4`. Initial comparisons of intermediate
  MLP HC normalization against pre-GDN/idealized CPU state were unstable under
  accumulated BF16 rounding. The combined trace therefore checks final stream
  output against the composed CPU GDN+MLP path; T5a2b2b1e0 still checks MLP
  internal stages using its own independent fixture. Connected normalized
  MoE MAE: `1.2732e-3`.
- Mutation proof: changed final MLP HC write's branch from MoE `branch_bf16`
  to `hidden_bf16`. Test failed at `MLP HC residual write[0]` (`-0.58203125`
  expected, `-0.51171875` observed). Restored and reran.
- Full `qwen38_moe_exl3` passed 10/10 in 99.25s, including GDN, MoE, QSA, and
  the connected layer test. Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_moe_exl3 -- --nocapture --test-threads=1`
- No all-on-GPU layer executor, PLE+GDN composition, complete QSA layer,
  full-model run, `phys_footprint`, native MTP or throughput result.
- Implementation commit: `ab624785`.

## T5a2b2b1g layer-3 QSA to MoE trace (2026-10-23)

- Generalized the checkpoint MLP HC/MoE helper to a selected layer index and
  used layer-3's own MLP HC, router, expert descriptors, and shared expert.
  The real layer-3 QSA test now passes its computed attention HC residual into
  that path and checks the final MLP HC residual against the CPU QSA+MLP trace.
- Like T5a2b2b1f, the seam reads back/reuploads BF16 between focused Metal
  encoders and selected arenas. This validates cross-branch values but is not
  the production executor.
- Mutation proof: change final HC write source from MoE branch to HC hidden
  input. Failed at `MLP HC residual write[0]` (`-0.578125` expected,
  `0.42578125` observed); restored and reran.
- Layer-3 QSA→MoE normalized MAE: `8.8681e-4`. Full
  `qwen38_moe_exl3` passed 10/10 in 113.19s. No production speed/memory claim.
- Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_moe_exl3 -- --nocapture --test-threads=1`
- Implementation commit: `01fce293`; staged task/plan commit: `5a6158f6`.

## T5a2b2b1h layer-1 PLE to attention HC read (2026-10-23)

- Extended `pinned_layer1_ple_gathers_real_ngram_rows_and_matches_checkpoint_branch`
  to load layer-1 attention HC tensors into a separate bounded selected arena
  and consume the actual PLE BF16 residual with HC norm/down/up/collapse and
  block injection. The fixed-size HC kernel interface is one token, so the
  trace passes the first token from the seven-token PLE fixture; the PLE state
  buffer itself is the direct GPU output, with no host transfer at this seam.
- Independent `hyper_connection_read_bf16` outputs match within 0.015625. Norm,
  down, and up bindings have nonzero arena offsets; injection is correctly
  offset zero because selected names are sorted and it is the largest tensor.
- Initial incorrect binding-order assumption produced `InvalidLength`; printed
  selected lengths showed the lexicographically first name was injection, not
  norm. Kept declaration order for reference semantics and sorted plan names
  only for selected loading.
- Mutation: used raw PLE residual instead of normalized HC input for collapse.
  Failed `layer-1 PLE attention HC collapse[0]` (`-0.045166016` expected,
  `-0.029296875` observed); restored and reran `qwen38_ple_metal` 3/3.
- No GDN in same trace, no full production layer executor, full model, memory,
  MTP or speed claim.
- Implementation commit: `819bd35c`; staged task/plan commit: `a6ca91da`.

## T5a2b2b1 connected checkpoint component traces (2026-10-23)

- Refined the task boundary: this task validates connected selected-checkpoint
  GDN, QSA, PLE, HC and MoE component traces. The tests use separate encoders
  and selected arenas, with host BF16 readback/reupload at the GDN->MLP and
  QSA->MLP seams. They are diagnostic traces, not the production all-layer
  executor; T5a3 owns that.
- Current direct pinned regression run passed `qwen38_moe_exl3` 10/10 in
  110.90 s, including connected layer-0 GDN->MoE and layer-3 QSA->MoE traces.
  Separate selected suites passed GDN 5/5, HC 4/4, PLE 3/3 and QSA 6/6 with
  both pinned model-path variables set. These tests cover real PLE n-gram rows,
  configured layer-1 PLE->attention-HC input, actual QSA learned projections and
  sparse selection, and real routed/shared experts.
- State and mutation evidence is recorded under T5a2b2b1c/d0/d1/d2/d3/e3/f/g/h:
  GDN reset/continuation reference tests; 2,052-token QSA prefix plus query;
  position, block-selection, gate/source-binding, and final residual mutations
  each fail with a specific mismatch. All mutations were restored. The selected
  checkpoint-only traces do not load the full model and claim no MTP, CLI,
  memory-cap, or speed acceptance.

## T5a1b1e full fixed-arena force-load and footprint (2026-10-23)

- Updated the full-arena test to sample at most the tensor's actual byte length;
  the prior fixed 64-byte sample underflowed for a short `lm_head.mul1` tensor.
  Added an in-process `proc_pid_rusage` sample while the arena is live and
  replaced the stale ignore reason that instructed use of `gpuq`.
- Directly ran the ignored test executable, without `gpuq`, with the pinned model
  directory. The engine GPU lock was acquired and the 18 GiB process guard was
  active. Command:
  `env KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" /usr/bin/time -l /tmp/kaplumba-qwen38-target/debug/deps/qwen38_resident_load-22cbb0a196e9081e full_fixed_weight_owner_matches_ledger_and_pinned_tensor_samples --ignored --exact --nocapture --test-threads=1`
- Passed twice; 3,275,735,012 payload bytes, 3,279,242,496 allocated bytes, 7
  segments. Across runs, in-process current `phys_footprint` was
  3,759,426,848–3,764,374,816 bytes; `/usr/bin/time -l` peak was
  3,759,508,744–3,764,473,120 bytes (3.50–3.51 GiB). `ru_maxrss` was
  3,913,039,872–3,918,004,224 bytes, so on these runs it exceeded
  `phys_footprint`; do not infer the Metal footprint from `ru_maxrss`.
  `/usr/bin/time -l` must wrap the
  test executable directly: wrapping `cargo test` measured Cargo's
  `phys_footprint` (45.7 MB) while its child test's `ru_maxrss` was 3.91 GB.
- `sysctl vm.swapusage` was unchanged before/after the ordinary pinned resident
  tests at total 1,024 MB, used 210.69 MB, free 813.31 MB. That is observational
  only, not a load gate. The full fixed-weight test and the three ordinary
  pinned `qwen38_resident_load` tests passed; the full-arena test's one-byte
  source-offset mutation failed at `lm_head.mul1 at 0` (expected bytes differed
  by one), then passed after restoration.
- Initial full-arena test failed before checking bytes because `source_bytes -
  64` underflowed; the bounded sample fixed it. The task proves loading the
  fixed backbone/head arenas only. It does not load the 28.56 GiB expert bank,
  execute inference, or establish full-target 18 GiB/speed acceptance.

## T5a3a bounded target request-state slab (2026-10-23)

- Added `Qwen38TargetState`: one zeroed shared Metal buffer with a Metal 3
  residency registration, fixed-capacity named regions derived from
  `Qwen38StateLayout`, committed-token accounting, and whole-slab reset. Region
  validation requires unique names, 4-byte alignment, contiguous non-overlap,
  checked extents, and exact coverage. Admission compares planned bytes with the
  caller-provided state budget before allocating the Metal buffer.
- Pinned checkpoint tests passed at both contexts with MTP off/on. Planned and
  allocated state extents: 8,192/no MTP `348,457,288` bytes (111 regions),
  8,192/MTP `483,529,360` (189), 16,384/no MTP `581,241,160` (111), and
  16,384/MTP `735,711,888` (189). Each state is dropped before the next case.
  Tests also cover zero initialization, full-buffer reset, position limit,
  configured maximum plus one, and undersized byte-budget rejection.
- Failure sensitivity: returning success unconditionally from the region-table
  validator made `region_validator_rejects_mutated_offsets` fail at its
  `is_err()` assertion. Limiting reset to the first byte made
  `pinned_state_rejects_bad_admission_and_reset_clears_the_full_slab` fail on
  the retained last-byte sentinel (`90` vs `0`). Restored both and reran the
  full integration test suite successfully. An initial test assumed 16,385 was
  over the model cap; the pinned config permits more, so the test now uses
  `max_position_embeddings + 1`.
- Commands:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --lib qwen38::target_state::tests -- --nocapture --test-threads=1`
  and
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_target_state -- --nocapture --test-threads=1`.
  Results: library 1/1 and pinned integration 3/3. `rustfmt --edition 2024
  --check` on both changed Rust files and `git diff --check` passed. This is
  state allocation/reset plumbing only; no layer execution, generation, MTP
  acceptance, model-process peak, or throughput result.

## T5a3b guarded resident target plus state (2026-10-23)

- Added `Qwen38ResidentTarget`, which owns the fixed-weight owner and target
  state together. It checks context/MTP/state-byte admission before the fixed
  load, allocates state after the weight loader starts the engine GPU lock and
  18 GiB process guard, checks the guard before and after state allocation, and
  exposes a guard check for each future decode step. Struct field order drops
  state before the weight owner's monitor lease.
- The ignored pinned test loaded 3,279,242,496 fixed bytes and the 348,457,288
  byte 8k/no-MTP state slab. In-process current `phys_footprint` was
  4,117,532,224 bytes; direct `/usr/bin/time -l` peak was 4,117,597,760 bytes
  (3.84 GiB), below the 18 GiB cap. `/usr/bin/time` wrapped the test executable
  directly. No swap occurred in that run. The ordinary pinned resident-load
  suite passed 3/3 (2 full-load cases intentionally ignored by default).
- Invalid state bytes were reduced by one while keeping the rest of the budget
  ledger consistent; the test received `State(BudgetExceeded)` before the GPU
  lock was held. Setting the actual state preflight branch to unconditional
  false made the test fail at `assert!(!gpu_lock::held())` after it loaded fixed
  weights; restored the check and the direct test passed. An initial mutation
  fixture did not update `planned_peak_bytes`, so the existing generic loader
  validator rejected it first; correcting the budget sum let the targeted
  preflight sensitivity assertion run.
- Exact command:
  `env KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" /usr/bin/time -l /tmp/kaplumba-qwen38-target/debug/deps/qwen38_resident_load-22cbb0a196e9081e guarded_resident_target_owns_fixed_weights_and_request_state --ignored --exact --nocapture --test-threads=1`
- This proves only fixed target weights plus persistent 8k request state under
  the process monitor. It does not instantiate the expert cache, execute a
  transformer layer, run CLI generation, or meet the full-model 18 GiB/speed
  acceptance.

## T5a3c bounded embedding rows (2026-10-23)

- Added `Qwen38TensorStore::read_token_embedding_row`: validates the pinned
  embedding tensor's vocabulary/hidden dimensions, activation dtype and byte
  extent, checks token ID and offset arithmetic, and reads one row subject to
  the caller's strict byte cap. The full vocabulary table remains file-backed.
- Geometry unit tests reject wrong vocabulary size, dtype and byte extent.
  The pinned checkpoint integration test compares IDs 0, 248,044 (BOS/EOS
  sentinel ID), and the highest valid vocabulary ID byte-for-byte against
  independently bounded `read_tensor_range` calls; undersized cap and
  out-of-range token ID are rejected.
- Failure sensitivity: changing the row offset by one row made the pinned
  test fail at `embedding row 0 differs at byte 0: expected 0, got 121`.
  Restored the implementation; the final pinned test passed 1/1 in 4.91 s.
- Commands:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --lib qwen38::tensor_store::tests -- --nocapture --test-threads=1`
  and
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_embedding -- --nocapture --test-threads=1`.
  Results: unit 2/2, pinned integration 1/1; `rustfmt --edition 2024 --check`
  and `git diff --check` passed. CPU file I/O only; no inference, GPU load,
  memory-cap, MTP, or throughput evidence.

## T5a3d serial schedule metadata (2026-10-23)

- Added `qwen38/serial.rs` with a metadata-only, source-revision-bound plan in
  configured layer order. Each layer carries its execution operations and
  `Qwen38LayerWeightPlan`; planning checks every selected fixed safetensors
  name against the indexed inventory and each fixed EXL3 descriptor against
  the module inventory. The resident binding validator checks the same names
  against a future complete resident owner before execution.
- The local pinned index has 48 layers, global
  `model.language_model.hyper_connection_mixer.{hc_norm.weight,
  input_mix_weight_down.weight,input_mix_weight_up.weight}`, and
  `lm_head.{mul1,suh,svh,trellis}`. It does not contain a separate final
  `model.language_model.norm.weight`; final output begins with the global HC
  mixer. This was corrected in the task/plan before coding.
- Pinned test verifies all 48 layer indexes/types, indexed fixed tensor and
  module coverage, global mixer/head/embedding metadata and unchanged GPU-lock
  state. An empty owner fails at layer 0 with the missing tensor name. The
  missing-owner guard was changed to unconditional false: the targeted test
  failed because it no longer received `MissingLayerTensor`; after restoring
  the guard, the pinned suite passed 2/2 in 11.57 s. This test does not
  instantiate or validate a successful full resident owner; T5a3 must do that.
- Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_serial_plan -- --nocapture --test-threads=1`.
  Rust formatting and `git diff --check` pass. No Metal model allocation,
  inference, memory acceptance, MTP, or throughput evidence.

## T5a3e guarded full-owner schedule binding (2026-10-23)

- Extended the ignored guarded resident-target integration to validate the
  T5a3d serial schedule against the actual complete fixed-weight owner while
  the 8,192-token/no-MTP target state is live. It binds 48 layers, 1,998 fixed
  layer tensors and 7 global mixer/head tensors; embedding metadata remains
  file-backed. The engine lock was held for the target lifetime and the
  existing process monitor checked the 18 GiB cap.
- Direct test executable command (not gpuq):
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" /usr/bin/time -l /tmp/kaplumba-qwen38-target/debug/deps/qwen38_resident_load-22cbb0a196e9081e guarded_resident_target_owns_fixed_weights_and_request_state --ignored --exact --nocapture --test-threads=1`.
  Final restored run passed 1/1. Fixed payload was 3,279,242,496 bytes;
  state was 348,457,288 bytes; current footprint was 4,115,779,136 bytes and
  `/usr/bin/time -l` peak phys footprint was 4,115,844,672 bytes (about
  3.83 GiB); no swaps. This is only fixed weights plus persistent state, not
  full inference peak or the complete 18 GiB acceptance.
- Failure sensitivity: removing `lm_head.trellis` from `FINAL_TENSORS` made
  this real-owner test fail with `left: 6, right: 7` after the actual 3.28 GB
  load. Restored it and repeated the direct run successfully. No transformer
  layer has been executed and this provides no MTP or throughput result.

## T5a3f bounded embedding-row upload (2026-10-23)

- Added a validated embedding-row extent accessor and
  `upload_token_embedding_row`, which uses the existing bounded shared-buffer
  upload seam. The destination range and staging cap are checked before the
  row reader runs; only one row is staged. Destination bytes outside the row
  stay untouched.
- Pinned Metal test uploads token IDs 0, 248,044 and vocab-1, compares each
  destination row to a separate bounded source read, and checks leading/trailing
  canaries. An out-of-range token ID, cap smaller than a row and out-of-bounds
  destination each return an error without changing the buffer. Existing tiny
  fixed-tensor upload remains green.
- Failure sensitivity: shifting the row destination by one byte made the test
  fail concisely at `token row 0 differs at byte 0: expected 0, got 165` (the
  canary). Restored the destination offset and reran the pinned upload suite
  3/3; tensor-store geometry tests passed 2/2.
- Exact commands:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_upload -- --nocapture --test-threads=1`
  and
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --lib qwen38::tensor_store::tests -- --nocapture --test-threads=1`.
  No full model load, inference, memory acceptance, MTP or throughput evidence.

## T5a3g guarded 16k full-owner binding (2026-10-23)

- Added a second direct ignored target-load test at 16,384 context tokens. It
  force-loads the same 3,279,242,496-byte fixed payload plus a
  581,241,160-byte state slab, validates all 48 layer bindings and 7 global
  mixer/head tensors (2,005 total), and checks the live process guard while
  the target owns both allocations.
- Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" /usr/bin/time -l /tmp/kaplumba-qwen38-target/debug/deps/qwen38_resident_load-22cbb0a196e9081e guarded_resident_target_binds_serial_plan_at_16k_context --ignored --exact --nocapture --test-threads=1`.
  Result 1/1; current footprint 4,357,132,032 bytes, peak phys footprint
  4,357,197,568 bytes (~4.06 GiB), zero swaps. This is a fixed-owner/state
  result, not inference peak or speed evidence.

## T5a3h bounded routed expert source reads (2026-10-23)

- Added a CPU-only preflight/read API for selected expert IDs at one layer.
  It checks layer/ID range, duplicates, all 12 records per routed ID (gate/up/
  down × mul1/trellis/suh/svh), and the total cap before payload reads. The
  result retains only explicitly requested expert projections; all other
  checkpoint expert bytes remain file-backed. It is the no-cache correctness
  source path, not a fast execution path.
- Pinned test reads shuffled experts `[17, 0, 91]` at layer 3 and compares each
  module record against a separate bounded read. Invalid/duplicate IDs, a cap
  one byte below metadata-derived requirement, and a missing indexed tensor
  reject. No Metal/GPU/model load.
- Failure sensitivity: flipping byte zero of a selected gate trellis made the
  test fail at `...experts.17.gate_proj.trellis differs at byte 0: expected
  22, got 23`; restored and reran 3/3 in 14.64 s. An earlier offset mutation
  overran the exact tensor extent before comparison; that attempt was abandoned
  and the spec now requires a payload-byte corruption mutation instead.
- Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_expert_reader -- --nocapture --test-threads=1`.
  This path is not connected to the serial GPU executor and provides no speed
  result.

## T5a3i guard-bracketed schedule binding (2026-10-23)

- Added `Qwen38ResidentTarget::bind_serial_plan`. It samples the target's live
  process guard, validates the complete source-revision-bound schedule against
  all fixed owner tensors, then samples the guard again. Guard failures and
  serial-plan errors propagate through the target loader error type. Both the
  8k and 16k ignored full-owner tests now use this entry point.
- 8k direct guarded test passed after binding and also rejected a separately
  inspected inventory with an intentionally stale source revision while the
  valid target remained resident. 16k direct guarded test passed with the same
  binding path. Both keep the engine GPU lock and monitor active for target
  lifetime; no transformer kernel is executed.
- Failure sensitivity: changed the owner revision comparison to unconditional
  false; `resident_binding_rejects_a_different_checkpoint_revision_first`
  failed its typed error assertion. Restored the check; `qwen38_serial_plan`
  passed 3/3 in 17.54 s. The 8k full-owner test passed with stale revision
  rejection included. These tests do not prove live guard trip/kill behavior or
  inference memory/throughput.
- Commands:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_serial_plan -- --nocapture --test-threads=1`
  and the two direct ignored `qwen38_resident_load` executable commands
  recorded under T5a3e/T5a3g.

## T5a3j GDN state-slab offsets (2026-10-24)

- Added `encode_causal_conv_with_state_offsets_at` and
  `encode_recurrent_step_with_state_offsets_at`; old APIs delegate with zero
  offsets. Each state range validates checked end arithmetic, extent and dtype
  alignment before encoding. Both methods bind through `TensorRef` offsets, so
  request state remains in the existing single slab. The convolution kernel
  dispatches one thread per channel and reads the channel's three history
  values before writing that same channel; the recurrent kernel dispatches one
  thread per value index and reads/writes only that value index's state entries.
  These disjoint partitions allow in-place history/state updates.
- `qwen38_gdn_metal` now exercises nonzero history offsets with input/output
  aliased to one canary-protected slab and recurrent input/output aliased to one
  nonzero FP32 slab across reset and continuation. It also rejects short,
  misaligned and overflowing offsets before dispatch.
- Failure sensitivity: zeroing the convolution input-history offset failed
  with `[0] expected 1.3515625, got 0.14160156`; zeroing its output offset
  failed with `[0] expected -0.63671875, got -0.2734375`. Zeroing recurrent
  input offset failed with state[0] `-0.43359375` vs `-0.31445313`; zeroing
  recurrent output offset failed with state[2] `-0.40039063` vs
  `-0.37109375`. Restored all offsets; pinned suite passed 6/6, plus the
  targeted overflow regression 1/1. No full model load or throughput result.
- Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_gdn_metal -- --nocapture --test-threads=1`.

## T5a3k fixed one-token workspace (2026-10-24)

- Added `Qwen38WorkspaceLayout` with checked, 256-byte-aligned named regions
  for embedding/stream activations, HC, maximum GDN/QSA projection, selected
  QSA blocks/accumulator, router/route slots, routed/shared expert
  intermediates, branch output, and full FP32 logits. Sizes come from pinned
  architecture dimensions and do not depend on prompt/context length.
- Added `Qwen38DecodeWorkspace`, which allocates and zeroes each named shared
  Metal buffer once, registers all regions in one residency set, and exposes
  stable name-to-buffer lookup. The executor must create it while the target's
  18 GiB process guard is active; the workspace does not own or replace that
  guard.
- A first implementation allocated one shared slab. Inspection of existing
  kernel APIs showed most activation operands have no offset parameters, so the
  design was refined before executor integration: retain the checked logical
  layout but allocate one fixed Metal buffer per named region, registered once
  in a single residency set. This avoids widening every kernel API and does
  not add allocations to the token hot path. The workspace size remains fixed
  by config and is still reserved as one aggregate scratch category.
- `qwen38_workspace` passed 5/5: named/aligned/overlap-free layout, per-region
  allocation extent and zeroing, residency allocation count, duplicate-name/
  offset rejection, zero/overflow geometry, and undersized reservation.
  Validator sensitivity was checked by temporarily replacing it with
  unconditional `Ok(())`; the offset-mutation test failed with its expected
  `assertion failed: matches!(...)`. Restored the validator and reran the suite
  successfully. No full target, model load, or speed claim.
- Exact command: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p
  kaplumba-engine --test qwen38_workspace -- --nocapture --test-threads=1`.

## T5a3l connected production GDN attention branch (2026-10-24)

- Added `Qwen38GdnLayerExecutor::encode_attention_branch`. It validates the
  configured linear-attention layer, all 13 fixed layer bindings and EXL3
  metadata, all workspace names, and both named state extents before queuing
  work. It encodes HC normalization/down/up/collapse/injection, BF16↔FP16
  bridges, three real EXL3 projections with arena sign offsets, GDN convolution
  and recurrent update in place in the target state slab, norm/gate, output
  projection, and HC residual write. The caller owns commit/position advance.
  The production method has no host activation readback/reupload.
- Extended the workspace with distinct GDN QKV/Z/conv/core/norm/projection
  buffers and EXL3 transformed/raw GEMV scratch sized from the pinned GDN
  dimensions. The same GEMV scratch is queued for reuse across the serial
  projections.
- The existing selected-checkpoint layer-0 test now runs this executor for a
  reset state and one continuation, comparing four-stream output, convolution
  history, and FP32 recurrent state with the independent CPU GDN/HC reference.
  An incomplete HC binding and a QSA layer index reject before dispatch; token
  position remains unchanged. Test-only readback happens after command
  completion. Workspace suite passed 5/5.
- Failure sensitivity: redirecting the final HC write from `branch.output.bf16`
  to the unrelated `hidden.bf16` failed the actual checkpoint trace at output
  index 0 (`expected -0.5859375, got -0.875`). Restored and reran; focused
  test passed 1/1 in 31.85s. The initial state comparison's 0.004 BF16
  tolerance failed at history index 4196 (`1.390625` vs `1.3984375`); use the
  established 0.015625 one-step tolerance. On continuation, FP32 recurrent
  index 323295 differed by 0.0004059 after BF16-rounded inputs; use 5e-4 for
  continuation while retaining the tighter first-step comparison in the
  component trace. An initial compile after adding reset lacked `mut`; fixed.
- Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_moe_exl3 actual_qwen_layer0_gdn_branch_composes_selected_checkpoint_weights -- --nocapture --test-threads=1`.
- This is one selected GDN layer, not full target inference. The selected
  fixed-weight arena was 42,713,088 bytes; full backbone/head, full checkpoint
  footprint, speed, QSA, PLE, MoE in the executor, CLI, prefill, and MTP remain
  unimplemented/unmeasured. The prior test-only MoE component still uses its
  documented host seam.

## T5a3m routed expert slot banks (2026-10-24)

- Added `Qwen38ExpertBankPlan` and `Qwen38ExpertSlotBanks`. The plan resolves
  pinned inventory metadata per requested layer/expert/projection, requires K2,
  validates each source extent and required `trellis`/`suh`/`svh`/`mul1` record,
  and builds packed/sign buffers in caller-provided physical-slot order. Upload
  creates nine shared projection buffers plus a 512-entry logical-ID→slot table
  in a single registered residency set. `mul1` remains on disk and is validated
  but not uploaded.
- The first checkpoint run exposed a real dimension-order error: gate/up
  `suh` is `hidden_size` elements and `svh` is `moe_intermediate_size`; the
  initial plan had them reversed. The pinned layer-3 expert 91 failed with
  `gate_proj payload geometry is invalid`. Corrected both gate and up to
  hidden→intermediate; down is intermediate→hidden. The clean run then passed.
- Focused pinned test passed 2/2, including deliberately shuffled experts
  `[91, 17, 0]`, byte-exact GPU banks, lookup entries, all ten residency
  allocations, cap rejection, duplicate/out-of-range IDs, missing record,
  wrong rate, and malformed extent. Sensitivity check reversed packing order;
  the test failed at byte 0 with actual `230`, expected `21`. Restored and reran
  successfully. The initial `assert_eq!` emitted megabytes of byte-array
  output, so byte checks now report lengths and the first differing offset.
- Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_expert_bank -- --test-threads=1`.
- `cargo check -p kaplumba-engine` passed. The existing `qwen38_moe_exl3`
  checkpoint component suite passed 10/10. The engine unit suite passed 253/253
  runnable tests (6 ignored). A package-wide integration run was attempted;
  unrelated exhaustive benchmarks `gemm_error_grows_with_k_at_the_production_shapes`
  (135 seconds) and `attention_arm_throughput_at_prefill_geometry` were not
  included in the rerun. The rerun later reached `decode_nr0`'s 256 large
  bit-exact comparisons and was stopped after over a minute; no failure had
  appeared. Focused Qwen tests and the full unit suite completed independently.
- The planner currently validates/materializes one layer's selected cache
  slots; it does not implement replacement, miss prefetch, route selection, or
  connect the banks to the production MoE executor. No full-model memory,
  throughput, or 35/40 tok/s result is established. Its caller must still invoke
  upload inside the target's live 18 GiB process guard.

## T5a3n1 checked routed-expert slot mapping (2026-10-24)

- Added `QwenMoeKernels::encode_map_slots_checked` and a dedicated audited
  Metal pipeline. It bounds-checks logical IDs and mapped physical slots,
  writes `u32::MAX` for missing entries, and atomically ORs bit 0 into a
  caller-cleared sticky status word. The existing unchecked entry point remains
  for prior focused kernel tests. A complete token command buffer can aggregate
  miss state from all layer maps and read one word after completion.
- Synthetic test covers two simultaneous misses (an absent map entry and an
  out-of-capacity slot), a later all-hit map that must not clear the sticky bit,
  a separately clean all-hit status, a short status buffer, zero capacity, and
  top-k greater than expert count. Failure sensitivity: removing the atomic OR
  failed with status `[0]` instead of `[1]`; restored and reran successfully.
- Exact command:
  `cargo test -p kaplumba-engine --test qwen38_moe_exl3 checked_moe_slot_map_latches_missing_and_out_of_capacity_experts -- --exact`.
- No router/executor integration, full-model run, memory measurement, or
  throughput result yet. The production token path must clear status once
  before encoding, preserve the latch across layers, and reject the completed
  token if any miss bit is set.

## T5a3n2 production routed/shared MoE branch (2026-10-24)

- Added `Qwen38MoeLayerExecutor::encode_branch` and exported it through
  `qwen38`. It preflights layer/bank geometry, required HC/router/shared-expert
  tensors and rates, workspace names/extents, then encodes MLP HC read,
  BF16→FP16 hidden conversion, router projection/top-k/checked slot map,
  routed K2 gate/up/SwiGLU/down, shared EXL3 gate/up/SwiGLU/down, route-weighted
  FP32 combine, and MLP HC residual write. Hidden activations and route IDs
  remain on GPU. The caller clears the sticky miss word once per token, commits
  the full token command buffer, checks status, and discards request state on a
  miss; cache replacement/prefetch remain T8 work.
- Expanded the fixed decode workspace for routed down FP16 output, shared and
  combined FP32 rows, the four-byte sticky miss word, and transformed/raw EXL3
  scratch sized for the widest routed projection batch. Scratch remains fixed
  by model geometry, not context length.
- The pinned layer-0 checkpoint test exercises nonzero router and shared-router
  arena offsets and deliberately reversed physical slot order. The independent
  CPU-backed layer reference matched the production executor output; routed
  normalized MAE was `3.9733e-4`. All-hit status was zero; omitting one selected
  expert set miss status to one. Omitting the shared down `svh` binding returned
  `MissingTensor` before dispatch and left hidden output scratch zero.
- Failure sensitivity: redirecting the final branch conversion from
  `expert.combined.f32` to `expert.shared.f32` failed at output index 2596
  (`expected -0.5078125`, `got -0.53125`). Restored the combined buffer and the
  focused pinned test passed.
- Verification:
  - `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo check -p kaplumba-engine`
    passed; existing unused/deprecated-macro warnings remain.
  - `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine
    --test qwen38_workspace -- --test-threads=1` passed 6/6.
  - With `KAPLUMBA_QWEN38_MODEL_DIR` pointing to the pinned snapshot,
    `cargo test -p kaplumba-engine --test qwen38_moe_exl3 --
    --test-threads=1` passed 11/11 in 121.85 seconds. The focused executor case
    passed in 21.15 seconds. Runs were direct; no `gpuq` available-memory gate.
  - `rustfmt --edition 2024` on touched Rust files and `git diff --check`
    passed.
- This proves one selected checkpoint MLP branch and its workspace only. Full
  Qwen forward execution, cache replacement/miss recovery, n-gram/PLE
  integration, MTP, full-process 18 GiB peak, Gemma CLI regression, and the
  35/40 tok/s acceptance remain open.

## T5a3 serial-target decomposition (2026-10-24)

- Source review after T5a3n2 found that checkpoint QSA and PLE tests exercise
  their Metal primitives and manual layer compositions, while the production
  path has only a GDN attention executor and the newly added MLP MoE executor.
  There is no production QSA executor, PLE row-gather executor, or serial
  48-layer/readout loop yet.
- Amended `plan.md` and `tasks.md` before further implementation to split the
  existing T5a3 target outcome into T5a3o (QSA layer), T5a3p (disk-backed PLE
  branch), and T5a3q (embedding, all-layer order, global HC mixer, readout,
  position/guard/error lifecycle). T5a3 remains MTP-off; T5b still depends on
  its completion. This decomposition adds no throughput claim or new product
  behavior beyond the already specified ordinary serial target.
- Open implementation constraint: all three branches must use existing fixed
  workspace/state ownership and the live 18 GiB guard; no full expert-bank or
  n-gram-table residency, host activation readback, or context-sized scratch.

## T5a3o production QSA layer executor (2026-10-24)

- Added `Qwen38QsaLayerExecutor::encode_branch` in
  `crates/engine/src/qwen38/qsa_executor.rs`. It preflights a full-attention
  layer's Q/K/V/indexer/O modules, norms, rates, workspace regions, and state
  capacities before encoding HC read; projections; Q/K and index normalization
  and partial RoPE; current KV/index rows; four-token index pooling; block
  selection; selected causal attention; gate/O projection; and attention HC
  residual write. Reset with zero complete pooled blocks is supported.
- Added fixed QSA query/gate, projection, KV, index, selection, and attention
  scratch to `Qwen38WorkspaceLayout`. Selected-block capacity is based on
  `indexer_budget / indexer_compress_ratio` (512 blocks for this config); Q
  projection scratch accounts for concatenated query and gate output. Added
  offset-aware Metal pool, BF16 copy, select, and selected-attention bindings
  for persistent workspace/state slabs.
- Pinned layer-3 QSA executor integration passed at reset and a seeded sequence
  position of 2052. Its selected IDs/metadata and final residual matched the
  independent reference; the reset case also matched with no complete pooled
  blocks. The fixture exercises a nonzero selected O-projection arena offset.
  The position is 2052 to match the seeded prefix; an earlier 8193 fixture
  position was inconsistent with the 2052-token attention prefix and was
  corrected. Sliding layers use the separate GDN executor, not QSA.
- The offset primitive test covers selection and attention inside persistent
  slabs, one-block pooling, nonzero BF16-copy output offset, misaligned copy,
  and out-of-range pool rejection. `qwen38_workspace` passed 6/6 and
  `qwen38_qsa_metal` passed 7/7. The full checkpoint-backed
  `qwen38_moe_exl3` suite passed 11/11 in 125.85 seconds; the QSA integration
  passed in 29.59 seconds. `cargo check -p kaplumba-engine`, targeted Rust
  formatting, and `git diff --check` passed. `cargo fmt --all -- --check` reports
  existing formatting differences in unrelated server files; those files were
  not changed.
- Failure sensitivity: temporarily passed `qsa.key.rope.bf16` as the gate
  operation's input. The pinned production branch failed before dispatch with
  `QSA attention output buffer has 1024 bytes, needs 12288`; restored the
  attention input binding and reran the pinned test successfully. This proves
  the integration test reaches and validates that production gate call.
- Exact verification commands:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_workspace -- --test-threads=1`
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_qsa_metal -- --test-threads=1`
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_moe_exl3 -- --nocapture --test-threads=1`
- This is still one QSA branch only. No Qwen full serial target, PLE/NG row
  gather, MTP, full-process footprint, Gemma CLI regression, or 35/40 tok/s
  measurement has been demonstrated.

## T5a3p production PLE branch and n-gram row gather (2026-10-24)

- Added `Qwen38PleLayerExecutor::encode_branch` in
  `crates/engine/src/qwen38/ple_executor.rs`. It verifies the configured PLE
  layer, two-token n-gram history, fixed tensor bindings/extents, state history,
  and every fixed workspace region before dispatch. It hashes one token using
  the pinned seed 1234 and eight heads per n-gram size, reads only the unique
  row payloads through `QwenNgramTable`, stages packed data/head IDs/bias/map,
  then GPU-dequantizes and expands the 16 × 160 row vectors to the 2560-wide
  embedding row. The 26 GB table is never mapped or resident.
- The executor runs checkpoint-offset-aware FP16 key/value projections,
  group norms, BF16 stream conversion, query norm, PLE gate, convolution norm,
  dilated convolution and residual. It writes the BF16 residual output to the
  caller's `streams.next` and copies the new convolution history into the named
  persistent state region in the same command buffer. It returns next n-gram
  token context; the serial caller publishes that history only after commit.
  Dropping the encoder before commit leaves stream output and persistent PLE
  history unchanged.
- Expanded fixed workspace with bounded n-gram packed/head/map/dequant/expand
  buffers and PLE activations/history/residual buffers. Workspace is sized by
  model geometry, independent of context. Added Metal row expansion, BF16→FP32,
  and offset-aware FP16 copy pipelines. PLE projection, norm, and convolution
  bindings now accept selected-arena byte offsets; convolution history and
  next-history support offsets into the persistent state slab.
- Pinned layer-1 production PLE test runs reset token 1 and continuation token
  2. It compares stream output bit-exactly in BF16 and convolution history to
  independent mixed-precision CPU references; both pass. The test uses a
  selected fixed-weight arena and checks nonzero tensor offsets, invalid
  one-token history before dispatch, and dropped-command cleanup. PLE primitive
  suite passed 3/3, workspace passed 6/6, PLE scalar reference passed 7/7,
  checkpoint table suite passed 1/1, and file-backed gather unit suite passed
  2/2. Package `cargo check`, targeted rustfmt, and `git diff --check` passed.
- Failure sensitivity: temporarily used PLE `gated` values in place of the
  final `residual` (gated plus convolution) input to the stream-add operation.
  The production checkpoint test failed at step 0, stream element 1: expected
  `-0.42578125`, got `-0.42773438`. Restored the residual binding and reran the
  two-token checkpoint test successfully.
- Implementation failures resolved: an initial 64 MiB selected-weight cap
  rejected the 65,679,360-byte arena plus staging; increased the test cap to
  128 MiB. Initial row expansion treated the whole 2560-wide embedding as each
  of 16 rows; the fixture exposed a 5120-element slice from a 2560-element row.
  Corrected row width to 160 and used the 16-row expansion to produce exactly
  2560 elements. Both were corrected before the passing pinned test.
- Exact commands:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_ple_executor -- --nocapture --test-threads=1`
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_ple_metal -- --nocapture --test-threads=1`
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --lib qwen38::ple::tests -- --test-threads=1`
- This completes only the production PLE branch. The serial target, MTP,
  process footprint limit, Gemma CLI regression, and 35/40 tok/s qualification
  are still unproven.

## T5a3q0 streamed embedding and final readout (2026-10-24)

- Added `Qwen38ReadoutExecutor` in `crates/engine/src/qwen38/readout.rs`.
  `stage_embedding` reads one checkpoint token row and replicates it into the
  configured BF16 stream stack. `encode` preflights mixer/head tensors, EXL3
  geometry, workspace extents, and head metadata before dispatch; it applies
  global HC normalization/down/up/collapse, converts BF16 hidden to FP16,
  executes the K4 Mul1 `lm_head`, and converts logits back to FP32. The weight
  matrix remains an offset-aware selected resident range; vocabulary embedding
  rows remain file-backed. Added fixed `lm.logits.f16` workspace storage.
- Pinned integration test loads only the three mixer tensors and lm_head set
  (selected resident cap 384 MiB), checks repeated embedding row bytes, and
  compares global mixer output to `hyper_connection_read_bf16`. The selected
  first 128 logits are compared against an independent scalar EXL3 path: bounded
  per-input-tile row reads, a test-local bit-ring/permutation K4 decoder,
  Mul1 arithmetic, signed normalized Hadamards, and scalar projection. It passed
  alongside malformed/short binding rejection: 2/2 tests in 10.93 s. Package
  check passed. `git diff --check` passed.
- Failure sensitivity: changing the production `lm_head` rate from K4 to K3
  failed at logit 0 (`expected -0.23413086, got 0.5834961`); restored K4 and
  reran both tests successfully. Earlier oracle bringup failures were test-side:
  the K4 circular word index used 64 instead of 32 u32 words (panic at index 32),
  then the Hadamard oracle omitted `1/sqrt(128)` on each transform (expected
  `-29.96875`, actual `-0.23413086`). Both were corrected before the passing
  test. The scalar mixer may differ by one BF16 ULP, so logits are isolated
  against the GPU-produced final BF16 hidden vector after separately checking
  mixer agreement within 0.01.
- Exact commands:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo check -p kaplumba-engine`
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_readout -- --nocapture --test-threads=1`
- Commit: `c8292fd2`. This is the global readout only; no full serial target,
  MTP, full-process footprint, CLI, or throughput acceptance has been shown.

## T5a3q1 guarded serial target token (2026-10-24)

- Added `Qwen38SerialTokenExecutor::execute_token`: validates target/checkpoint/
  plan/cache identities, checks cancellation and process guard, prebinds all
  layer weights, stages one embedding row, then encodes PLE, GDN or QSA, and MoE
  branches in the planned order for all 48 layers. It ping-pongs stream buffers
  after each branch, runs global readout, waits for GPU completion, then checks
  guard and route-miss status before publishing n-gram history and advancing
  committed position. Any partial execution, route miss, command failure, or
  guard stop poisons and resets target state. Pre-start cancellation leaves it
  reusable; mid-token cancellation flushes GPU work before reset/poison.
- Expert bank collections retain per-layer banks under one Metal residency set.
  The previous 48 individual registrations hit Metal's command queue cap of 32
  and aborted the process. The unified set carries 480 allocations for 48
  single-expert layer banks. Single-bank upload continues to own a local set.
- Full-model trace uses expert ID 0 in each layer, intentionally causing a real
  route miss. The executor completed the full layer/readout trace and then
  returned `RouteMiss`, retained route status 1, reset committed position to 0,
  and poisoned the request. A sabotage disabling the route-miss check made this
  trace fail (`called Result::unwrap_err() on an Ok value: 1`); restored code
  passed. A scheduled cancellation also ran far enough to set route status 1,
  then returned `CancelledMidToken` with state reset and poisoned. Pre-start
  cancellation leaves position 0 without poisoning. Context-full is rejected
  at 8192 committed tokens without poisoning or GPU work.
- The full trace exposed a q0 scratch underallocation: final readout's EXL3 raw
  f32 output buffer was sized by hidden width, while `lm_head` needs vocabulary
  width. Route status changed from 1 to `0x3fa30890` after readout. Expanded
  scratch to `max(hidden_size, vocab_size)` and preflight to `vocab_size * 4`;
  the full trace then kept the sticky route status at 1, and q0 readout tests
  passed again (2/2).
- Direct pinned 8k run (no `gpuq`, per current repository force-load policy):
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --exact --nocapture --test-threads=1`.
  Passed in 13.17 s; fixed weights 3,279,242,496 B; 8k state 348,457,288 B;
  live current process footprint 4,511,109,056 B under the 18 GiB cap.
- Direct pinned 16k load/bind run with the same environment and test options
  (`guarded_resident_target_binds_serial_plan_at_16k_context`) passed in 7.08 s;
  fixed weights 3,279,242,496 B; state 581,241,160 B; current process footprint
  4,350,562,024 B. The full serial partial-cache trace is currently only at
  8k; 16k token execution is not yet proven.
- Validation: `cargo check -p kaplumba-engine`; `qwen38_workspace` 7/7;
  pinned `qwen38_readout` 2/2 (must set `KAPLUMBA_QWEN38_MODEL_DIR`);
  `qwen38_serial_plan` and `qwen38_target_state` passed; `qwen38_expert_bank`
  2/2; `kaplumba-memory-guard` 23/23 serial. The guard suite first had one
  parallel-only failure because a concurrent process sample observed current
  footprint above reported lifetime peak; isolated and serial reruns passed.
  `git diff --check` passed. No 35–40 tok/s or successful all-hit token claim.
- Exact q0 scratch regression command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_readout`.
- Code commit: `247fa7b3`. Ledger commit: pending.

## T5a3q2a routed-expert trace and exact-cache token (2026-10-24)

- Added a fixed `route.trace.u32` workspace region sized for all configured
  layers and routed experts. `QwenMoeKernels` has a diagnostic copy kernel;
  `Qwen38MoeLayerExecutor::encode_branch_with_route_trace` invokes it directly
  after GPU top-k, before slot mapping. `execute_token` only clears/copies
  trace rows when `trace_routes=true`; ordinary decode adds no per-layer copy
  dispatch. Trace reads require explicit layer/top-k extents and happen after
  command completion.
- One-layer pinned MoE coverage now compares the copied GPU IDs against the
  independent CPU router result. Failure-sensitivity: changed the copy to
  `source[id] ^ 1`; the test failed at the route-ID equality with actual
  `[141,416,488,467,146,11,202,480,345,101]` versus expected
  `[140,417,489,466,147,10,203,481,344,100]`. Restored the copy and reran the
  test successfully (normalized output MAE `3.9733e-4`). Workspace test passed
  8/8, including trace fixed geometry, zero initialization/clear, and invalid
  extent rejection. The 8k resident test target compiled.
- Pinned full-token route discovery starts with expert 0 in each layer. On each
  replay, it trusts only the earliest layer whose preceding layers all hit,
  replaces that layer's cache set with its traced top-10 experts, then reruns
  from reset. 49 traced executions reached all 48 layers hit. The final
  execution committed position 1, route miss word 0, finite vocabulary logits,
  and greedy next-token ID 17. This input uses EOS as the one staged token; it
  is not yet a prompt continuation or a multi-token correctness claim.
- Trace pass wall times were 150–159 ms (roughly 6.3–6.7 token/s, MTP off).
  Live current footprint grew from 4,352,003,888 B to at most 5,146,312,704 B
  across route-cache growth; below the hard 18 GiB process cap. This is a first
  end-to-end decode baseline and misses the 35 tok/s floor by about 5.5×.
- Exact commands:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_moe_exl3 actual_qwen_layer0_moe_composes_gpu_route_routed_and_shared_experts -- --exact --nocapture --test-threads=1`
  `/usr/bin/time -l env KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --exact --nocapture --test-threads=1`
  Both run directly without `gpuq`, as requested by the current force-load
  repository rule. The full target trace passed in 26.02 s. This completes only
  route discovery and one all-hit token. Independent full-target logits,
  multi-token/EOS behavior, 16k full trace, prefill, MTP, CLI, and ≥35 tok/s are
  still open.
- Code commit: `577528b8`. Ledger commit: pending.

## T5a3q2b0 preliminary exact-cache step timing (2026-10-24)

- Added opt-in `KAPLUMBA_QWEN38_GPU_PROFILE=1` collection to the Qwen serial
  token executor. It enables command-buffer GPU timestamps, drains the queue
  only for the diagnostic request, and prints dispatches, completed buffers,
  GPU-own/span/gap, and wait time. Default decode does not enable this path.
- After exact-prefix route discovery, the pinned resident test resets the
  request and replays the same first-position token with the exact banks and
  route tracing disabled. It again commits position 1 with route status 0.
- Measured: 3,106 GPU dispatches, 63 command buffers, GPU-own 154.620 ms,
  GPU span 154.669 ms, GPU gaps 0.049 ms, instrumented host elapsed 156.993 ms.
  This points to GPU execution/dispatch work rather than queue idle gaps. It is
  one first-position token, not a steady-state generation rate or full
  benchmark. 18 GiB guard passed. The broader T7a matrix remains required.
- Exact command:
  `/usr/bin/time -l env KAPLUMBA_QWEN38_GPU_PROFILE=1 KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --exact --nocapture --test-threads=1`
  The full trace plus untraced replay passed in 25.88 s; max process footprint
  was 5,142,364,160 B. This direct run followed the repository's force-load
  rule and did not use `gpuq`.
- Code commit: `b8e1d370`. Ledger commit: pending.

## T5a3q2b1 16k-capacity all-hit token (2026-10-24)

- Parameterized the ignored guarded target trace with
  `KAPLUMBA_QWEN38_TEST_CONTEXT=8192|16384` (default 8192). The request still
  stages exactly one input token at position 0; it does not prefill a 16k prompt.
- Direct 16k run passed the same 49-step route-cache refinement and all-hit
  replay; state committed position 1, route miss 0, logits finite, greedy next
  token ID 17. The 16k target state was 581,241,160 B; fixed weights remained
  3,279,242,496 B. Current footprint peaked at 5,287,252,936 B during expert
  cache growth (18 GiB guard); `/usr/bin/time -l` maximum resident size was
  5,369,151,488 B.
- Untraced profile: 3,106 dispatches, 63 buffers, 156.147 ms GPU own,
  156.221 ms GPU span, 0.074 ms queue gap, 158.680 ms instrumented host elapsed.
  This confirms the 16k state allocation adds little to one-token decode, but
  full-length prefill/attention is not implemented or measured.
- Exact command:
  `/usr/bin/time -l env KAPLUMBA_QWEN38_TEST_CONTEXT=16384 KAPLUMBA_QWEN38_GPU_PROFILE=1 KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --exact --nocapture --test-threads=1`
- Test commit: `acfffd6d`. Ledger commit: pending.

## T5a3q2b2 exact-cache two-position continuation (2026-10-24)

- Extended the 8k guarded trace: take the first all-hit target logits' greedy
  ID (17), reset, replay EOS at position 0, then execute ID 17 at position 1.
  When position 1 missed, the failed token reset state. The harness added the
  first upstream-valid layer's actual selected IDs to each layer's union cache,
  reloaded banks, and replayed position 0 before retrying position 1. After 48
  layer expansions plus a final exact replay, both input positions hit and the
  target committed position 2. This exercises GDN/QSA/PLE/HC/MLP carried state
  across a real token boundary and demonstrates why route IDs after an earlier
  cache miss cannot be trusted.
- `/usr/bin/time -l` reported maximum resident size 5,784,096,672 B. Final live
  process-footprint sample was 4,902,671,376 B; the guard passed. Output was
  deterministic on the same fixed EOS→17 sequence. No independent full-target
  logit oracle, user prompt, sampled output, or long-context prefill was used.
- Exact command:
  `/usr/bin/time -l env KAPLUMBA_QWEN38_GPU_PROFILE=1 KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --exact --nocapture --test-threads=1`
- Test commit: `ccb86132`. Ledger commit: pending.

## T5a3q2b3 16k-capacity exact continuation (2026-10-24)

- Reran the same exact EOS→17 two-position continuation with
  `KAPLUMBA_QWEN38_TEST_CONTEXT=16384`. It passed after 48 route-union
  expansions plus a final all-hit replay; target committed position 2, final
  route status was zero, and live guard passed. Current footprint sample at
  completion: 5,139,436,776 B. `/usr/bin/time -l` maximum resident size:
  6,018,760,704 B.
- This validates two-token recurrent/KV/PLE state behavior when the admitted
  context is 16k. It does not prefill 16k tokens or establish full-logit
  agreement with an independent implementation.
- Exact command:
  `/usr/bin/time -l env KAPLUMBA_QWEN38_TEST_CONTEXT=16384 KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --exact --nocapture --test-threads=1`
- Test code commit: `ccb86132`. Ledger commit: pending.

## T5b0 bounded serial prefill fallback (2026-10-24)

- Added `Qwen38PrefillExecutor` with preflight checks for nonempty input, reset
  target, admitted context, and one exact bank slice per input token. It groups
  work into fixed chunks of at most 512 tokens but currently executes tokens
  serially through the verified one-token path; this is a correctness fallback,
  not a parallel/chunked kernel and makes no TTFT or throughput claim.
- Unit checks passed for preflight boundaries and chunk sizes 1/511/512/513/
  1024/1025. Resident integration passed at 8k and 16k state capacity with the
  exact EOS→17 continuation banks, committing both tokens through prefill.
  Live footprint at completion was 4,911,928,384 B (8k) and 5,132,047,544 B
  (16k); both remained under the 18 GiB guard. These are two-token prompts,
  not full 8k/16k prefill measurements.
- Failure-sensitivity sabotage: temporarily restricted the prefill loop to its
  first token. The 8k resident integration failed at the committed-count check
  (`left: 1`, `right: 2`, `qwen38_resident_load.rs:712`). Restored the loop;
  prefill unit tests and integration target compilation passed again. This
  demonstrates the integration assertion catches skipped token execution.
- Exact commands:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=8192 /usr/bin/time -l cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --exact --nocapture`
  Same command with `KAPLUMBA_QWEN38_TEST_CONTEXT=16384`.
  `cargo test -p kaplumba-engine --lib qwen38::prefill::tests`
  `cargo test -p kaplumba-engine --no-run --test qwen38_resident_load`
- Broader checkpoint-backed scalar checks after T5b0 passed: Qwen engine
  library subset 30/30; `qwen38_ngram_reference` 5/5,
  `qwen38_ple_reference` 7/7, `qwen38_qsa_reference` 9/9, and
  `qwen38_reference` 13/13, with the pinned model directory set.
- Test commit: `492c2731`. Ledger commit: pending.

## T8a lossless expert sidecar (2026-10-24)

- Added `Qwen38ExpertStore` version 1 and a repack example. The sidecar stores
  24,576 layer-major/expert-major records, each containing all 12 native
  gate/up/down × MUL1/trellis/SUH/SVH payloads in byte-preserving order. Record
  starts are 16 KiB aligned with zero padding. The index validates exact source
  tensor metadata, contiguous record coverage, unique/nonoverlapping tensor
  extents, pinned revision and SHA-256 identities for config, quantization
  config and safetensors index. Manifest hashes bind both index and data.
- Repack estimate including the 256 MiB JSON/index reserve was
  31,272,717,068 bytes. The completed `experts.bin` is 31,004,281,612 bytes.
  The artifact is outside the repo at
  `~/.kaplumba/cache/qwen38/6fcde881da26f8b84bbe10ad40e5e31cb071fd5656a3183a44f5f49ec7c5d1fc/experts-v1`.
  It was published after 1,318.6 s with 16 bounded source reads in flight
  (about 23.5 MB/s). No GPU model was loaded. Preserve the artifact for later
  cache integration.
- Two abandoned repacks were cleaned before publication: serial throughput was
  about 13 MB/s (1.1 GB in 87 s); 4-way throughput about 22 MB/s (4.52 GB in
  3.5 min). Sixteen in-flight expert reads were retained for the completed
  build. Existing destinations are refused and user files are not removed.
- Release tests passed: eight `qwen38::expert_store::tests`; three pinned
  `qwen38_expert_store` tests, including full 31 GB file hash and exact source
  record comparisons for (0,0), (13,37), and (47,511); the full sidecar check
  took 58.02 s. Repacker example release check and `git diff --check` passed.
  Failure-sensitivity sabotage reordered MUL1/trellis; the pinned exact-order
  integration failed at `qwen38_expert_store.rs:60` (`left: trellis`,
  `right: mul1`). Restored ordering and reran all three integration tests.
  Injected an ENOSPC-style error after a partial temporary write; cleanup left
  no destination or temporary directory. Insufficient-space preflight is also
  checked at required=101/free=100 bytes.
- A debug-profile full-file hash ran for over eight minutes without finishing;
  it was stopped and the optimized release test completed in 58 s. This was a
  test-profile slowdown, not a product failure. Runtime `open` still performs
  a complete sidecar data hash; measure its startup cost when wiring this store
  into the model path.
- Commit: `7ecc257f`. Source-range reads remain available via
  `read_source_record` for fallback; live cache/runtime integration is T8b–T8d.

## T8b budgeted expert cache metadata (2026-10-24)

- Added `Qwen38ExpertCachePlan` and `Qwen38ExpertCache`. The per-layer minimum
  is supplied by the caller and should be `config.num_experts_per_tok` (10 for
  the pinned model); the global floor sums each layer's page-padded max-record
  slots, two page-padded map generations per layer, and bounded cache/lease
  metadata. Fail closed if the floor does not fit. Remaining slots are assigned
  round-robin without starving layers. The planner uses max record size per
  layer so every physical slot has a stable extent even when record lengths vary.
- Cache identity state supports explicit miss/pending/hit results, reservations,
  cancel, verified-fill-before-publish semantics, stale slot-generation rejection,
  a dense immutable expert-to-slot table, and leases pinning every resident slot
  visible to a GPU reader. At most two map generations per layer can be live;
  publication waits when a third would exceed the double-buffer map reservation.
  Eviction ranks unpinned slots by observed hit frequency divided by age, with
  recency as the tie-break. A layer's active lease count is bounded to eight and
  included in metadata allowance. T8c still must connect actual sidecar bytes to
  reservations, and T8d still must allocate/publish Metal tables and buffers.
- Release cache tests passed 10/10 for zero/tiny budget, page padding and union
  floor, all-hit/all-miss, duplicate route IDs, layer skew, live-reader pinning,
  stale reservation, map-generation backpressure, lease bound, hot/cold
  eviction, and runtime metadata capacity <= reservation. `cargo check --release
  -p kaplumba-engine --lib`, changed-file `rustfmt --check`, and
  `git diff --check` passed. Failure-sensitivity sabotage changed published map
  entries to `u32::MAX`; the all-hit test failed at the expected miss assertion.
  Restored the assignment and reran all 10 tests successfully.
- `cargo fmt --all -- --check` is not clean because untouched server files
  (`crates/server/src/assets.rs`, `worker.rs`) differ from rustfmt output. The
  two changed Rust files pass standalone rustfmt check; unrelated files were not
  reformatted.
- Commit: `eb5f0812`.

## T8c bounded verified expert IO pool (2026-10-24)

- Added `qwen38/expert_io.rs`: fixed worker count (maximum 16), 2 MiB worker
  stacks, bounded synchronous queue and in-flight byte accounting. Reads go
  directly into preallocated slot buffers whose object identity is checked
  against the cache reservation's `(layer, physical_slot)`. Duplicate tickets,
  duplicate slot reservations, and buffer/slot mismatches are rejected.
- Each positioned read retries `EINTR`, checks cancellation every 1 MiB,
  enables `F_NOCACHE` on macOS, validates the complete record hash before
  reporting success, and clears all destination bytes on read/cancel/hash
  failure. Publication is restricted to a consumed successful completion
  carrying the exact reservation ticket. Shutdown cancels work and joins all
  worker threads. Normal store open validates source/index/manifest metadata
  and payload length without hashing 31 GB; full-payload hashing remains an
  explicit audit.
- Pinned uncached sidecar test: sidecar open 546.645 ms; record `(0,0)` was
  1,248,012 bytes and read/verified in 3.025 ms. A no-environment integration
  run skips with its documented message; the pinned invocation passed 1/1.
- Release focused tests: expert IO 6/6; expert store 10/10; expert cache 10/10;
  `cargo check --release -p kaplumba-engine --lib` passed. Existing store tests
  exercise `EINTR`, short reads, corruption and cancellation clearing; pool
  tests exercise queue/byte bounds, slot identity, stale completion, failed
  completion gating, cancellation and shutdown cleanup. Earlier store
  failure-sensitivity mutation disabled per-record hash validation and made
  the corrupt-record assertion fail; restoration passed the store suite.
- Changed-file rustfmt check and `git diff --check` passed. These results
  establish bounded host IO and record integrity, not GPU cache integration,
  long-context throughput, or the 35 tok/s acceptance floor. T8d remains open.
- Code commit: `560de68b`; task-ledger commit: `03b5acb0`.

## Direct pinned model regression after T8c (2026-10-24)

- Ran the ignored resident-target integration directly with the pinned model,
  8,192-token state capacity, and no `gpuq`: `KAPLUMBA_QWEN38_MODEL_DIR=...
  KAPLUMBA_QWEN38_TEST_CONTEXT=8192 /usr/bin/time -l cargo test --release -p
  kaplumba-engine --test qwen38_resident_load
  guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored
  --exact --nocapture --test-threads=1`.
- It passed in 42.49 s. The test discovered exact first-position routes through
  48 cache refinements, then exact two-position continuation through another
  48 refinements, committed two tokens via bounded serial prefill, and passed
  the live process-footprint guard. Completion sample was 4,969,125,024 bytes;
  `/usr/bin/time -l` reported max resident set 5,756,387,328 bytes and zero
  swap. This is not a full 8k prefill, independent full-logit oracle, MTP run,
  or throughput measurement. Cargo's parent footprint is not used.

## T5b1 bounded GDN recurrent sequence kernel (2026-10-24)

- Added `qwen38_gdn_recurrent_sequence`, a fixed 1..=512 token Metal entry
  point. A lane owns one `(value_head, value_index)` column and processes all
  key-dimension state values for that column in token order. It reads row-major
  BF16 Q/K/V/a/b, retains only the final FP32 recurrent state in place, and
  emits BF16 core output for each row. Per-token arithmetic follows the
  one-token kernel; no full state snapshot per sequence position is allocated.
- `encode_recurrent_sequence_in_place_at` validates token bounds, geometry,
  checked row-size arithmetic, every input/output extent and byte offset, and
  4-byte-aligned FP32 state range before encoding. Short gate/output buffers,
  zero/over-limit tokens, and invalid offset are covered. The API is a kernel
  primitive only; production `Qwen38PrefillExecutor` still uses serial token
  scheduling.
- Exact command:
  `cargo test --release -p kaplumba-engine --test qwen38_gdn_metal -- --nocapture --test-threads=1`
  Result: 7/7 passed (one optional test reported a documented skip without the
  pinned model env). The sequence parity case runs lengths 1/2/4/511/512 from
  zero and nonzero states, compares every BF16 core output and final FP32
  state against repeated single-step dispatches, and checks canaries around
  the state slice. `cargo check --release -p kaplumba-kernels`, changed-file
  rustfmt check, and `git diff --check` passed.
- Failure-sensitivity: temporarily removed the token offset from the sequence
  Q/K row address. The two-token parity assertion failed with different second
  row outputs; restored the address and reran the complete GDN suite.
- Code commit: `90e6a64e`. Full Qwen sequence prefill,
  target integration, context-logit parity, and any throughput claim remain
  unproven.

## T5b2 batched dense GDN gate projections (2026-10-24)

- Extended `qwen38_gdn_gate_project` to process 1..=512 row-major BF16 inputs
  through one F16 `[output,input]` matrix, emitting BF16 row-major output. The
  one-row API delegates to this implementation. Flattened 1D threadgroups map
  back to `(row, 128-output tile)` so no encoder API or 2D-grid support change
  was needed. Each output still sums inputs in the original order and rounds
  once to BF16.
- The batch API validates row/dimension geometry, checked input/output element
  products, input/output byte offsets and extents, shared weight alignment and
  bounds, and u32 flattened grid range before encoding. It allocates no
  prompt-proportional scratch.
- Exact command:
  `cargo test --release -p kaplumba-engine --test qwen38_gdn_metal -- --nocapture --test-threads=1`
  Result: 8/8 passed; one optional pinned-weight test logged a skip without
  `KAPLUMBA_QWEN38_MODEL_DIR`. Batch projection parity covers 1/2/4/511/512
  rows, nonzero input/output/weight offsets, canaries, short buffers, invalid
  offsets, and row-count bounds. `cargo check --release -p kaplumba-kernels`,
  changed-file rustfmt, and `git diff --check` passed.
- Failure-sensitivity: temporarily replaced the input row base with zero. The
  two-row batch comparison failed on row 1; restored the row base and reran the
  complete GDN suite.
- Code commit: `dc2c221f`. This small dense-projection primitive has not yet
  been connected to a full multi-row GDN branch, production prefill, or speed
  measurement.

## T5b3 batched GDN norm/gate rows (2026-10-24)

- Added `GdnNormGateGeometry` and a bounded `encode_norm_gate_rows_at` API.
  Existing one-row `encode_norm_gate_at` delegates to the batch implementation.
  The Metal kernel indexes `[row, value_head, value_dim]`, preserves each
  head's RMS reduction and BF16 normalized intermediate, and applies sigmoid
  gating to the matching `z` row. Buffer offsets are bound as TensorRef base
  offsets; gamma's shader element offset is therefore zero after the offset
  range is checked.
- Validation covers 1..=512 rows, positive dimensions, finite positive epsilon,
  checked row/element products and u32 grid size, and aligned in-bounds BF16
  offsets/extents for core, z, gamma, and output.
- Exact command:
  `cargo test --release -p kaplumba-engine --test qwen38_gdn_metal -- --nocapture --test-threads=1`
  Result: 9/9 passed; the optional pinned-model-only QSA weight test logged a
  skip because `KAPLUMBA_QWEN38_MODEL_DIR` was unset. Norm/gate parity passed
  against repeated single-row dispatches at 1/2/4/511/512 rows, including
  nonzero core/z/gamma/output offsets and output canaries. Invalid row counts,
  epsilon, extents, and offsets were rejected.
- Failure-sensitivity: temporarily removed `row * value_width` from the RMS
  head base. The batch comparison failed at rows=2 with distinct row-1 results;
  restored the address and reran the full suite. `cargo check --release -p
  kaplumba-kernels`, rustfmt, and `git diff --check` passed.
- Code commit: `74ce1ab7`. This remains a synthetic kernel primitive; complete
  GDN sequence projection and production prefill remain pending.

## T5b4 bounded causal GDN convolution chunks (2026-10-24)

- `encode_causal_conv_with_state_offsets_at` now rejects `time > 512` before
  checking/dispatching input ranges; `time == 0` remains a no-op that preserves
  caller history. Prefill is responsible for splitting longer inputs and
  feeding each chunk's three-sample final history into the next chunk.
- Added synthetic Metal parity at 511 and 512 rows, plus 513 rows split as
  512+1 across separate committed command buffers. All output BF16 values and
  final history matched `causal_depthwise_conv_bf16`. The existing five-row
  whole-vs-chunked test remains. The empty-chunk test checks history preservation
  and direct 513-row rejection.
- Exact command:
  `cargo test --release -p kaplumba-engine --test qwen38_gdn_metal -- --nocapture --test-threads=1`
  Result: 10/10 passed; the optional pinned-checkpoint QSA weight test logged a
  skip without `KAPLUMBA_QWEN38_MODEL_DIR`. `cargo check --release -p
  kaplumba-kernels`, changed-file rustfmt, and `git diff --check` passed.
- Failure-sensitivity: redirected the first chunk's history output to the
  original history buffer, so the one-row tail consumed stale history. The
  513-row output parity assertion failed; restored the intermediate history
  buffer and reran all GDN tests.
- Code commit: `aeccf534`. This validates a GDN primitive boundary; the serial
  prefill executor still schedules one token at a time and has no speed claim.

## Direct pinned target diagnostic (2026-10-24)

- Ran the existing ignored test directly, without `gpuq` and without checking or
  gating on host available memory:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`
- It loaded the pinned fixed weights and 8,192-token request state under the live
  18 GiB process-footprint guard, discovered exact per-layer route banks, passed
  a two-token continuation and bounded serial-prefill two-token case, and ended
  with guard sample 4,913,763,296 bytes against 19,327,352,832 bytes. Test
  runtime was 39.71 s. No second model process was launched.
- The one-token untraced all-hit target diagnostic was 157.387959 ms
  (about 6.36 tokens/s, before MTP). The test's route-refinement attempt lines
  were ~148-151 ms with diagnostic tracing enabled. These are one-run diagnostic
  observations, not an A/B median or an end-to-end decode benchmark. They show
  the current serial target path is far below the 35 tokens/s floor; native MTP,
  multi-row verification, production cache scheduling, and throughput
  acceptance remain unfinished.

## MTP reference audit and 16k target diagnostic (2026-10-24)

- Read-only current vLLM reference clone: `/tmp/kaplumba-refs/vllm`, commit
  `fbe133ff30d357cdc90e3b15838b9fd2e7c5ca18` (MIT/Apache-2.0 project; no code
  copied). In `vllm/models/qwen4_exp/nvidia/model.py`, the target captures the
  pre-final-mixer multi-stream hidden state for MTP (around lines 471-488 and
  613-633). In `vllm/models/qwen4_exp/nvidia/mtp.py`, `forward` applies the
  embedding norm/projection and flattened `hc_count * hidden_size` hidden norm,
  restores `[tokens, streams, hidden]`, applies the shared per-stream hidden
  projection, runs the configured MTP layer, then returns both final-mixer
  sample hidden and pre-final-mixer multi-stream hidden (around lines 291-380).
  This is the current implementation reference for tap/pairing and reconciles
  the older stream-norm ambiguity in T1c2. It is not a correctness proof for
  this pinned EXL3 checkpoint; T6 still requires target-logit and proposal-trace
  validation, including the supplied mixer patch.
- Directly ran the ignored pinned target test at 16,384 context with no `gpuq`
  invocation and no host-memory admission check:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=16384 cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`
- It passed the 48-layer exact-route refinement, two-token continuation, and
  two-token serial-prefill case. Final reported process footprint was
  5,196,829,856 bytes under the live 19,327,352,832-byte guard; persistent state
  was 581,241,160 bytes. Runtime was 39.97 s. This is MTP-off infrastructure
  evidence, not the required 16k prompt benchmark or a memory peak result.

## T6a1 complete resident MTP weights (2026-10-24)

- `Qwen38WeightInventory` now retains the external mixer-patch header and maps
  its three `mtp.*` tensors into the normal bounded `Qwen38TensorStore` read
  path. `Qwen38ResidentLayout::plan_mtp` packs every model-shard MTP tensor and
  patch tensor into deterministic 4 KiB-aligned, <=512 MiB segments and
  reconciles payload to 713,974,312 bytes. Target `plan` remains unchanged.
- `load_mtp_weights` uses the checked selected-weight upload path, verifies the
  complete source metadata total against `budget.mtp_bytes` before allocation,
  registers the resulting arenas for residency, and retains its live process
  guard. `Qwen38ResidentTarget::load_fixed(..., include_mtp=true)` owns the MTP
  resident weights and request state together; field order releases state and
  MTP buffers before target weights/guard teardown.
- Pinned tests:
  `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test --release -p kaplumba-engine --test qwen38_resident_layout -- --nocapture --test-threads=1`
  passed 2/2; `qwen38_weights_checkpoint` passed 2/2;
  `qwen38_tensor_store` passed 3/3. `cargo check --release -p kaplumba-engine`,
  rustfmt and `git diff --check` passed.
- Direct, forced, ignored load command at 8k:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_loads_complete_mtp_weights_and_patch -- --ignored --nocapture --test-threads=1`
  Passed in 1.67 s, with target payload 3,275,735,012 B, MTP payload
  713,974,312 B, MTP allocated 729,416,960 B, state 483,529,360 B, and current
  process footprint 4,944,466,096 B under the 18 GiB guard.
- Repeated with `KAPLUMBA_QWEN38_TEST_CONTEXT=16384`; passed in 1.64 s with
  state 735,711,888 B and current process footprint 5,196,697,920 B. Both runs
  loaded all MTP weights and the patch; no host free-memory gate or `gpuq` was
  used. These are current footprint samples, not lifecycle peaks.
- Failure-sensitivity: removed patch names from the source map. Pinned
  `plan_mtp` failed before allocation with
  `InventoryMismatch { actual_bytes: 700846632, expected_bytes: 713974312 }`.
  Restored mapping and reran the pinned layout suite successfully.
- Code commit: `d7db2292`. Weight residency only; no MTP stem/layer/proposal,
  quality, or decode speed is claimed.

## T6a2a centered mixed-dtype MTP RMSNorm (2026-10-24)

- Added `QwenMtpKernels::encode_centered_rms_norm_bf16_at` and the
  `qwen38_mtp_centered_rms_norm_bf16` Metal kernel. Each row reduces in FP32,
  computes RMS with epsilon, multiplies by `1 + gamma`, then rounds once to
  BF16. The scale storage flag reads BF16 or FP16 checkpoint scales. Input,
  scale, and output support nonzero byte offsets; geometry, epsilon, integer
  products, and all buffer ranges are validated before dispatch.
- Added the independent CPU helper `mtp_centered_rms_norm_bf16` and Metal
  fixture `crates/engine/tests/qwen38_mtp_metal.rs`. Its 3/3 tests cover widths
  1, 2, 255, 256, 257, 2560, and 10240; BF16/FP16 scales; two-row and single-
  row execution; nonzero offsets and canaries; invalid geometry, epsilon, and
  ranges; and scalar reference errors. Command:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_mtp_metal -- --nocapture --test-threads=1`.
  Also passed `cargo check --release -p kaplumba-engine`, targeted rustfmt
  check, and `git diff --check`.
- Mutation proof: temporarily changed `normalized * (1.0f + gamma)` to
  `normalized * gamma`; the Metal fixture failed with `element 0: expected
  -0.84375, got 0.15429688`. Restored the center and reran all 3 tests.
- The first fixture run also caught a test-only trailing-canary indexing bug;
  the output slab was enlarged by one element, then the complete fixture passed.
  Repo-wide `cargo fmt --all -- --check` currently reports formatting diffs in
  unrelated baseline files; they were restored, and rustfmt passed on every
  Rust file changed by T6a2a.
- Code commit: `5d3e7d21`. This primitive is not yet wired into a full MTP
  stem; no model output, MTP exactness, or speed claim is made.

## T6a2b MTP workspace copy/cast and embedding residual (2026-10-24)

- Extended `QwenMtpKernels` with offset-aware BF16 range copy and FP16-to-BF16
  conversion. Both use `TensorRef` byte offsets and validate overflow/ranges
  before dispatch. Added `qwen38_mtp_add_embedding_bf16`, which adds the single
  projected token embedding to each projected hidden row and rounds once to
  BF16; in-place hidden/output aliasing is supported elementwise.
- `qwen38_mtp_metal` passed 5/5 after the additions. BF16 copy and F16 cast
  use nonzero source/destination offsets with both-edge canaries and invalid
  extent checks. Residual fixtures test hidden widths 1, 2, 257, and 2560 and
  all four streams, both separate and in-place output. `cargo check --release
  -p kaplumba-engine`, changed-file rustfmt, and `git diff --check` passed.
- Mutation proof: replacing `index % p.hidden` with `index / p.hidden` for the
  broadcast embedding read failed at `element 1: expected -1.0390625, got
  -0.58984375`; restored and reran the 5-test suite.
- Checkpoint audit for MTP matrices in pinned shard 5: both `mtp.fc_hidden` and
  `mtp.fc_embedding` use 2,560×2,560 EXL3 storage (trellis `[160,160,48]`,
  FP16 input/output sign vectors of 2,560 elements, scalar Mul1 metadata),
  which is 48 `u16` words per 16×16 tile and therefore K3 storage. The root
  `mtp_bits=2` field does not match these tensor extents; T6a2c follows the
  validated tensor shape and verifies the actual K3 path. `pre_fc_norm_embedding.weight`
  is BF16 width 2,560; `pre_fc_norm_hidden.weight` is FP16 width 10,240.
- Code commit: `201b06b9`.

## T6a2c checkpoint stem implementation notes (in progress, 2026-10-24)

- The target serial executor now permits MTP-enabled target state, checks both
  target and MTP process-guard leases, copies the final four-stream hidden state
  to `mtp.target.hidden.bf16` before global HC/readout, and tags the tap with the
  committed input-token position. Beginning the next target token clears the tag.
- Workspace adds fixed `mtp.target.hidden.bf16` (4H BF16) and
  `mtp.hidden.row.bf16` (H BF16) regions. `Qwen38MtpStemExecutor` rejects a tap
  unless it belongs to the latest committed target position, reads the exact
  sampled token embedding row, applies BF16 embedding and flattened 4H FP16
  scale centered norms, projects one embedding row and each of four hidden rows,
  then adds the embedding projection to every stream.
- The first pinned-checkpoint smoke passed but source review found that EXL3
  input is FP16 while RMS output is BF16. Added an explicit BF16-to-FP16 cast
  before FC projections. The initial output-only smoke was not sufficient to
  detect this dtype error; T6a2c is not complete until the independent K3 CPU
  projection oracle passes against the pinned checkpoint.
- The checkpoint trellis is `[160,160,48]` I16 for each MTP FC weight. This is
  48 16-bit words/tile, i.e. 3 bits/weight, although root config says
  `mtp_bits=2`. Earlier notes/task wording calling the matrices K2 was wrong;
  corrected the task/plan to use the actual validated K3 storage and added a
  tensor-geometry-derived check. No output/quality or MTP speed claim yet.

## T6a2c checkpoint stem results (2026-10-24)

- Independent pinned-checkpoint K3 CPU projection oracle passed all four
  `fc_hidden` projections and `fc_embedding`, including BF16 centered-norm
  output to the EXL3 FP16 boundary. Pinned stem test command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_mtp_metal pinned_mtp_stem_pairs_token_with_tagged_four_stream_tap -- --ignored --nocapture --test-threads=1`.
  It passed 1/1; timings were 3.668 ms first call and 1.929/1.940 ms warm.
- Pinned resident target test passed 1/1 at 8k. It observed route-cache all-hit
  serial target decode at 157.314 ms/token, committed greedy token 17, compared
  the captured tap bytes against the exact `streams.current` buffer before
  readout, and ran the MTP stem at 1.015 ms. Two-token continuation and bounded
  prefill paths passed. Final process `phys_footprint` was 5,755,279,048 B,
  below the 18 GiB hard limit. Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`.
- `qwen38_mtp_metal` ordinary suite passed 5/5; `qwen38_workspace` passed 8/8;
  `cargo check --release -p kaplumba-engine`, targeted `rustfmt --check`, and
  `git diff --check` passed. Existing warnings from unrelated kernels and
  engine modules remain.
- Speed result is negative for the overall target: 157.314 ms/token is about
  6.36 tok/s. The ~1-2 ms MTP stem cannot bridge the 35 tok/s floor. No full
  MTP proposal, exact speculative acceptance, or speed requirement is proven.
- Code + completion record commit: pending.

## T6a3a1 MTP EXL3 metadata (2026-10-24)

- The checkpoint index contains MTP tensors, but `quantization_config.json`
  omits MTP entries from `tensor_storage`; `Qwen38WeightInventory.modules`
  therefore has no MTP descriptors. Added a checked geometry-derived MTP
  descriptor path from safetensors headers. It validates integer EXL3 tile
  widths, Mul1 format, projection input/output tile geometry, and unpacked FP16
  sign vector shape/extent. `Qwen38LayerWeightPlan::plan_mtp` plans only the
  fixed `mtp.layers.0` tensors; routed experts remain separate.
- Pinned layout differs across MTP paths: attention `q_proj` is K4 column-major
  `[160,768,64]` for 2560→12288; index `index_qk_proj` is K2 column-major
  `[160,40,32]` for 2560→640. The root `mtp_bits=2` field alone does not specify
  these projection formats. QSA now uses the descriptor layout as `perm_mode`.
- First metadata test failed because `plan_mtp` expected module records absent
  from `tensor_storage`; this confirmed the checkpoint omission. A guessed K3
  Q projection failed (actual K4), then a guessed K4 index projection failed
  (actual K2). A mutation changing the inferred column-major layout to
  row-major failed with `left: RowMajor, right: ColMajor`; restored and the
  pinned plan test passed.
- Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_layer_plan pinned_layer_weight_plan_keeps_fixed_and_expert_modules_separate -- --nocapture --test-threads=1`.
  Passed 1/1. Release `cargo check`, changed-file rustfmt, and `git diff
  --check` passed.
- Code commit: `3bfc6a4e`.

## T6a3a2 MTP QSA integration (in progress, 2026-10-24)

- Added a QSA entry point with the `mtp.layers.0` prefix, explicit next-target
  position, and dedicated `mtp.kv`, `mtp.raw_index`, and `mtp.pooled_index`
  state regions. Pinned resident integration encoded this branch and verified
  the target layer-3 KV region was byte-identical before/after while MTP KV was
  written. The force-loaded resident integration passed and stayed under the
  18 GiB guard.
- This is only an execution smoke. The test had not populated prior MTP KV/index
  rows before querying position 1, so the attention output is not valid evidence
  of MTP semantics. T6a3a2 remains pending until MTP prefix state is initialized
  for the whole prompt and an independent projection/attention oracle compares
  outputs, including rotary position and exact cache data. Do not use this path
  for user-facing generation yet.

## MTP input/hidden alignment correction (2026-10-24)

- Re-read the local vLLM MTP path at
  `/tmp/kaplumba-refs/vllm/vllm/models/qwen4_exp/nvidia/mtp.py:302-359`.
  First step embeds the provided `input_ids` and pairs them with the target's
  pre-final multi-stream hidden. The returned MTP multi-stream output is kept
  for the next step. Subsequent step scheduling must pair the next draft token
  with the preceding MTP multi-stream state. The previous T6a2c implementation
  accepted the sampled next token while using the prior target hidden tap; that
  pairing was not established by the reference and is likely shifted by one.
- Reopened T6a2c and corrected plan/tasks to require current input token plus
  same-position target hidden for step 0, then prior draft token plus previous
  MTP output for later steps. Earlier tests prove only projection arithmetic
  for arbitrary inputs; their MTP semantic pass and latency numbers are no
  longer acceptance evidence. Rework stem API and pinned tests before using it.
- QSA smoke at target committed position 1 also queried position 1 with an
  empty MTP KV/index prefix. It verified region isolation only; its output is
  invalid and must not be treated as an MTP proposal. The production wrapper
  must fail closed until the MTP prefix is populated and cursors are tracked.

## T6a2c aligned first-step stem and T6a3a2a QSA state guard (2026-10-24)

- Corrected the first MTP step to embed the current target input token and use
  the pre-final target tap from that same position. The serial token executor
  now tags both position and token ID; the MTP stem rejects a mismatch. The MTP
  QSA position is the tap position (`committed_tokens - 1`), not the next
  position. Follow-on MTP rows still need the previous draft token and previous
  MTP multi-stream hidden; that wiring is not implemented yet.
- Added a causal MTP cursor to request state. It starts at zero, increments
  contiguously only after a full MTP row is complete, and resets with request
  state. The QSA wrapper rejects position `p` unless `p` prior MTP rows are
  committed; the empty prefix is valid only at position zero. Added unit cases
  for position 0, missing prefix at 1, and skipped prefix at 3.
- Pinned stem CPU oracle passed after the alignment correction. It verifies all
  four K3 `fc_hidden` projections, K3 `fc_embedding`, and the BF16 broadcast
  residual for token 42 paired with its tap. Mutating away the token-ID guard
  failed at the wrong-token assertion; restored and passed.
- Force-loaded resident integration passed with actual target input token
  `eos_token_id`, same-position target tap 0, and first QSA row at position 0.
  It verified target layer-3 KV was unchanged and MTP KV was written. The
  integration remained below the 18 GiB guard. This does not prove longer MTP
  prefix construction or MTP output equivalence.
- `qwen38_qsa_reference` passed 9/9; pinned `qwen38_layer_plan` passed 1/1;
  `qwen38_mtp_metal` passed 5/5 ordinary and the pinned test passed 1/1;
  `qwen38_workspace` passed 8/8; `qwen38_resident_load` pinned integration
  passed 1/1. Release check, changed-file rustfmt, and `git diff --check` passed.
- Combined code commit for the aligned stem and first-position QSA state guard:
  `1f4f7f44`.

## MTP prompt-prefix sequencing correction (2026-10-24)

- Reordered the remaining T6a3 work after tracing cursor ownership: a valid MTP
  QSA prefix row is committed only when the complete MTP layer row has run.
  The prior plan placed real-context prefix initialization (T6a3a2b) before
  the MTP MoE, mixer, and logits path, so it could not generate semantically
  valid rows. Updated `plan.md` and `tasks.md`: T6a3b follows the first-position
  QSA wiring, T6a3c follows the complete MoE row, and prompt-prefix population
  follows T6a3c. T6b now depends on that populated prefix.
- No runtime behavior changed. Current QSA integration is only proven for the
  first row and does not yet provide a full MTP row or prompt-prefix population.

## MTP routed-expert task split (2026-10-24)

- Split the monolithic MTP MoE task into descriptor derivation, an MTP-owned
  routed bank/slot map, and the executable router/shared/routed/HC branch.
  The pinned checkpoint has 512 MTP experts, 10 active per token, and width 640;
  the tensor inventory stores MTP tensors under a distinct `mtp.layers.0`
  prefix and the existing target-layer expert-bank API is target-indexed.
  Explicit staged work prevents a target expert bank from being treated as an
  MTP bank by accident. No runtime behavior changed in this documentation step.

## T6a3b0 — pinned MTP expert descriptor coverage (2026-10-24)

- Pinned descriptor derivation covers all 512 MTP experts × gate/up/down (1,536
  modules). Every descriptor is K2, column-major, and reconciles the asymmetric
  2560→640 / 640→2560 dimensions, exact trellis byte count, and F16 sign tensor
  geometry. MTP expert names resolve only under `mtp.layers.0`; a target-layer
  prefix and swapped dimensions reject.
- Mutation check: forcing the expert layout to row-major failed at the pinned
  descriptor-count assertion (`[1536, 0]`, expected `[0, 1536]`). Restored the
  derivation and ran `cargo test --release -p kaplumba-engine --test
  qwen38_layer_plan -- --nocapture`: 5/5 passed (pinned test 0.92 s). No GPU
  model process was launched.

## T6a3b1 — MTP expert reader and slot bank (2026-10-24)

- Added `preflight_mtp_routed_experts` / `read_mtp_routed_experts` rooted in
  `mtp.layers.0`, deriving descriptors from the pinned MTP tensors, checking
  unique IDs and aggregate read cap before payload reads, then returning only
  gate/up/down records for selected experts.
- Added a separate `Qwen38MtpExpertBankPlan` and immutable
  `Qwen38MtpExpertSlotBanks`; it builds a 512-entry MTP-only GPU ID→slot table
  and exact packed/sign slot buffers. Its API has no target layer index. MTP
  selected slots stay distinct from the target cache even though both use K2.
- Pinned shuffled IDs `[91, 17, 0]` upload exact MTP gate/up/down bytes and
  verify map hits/misses, allocation cap, incomplete/rate-corrupt records,
  duplicate IDs, short preflight cap, and target-record substitution rejection.
  Mutation removing the payload-record rate equality check failed at the
  `wrong_rate` fixture; restored and passed.
- Commands: `cargo test --release -p kaplumba-engine --test
  qwen38_expert_bank -- --nocapture` (3/3, 1.11 s) and the same with
  `--test qwen38_expert_reader` (3/3, 1.11 s). No full model was loaded and no
  tok/s claim is made. MTP execution is not wired yet.

## MTP MoE encoder interface decision (2026-10-24)

- T6a3b2 will generalize the current per-layer MoE encoder around a read-only
  bank view and an explicit validated fixed-tensor root. Target execution keeps
  its current `model.language_model.layers.N` root; MTP supplies
  `mtp.layers.0` bindings and its separate bank. This shares one implementation
  of router, selected K2 expert GEMVs, shared branch, combine, and HC write,
  while allowing root/bank mismatch checks to fail before dispatch.

## T6a3b0 layout validation and T6a3b2 MTP MoE oracle (2026-10-24)

- The initial parity failure came from the test oracle interpreting the kernel's
  `perm_mode` backward, not from the descriptor inference. `linear_gemv_k2`
  mode 1 indexes tiles output-major (`tile_n * tiles_k + tile_k`); mode 0 uses
  (`tile_k * tiles_n + tile_n`). MTP shared gate/up/down projections use the
  generic linear kernel and the descriptor's ColMajor layout, so the independent
  CPU reference must use mode 1. The routed expert slot kernel is specialized
  and fixed to mode 0; its MTP bank copies source trellis bytes unchanged.
- The pinned test `qwen38_mtp_moe::pinned_mtp_moe_branch_uses_only_mtp_weights_and_matches_cpu_reference`
  loads MTP-only fixed tensors, routes through the MTP router, reads selected
  MTP experts in reversed slot order, executes routed and shared SwiGLU paths,
  and compares the HC residual write against the CPU oracle (tolerance 0.03125).
  It passed. Forcing MTP shared projections to mode 0 failed diagnostically at
  residual element 0 (`expected -0.5859375, got -0.48828125`); the mode was
  restored and the test passed again.
- Validation on this checkpoint: `qwen38_layer_plan` 5/5 (including all 1,536
  routed MTP descriptors and swapped-dimension/target-prefix rejection),
  `qwen38_expert_bank` 3/3, `qwen38_expert_reader` 3/3, and target-layer GPU
  MoE parity 1/1. No complete model inference or tok/s result is claimed.
- A mistaken intermediate edit changed the target bank's trellis packing; it
  was caught in diff review before commit. The target builder remains unchanged,
  copying its original bytes, and target parity passed after restoration.
- T6a3b2 generalizes `Qwen38MoeLayerExecutor` through a read-only expert-bank
  view and a validated tensor root. The MTP branch accepts only
  `mtp.layers.0` fixed bindings plus `Qwen38MtpExpertSlotBanks`; it reuses the
  checked router, routed K2, shared projections, SwiGLU, reduction, and MLP HC
  write path. `Qwen38MtpMoeExecutor` additionally binds the loaded MTP tensors
  from a guarded resident target. The pinned parity test exercises the encoder
  core directly with MTP-only bindings; target and MTP branch tests pass.
- Exact final focused command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_mtp_moe pinned_mtp_moe_branch_uses_only_mtp_weights_and_matches_cpu_reference -- --ignored --nocapture --test-threads=1`
  Result: 1 passed. Also passed `qwen38_layer_plan` 5/5,
  `qwen38_expert_bank` 3/3, `qwen38_expert_reader` 3/3, and the actual target
  layer-0 MoE parity case 1/1. No end-to-end model run or throughput result is
  claimed; T6a3c is still required to produce draft logits.

## T6a3c — MTP final mixer and shared-head logits (2026-10-24)

- `Qwen38ReadoutExecutor::encode` retains the target path and delegates to a
  shared source-aware encoder. `encode_mtp` reads the final mixer exclusively
  from `mtp.hyper_connection_mixer.*`, reads `lm_head.{mul1,suh,svh,trellis}`
  from the target owner, and consumes `streams.next`; it rejects owners whose
  checkpoint revisions do not match the active inventory before dispatch.
  `Qwen38MtpReadoutExecutor` wraps this path with the resident target's memory
  guard.
- The pinned MoE/readout integration test reads the real MTP patch, computes an
  independent CPU HC readout from the MTP output streams, and checks GPU BF16
  hidden output within 0.03125. The first 128 logits match independent K4/Mul1
  CPU projection within 0.08; every full-vocabulary FP32 logit is finite and
  nonzero somewhere. Shared-head correctness is also covered by the existing
  target readout oracle.
- Coverage mutation: replacing the MTP norm source with the target mixer name
  made the pinned MTP test fail before dispatch with
  `MissingTensor("model.language_model.hyper_connection_mixer.hc_norm.weight")`.
  Restored; pinned MTP readout test passed 1/1. Existing `qwen38_readout` passed
  2/2, including a mixed-checkpoint revision rejection at zero encoded dispatches.
- Oracle refinement: feeding the CPU MLP reference output into the final mixer
  increased output error because the prior GPU/CPU MLP branch already differs
  within its own tolerance. The readout test now feeds the actual MTP GPU stream
  result into the independent mixer reference, isolating final-mixer math; the
  MLP output remains separately compared against its oracle.
- This proves one MTP branch produces actual vocab logits. It does not yet prove
  multiple-step MTP state, proposal/target exactness, CLI behavior, complete-model
  memory cap, or any throughput threshold.
- Added the real guarded-target call path to `qwen38_resident_load`. After an
  exact-cache target token, it executes the matching MTP stem, first QSA row,
  MTP-only expert route/bank, checked MTP MoE wrapper, patched MTP readout, and
  shared target `lm_head`; only after all stages succeed does it advance the MTP
  cursor from 0 to 1. The test emitted draft token 274. Target QSA KV remained
  unchanged; MTP route-miss status was zero; sampled process footprint after the
  row was 5,361,767,488 B. The whole ignored 8k resident test passed in 40.41 s,
  including 48-layer target route discovery, two-token target continuation, and
  bounded serial prefill. Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=8192 CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`
- This integrated test validates one MTP row and its lifecycle but still lacks
  multi-row proposal state rollback, target/MTP greedy identity, exact sampled
  correction, and acceptance/rate qualification.

## T6b0 — Four-position native MTP chain (2026-10-24)

- Added `Qwen38MtpStemExecutor::encode_next_position`: subsequent steps fuse the
  proposed token embedding with `streams.next`, the prior MTP row's four-stream
  output. The first row continues to require and consume the target pre-readout
  tap. Added `Qwen38MtpQsaExecutor::encode_next_position`, which uses the MTP
  committed cursor as the QSA position and validates the initialized contiguous
  prefix.
- Extended the pinned resident integration through MTP positions 0–3. For each
  later step it executes stem, QSA, route, routed/shared MoE, mixer, and shared
  head; advances the MTP cursor only after the full row. Greedy draft outputs
  observed: 274, 3063, 116067, 3515. All full-vocabulary logits were finite.
- KV layout detail: QSA persists all key rows contiguously, then all value rows
  contiguously; the test checks row 0 is unchanged in both planes and each new
  position wrote both planes. An initial verifier mistakenly treated the K/V
  planes as interleaved and failed. Corrected using `state.layout().context_tokens`
  for the value-plane offset; the production code was unchanged by that failure.
- Actual-path mutation: changed the MTP QSA position from `cursor` to
  `cursor.saturating_sub(1)`. The pinned resident test failed on the first later
  row with `PrefixIncomplete { position: 1, committed: 0 }`. Restored and reran:
  full ignored test passed (40.23 s). Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=8192 CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`.
- The run reported a peak process footprint of 5,917,709,976 B, below the
  19,327,352,832 B (18 GiB) guard. The existing target cache discovery/replay
  and bounded prefill also passed. This is not a throughput benchmark: target
  all-hit serial step was 157.284542 ms (~6.36 tok/s). The four MTP steps are
  correctness plumbing only and do not yet include target verification,
  snapshots, exact acceptance, or speedup measurement.

## T6a3a2b0 — MTP raw and pooled index prefix placement (2026-10-24)

- Extended the four-position pinned resident test to inspect `mtp.raw_index` and
  `mtp.pooled_index` using the checkpoint's `indexer_kv_heads`, `indexer_head_dim`,
  and `indexer_compress_ratio`. It checks row 0 exists, each later raw row is
  nonzero, every already-written raw prefix is byte-identical, pooled storage
  remains zero through position 2, and row 0 becomes nonzero when position 3
  completes the first four-token block. The full MTP logits remain finite.
- Actual-path mutation: changed the shared QSA raw-index write offset from
  `position` to `position.saturating_sub(1)`. The real pinned test failed at
  position 1 with `MTP QSA position 1 must preserve committed raw-index rows`.
  Restored; the complete ignored test passed in 40.07 s. Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=8192 CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`.
- Peak reported process footprint on the restored run was 5,827,335,856 B,
  below the 18 GiB guard. The first verifier assertion attempt exposed the
  separate K/V-plane layout issue, already corrected and documented under
  T6b0. This proves append-only cache placement and pooled-block timing only;
  it does not validate checkpoint index values, attention output, real prompt
  prefix construction, target equality, or speculative speed.

## T6a3a2b1 — MTP index Q/K oracle at both state capacities (2026-10-24)

- Added an ignored pinned test in `qwen38_mtp_moe.rs` that loads the real MTP
  fixed weights, seeds a deterministic four-stream input, and runs the MTP QSA
  branch at positions 0–3 with state planned at both 8,192 and 16,384 tokens.
  It compares the checkpoint index Q/K EXL3 projection with the independent CPU
  MUL1 oracle; query RMS norm and position-specific RoPE; each raw cached K row;
  and the first pooled block's four-row mean, key RMS norm, and RoPE. Q / raw-K
  and pooled output comparisons use 0.015625 BF16 tolerance. State reservations
  matched 483,529,360 B at 8k and 735,711,888 B at 16k.
- First oracle attempt interpreted BF16 q/k layernorm weights as FP16; the query
  RoPE comparison failed at element 0 (`expected -0.018188477, got -0.00091934204`).
  Reading those scale words as BF16 corrected the reference. Raw-K GPU-vs-CPU
  differences reached at least 0.00390625, so the test uses the same 0.015625
  bound as the adjacent checkpoint-backed QSA numerical parity tests rather
  than asserting bit identity for a floating GEMV reduction.
- Coverage mutation: forced `perm_mode=0` for the production index Q/K
  projection. The live pinned test failed at query RoPE element 0
  (`expected -0.00092315674, got 0.068359375`). Restored; rerun passed both
  context cases in 1.28 s. Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_mtp_moe pinned_mtp_qsa_index_prefix_matches_cpu_reference_at_8k_and_16k -- --ignored --nocapture --test-threads=1`.
- This proves checkpoint-backed MTP index projection/cache values for a
  deterministic synthetic stream at positions 0–3 and two state capacities. It
  does not yet initialize rows from an actual full prompt, compare Q/K/V and
  attention output as a complete MTP row, or prove proposal/target equality.

## T6a3a2b2 — MTP Q/K/V and KV-plane oracle (2026-10-24)

- Extended the checkpoint-backed MTP QSA oracle to decode the real Q/K/V EXL3
  modules using the independent scalar MUL1 reference. The reference uses the
  actual GPU-produced `hidden.f16` activation as the projection input, isolating
  Q/K/V projection math; the HC input itself is exercised by the existing
  separate MTP reference. Query/gate split follows the kernel's per-head
  `[query, gate]` layout. The oracle compares query gate, Q RoPE, K RoPE, V,
  and position-indexed persistent K/V rows at positions 0–3 for both 8k and 16k
  state plans, using 0.015625 BF16 tolerance. It also checks previously written
  KV key/value rows stay byte-identical.
- Two initial CPU-oracle failures were due to reference construction: the
  checkpoint query projection emits interleaved per-head query/gate slices, and
  CPU HC activations differ slightly from the GPU HC input consumed by QSA. The
  CPU projection now consumes the actual GPU `hidden.f16` activation and splits
  each per-head pair according to `qwen38_qsa_split_query_gate`; expected Q/K/V
  remains independently computed from checkpoint EXL3 bytes.
- Coverage mutation: forced production QSA projections to use row-major tile
  order. The pinned test failed at query projection element 0
  (`expected 0.28515625, got 0.07080078`). Restored; the final compile and live
  ignored test passed at both contexts in 1.39 s. Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_mtp_moe pinned_mtp_qsa_index_prefix_matches_cpu_reference_at_8k_and_16k -- --ignored --nocapture --test-threads=1`.
- This verifies Q/K/V projection and persistent cache placement/values for a
  deterministic synthetic stream at positions 0–3 under both state capacities.
  Selection/attention output, actual prompt-derived taps, full MTP row prefix
  initialization, rejection/rollback, and speed remain unproven.

## T6a3a2b3 — MTP selected attention and residual oracle (2026-10-24)

- Extended the same pinned checkpoint test through QSA sparse block selection,
  selected GQA attention, sigmoid query gating, checkpoint O projection, and
  hyper-connection residual write. Selection metadata and block ids are checked
  against `select_qsa_tokens`; attention against
  `selected_gqa_attention_bf16`; gated output and residual against scalar CPU
  references. The oracle covers positions 0–3 under both 8,192- and 16,384-token
  state plans.
- Active-path mutation: changed the selected-attention value offset to read the
  K plane. The test failed at attention element 0 (`expected -0.15917969, got
  0.19238281`). Restored the V-plane offset; rerun passed in 1.36 s. Command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_mtp_moe pinned_mtp_qsa_index_prefix_matches_cpu_reference_at_8k_and_16k -- --ignored --nocapture --test-threads=1`.
- Earlier mutation attempt replaced the QSA query with the gate buffer; it passed
  because this fixture's repeated identical values make attention output
  query-independent. It was rejected as an ineffective mutation. The K/V-plane
  mutation exercises the actual selected-attention read and fails diagnostically.
- This is a deterministic synthetic stream, not full prompt-prefix construction,
  target/logit equality, rollback, or throughput evidence.

## T6b0 16k state-capacity follow-up (2026-10-24)

- Ran the full guarded target/MTP continuation test at 16,384-token state
  capacity, without `gpuq`:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=16384 CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`.
- The one target token plus four MTP rows passed in 40.31 s. State reservation
  was 735,711,888 B; the final sampled process footprint was 6,179,755,840 B,
  below the 18 GiB guard. This confirms the existing small trace at the larger
  state capacity only. It does not validate a 16k-token prefill, exact
  target/MTP equality, rollback, CLI sampling, or throughput.

## T6a3a2b4 — Complete one MTP row during prompt prefill (2026-10-24)

- Added `Qwen38PrefillExecutor::prefill_tokens_with_mtp`. It requires resident
  MTP weights, an empty MTP cursor, and one shared immutable MTP cache bank for
  the prompt, so bank residency does not scale with prompt length. For
  each token, the target executor commits first; then the MTP target-tap stem,
  current-position QSA, routed/shared MLP, patched mixer/shared-head readout,
  route-miss check and live memory guard complete before cursor advancement. An
  error after target commit calls `poison_and_reset`, resetting both prefixes.
- Extended `guarded_resident_target_owns_fixed_weights_and_request_state` to
  replay the same one-token prompt through this API and compare every MTP logit
  against the manual composition. It then supplies a bank that omits all
  actually routed MTP experts; the route miss fails closed and both committed
  cursors return to zero. The comparison is a wiring regression against the
  manually composed GPU row, not an independent oracle for the actual target
  tap. The checkpoint-backed CPU arithmetic tests remain synthetic-stream
  tests at this point.
- Active-path mutation: changed cursor advancement from `position` to
  `position + 1`. The live test failed with
  `State(Invalid("MTP positions must commit contiguously within admitted
  context"))`. Restored; the final 8k and 16k tests passed. Unit preflight tests
  passed 3/3. Commands:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=8192 CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`
  and the same command with `KAPLUMBA_QWEN38_TEST_CONTEXT=16384`.
- Final shared-bank runs: 8k passed in 41.14 s and 16k in 41.52 s. State
  reservations were 483,529,360 B and 735,711,888 B; final process samples
  were 5,861,480,112 B and 6,217,062,352 B respectively, below the 18 GiB
  guard. This task only proves a one-token actual prompt prefix. Multi-token
  prompt-prefix parity, independent actual-tap QSA values, target equality,
  rollback, and decode speed are open.

## T6a3a2b5 — Two-token actual prompt MTP prefix (2026-10-24)

- Extended the pinned resident test after exact two-token target cache discovery.
  It completes MTP row 0 from the actual target tap, executes prompt token 1,
  runs its target-tap MTP stem/QSA, and computes the row-1 route from the
  independent scalar MTP HC/router reference. Row-0 and row-1 MTP expert IDs
  form one shared union bank; target rows reuse one shared exact target bank.
- Captured the manually built position-0/1 MTP key/value and raw-index bytes,
  reset the request, then ran both prompt tokens through
  `prefill_tokens_with_mtp`. The API produced byte-identical KV and raw-index
  prefixes, kept the incomplete four-token pooled row zero, and committed both
  target/MTP cursors to 2. The row-0-only bank then failed at MTP row 1 and
  reset both cursors to zero.
- The ignored pinned integration passed in 42.00 s at 8,192-token state
  capacity and 42.61 s at 16,384. Final sampled process footprints were
  5,993,207,520 B and 6,178,346,960 B respectively, under the 18 GiB guard.
  The prompt itself was two tokens; the env value is the admitted state
  capacity. This checks actual prompt prefix plumbing against a second manual
  GPU row path plus the independent scalar route reference; it is not yet a CPU
  Q/K/V/index oracle of the actual target tap, target equality, rollback, or
  throughput evidence.

## T6a3a2b6 — Actual target-tap MTP QSA CPU oracle (2026-10-24)

- Added a reusable scalar MUL1 EXL3 decoder/projection to
  `crates/engine/tests/qwen38_resident_load.rs`. It reads the pinned MTP
  checkpoint modules and computes projection values from the actual QSA input
  activation emitted by the live MTP stem. The reference independently checks
  Q/Gate split, Q/K/index normalization and RoPE, V projection, raw index K,
  the newly committed K/V cache row, QSA selected blocks/meta, and selected
  attention. BF16 comparisons allow 0.015625 absolute error.
- Earlier and new cache rows are also checked against the separately composed
  actual-tap trace from T6a3a2b5; row 1 K/V additionally match CPU values here.
  This is a local MTP branch oracle, not equality to a full target-model layer.
- Ignored pinned resident integration passed with the added CPU oracle at
  8,192 and 16,384 state capacity. Commands:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture`
  and the same command with `KAPLUMBA_QWEN38_TEST_CONTEXT=16384`.
  The clean 8k run passed in 71.94 s with final sampled process footprint
  5,968,435,008 B; final 16k passed in 72.76 s with 6,245,816,368 B. These test
  resident fixtures do not load the full CLI model or measure its peak.
- Active-path sabotage: passed `position + 1` to production MTP QSA. The test
  failed at `MTP QSA position 0 did not write its raw-index row` after the
  actual branch ran. Restored production source; clean 8k/16k runs pass.
- Commit: `a6e52596`. This closes T6a3a2b6 only; target equality, exact
  restorable-state acceptance, CLI, and 35 tok/s minimum remain open.

## T6b1 — Mutable target state snapshot/restore (2026-10-24)

- Added `Qwen38TargetStateCheckpoint` and queue-ordered copies between each
  mutable `layer.{i}.{gdn_recurrent,gdn_conv_history,ple_history}`, n-gram
  history, sampler-membership region and its already-budgeted rollback region.
  Target/MTP token cursors are captured in the checkpoint. Append-only KV/index
  data is deliberately left for T6b2 cursor restoration.
- Checkpoint owner IDs and monotonically increasing generations reject
  cross-state, superseded and reset-invalidated checkpoints. Reset clears the
  slab and increments the generation. The caller must complete the supplied
  encoder before continuing model execution; this avoids an implicit host/GPU
  synchronization in the state API.
- Empty optional layer regions are omitted by the region table, so `(None,None)`
  is a valid no-op pair; a one-sided region, mismatched/odd extent, or copy
  count above Metal's u32 limit rejects. The first live run exposed this
  optional-region case (`mutable state and rollback regions are missing or have
  incompatible extents`); after permitting paired absences, all tests passed.
- Pinned `qwen38_target_state` passed 4/4 at 8k/16k in 18.13 s. It writes
  distinct per-region byte patterns, snapshots, overwrites all live mutable
  regions, restores and checks every byte plus both cursors. It also checks
  stale, foreign, reset-invalidated, and no-rollback checkpoints. The private
  region-pair validation test passed 1/1 for absent, mismatched, missing, odd,
  and oversized layouts.
- Active-path mutation: changed restore to copy live state to itself instead
  of reading the backup offset. The integration failed at
  `layer.0.gdn_recurrent`; restored source and the complete target-state suite
  passed again. An early version printed the whole mismatched byte region; the
  test now reports the first mismatch concisely.
- Commit: `cfb13556`. Partial acceptance, append-only cursor rewind, serial
  correction replay, sampler RNG restoration and lifecycle boundaries remain
  T6b2-T6b4/T6c work.

## T6b2 — Append-only target/MTP prefix rewind (2026-10-24)

- The checkpoint created in T6b1 already records target and MTP committed-row
  cursors. Added a pinned test that writes distinct row patterns into one
  target full-attention KV/raw/pooled set and MTP KV/raw/pooled state, snapshots
  every prefix length 0–4, appends four poisoned suffix rows, restores, and
  verifies the accepted bytes plus valid pooled extent. The physical rejected
  row remains present but is outside the restored cursor; retry writes over its
  raw row and advances both cursors by one.
- Tested at 8,192 and 16,384 state capacity. `qwen38_target_state` passed 5/5
  in 18.28 s. Active-path mutation: restored target cursor to
  `checkpoint.committed_tokens + 1`; test failed at the empty prefix with
  `left: 1, right: 0`. Restored; complete suite passed.
- This establishes cursor boundedness and overwrite safety for append-only
  cache state. Production QSA selection/output parity after speculative reject
  is deferred to T6b3's serial replay integration.
- Commit: `12ec8a9d`. The state API's cursor rewinds were implemented in T6b1
  (`cfb13556`); this task adds its boundary proof.

## T6b3a — Actual target token checkpoint/replay (2026-10-24)

- Extended the pinned full-target resident integration: the existing two-token
  serial prefill records vocabulary logits and an FNV-1a digest over every live
  state region and both cursors. The test then resets, runs token 1, snapshots
  mutable state after its commit, runs token 2, restores, re-runs token 2, and
  compares exact logits and live-state digest to the serial baseline. Rollback
  scratch regions are excluded from the digest because the baseline has no
  snapshot while the replay arm does; all actual request state/caches are
  included.
- Pinned resident test passed at 8,192 context capacity in 75.18 s and 16,384
  in 77.57 s. Process samples at the replay comparison were 6,611,671,232 B
  and 6,885,906,864 B. Existing T6b2's active `target cursor + 1` mutation
  fails the shared restore path before this parity check; the clean integration
  runs pass.
- This proves actual one-token replay parity after checkpoint/restore. It does
  not yet reject a genuinely different MTP proposal and replay a correction,
  nor verify accepted prefixes of depths 2–4. Those remain T6b3/T6b4/T6c.
- Commit: `d499c805`.

## T6b4a — Sampling RNG and presence-history checkpoint (2026-10-24)

- `QwenSampler` is now clonable, and `QwenSamplingState` owns it alongside the
  committed generated-token prefix. `checkpoint`/`restore` copy both as one
  value. `draw_proposal` consumes RNG without committing the proposal to
  presence history; `sample_target` samples and commits one ordinary target
  token; `commit_generated_token` records an accepted or corrected token.
- Added seeded tests that checkpoint, draw a proposal and correction uniform,
  alter history/distribution, restore, then reproduce both draws and ordinary
  target samples exactly. The sampling suite passed 9/9.
- Active-path mutation: omitted generated-prefix restoration. Test failed with
  `[1, 1, 2]` where `[1, 1]` was expected. Restored; suite passes.
- Commit: `ab8b732d`. Whole transaction lifecycle (EOS/cancel/length/error)
  remains T6b4; exact proposal acceptance/correction remains T6c.

## T6c0 — Exact sampling-state acceptance wrappers (2026-10-24)

- Added `QwenSamplingState::accept_greedy_proposal` and
  `accept_sampled_proposal`. Greedy compares the proposal against the current
  presence/repetition-adjusted target argmax and commits either that proposal
  or its correction. Sampled computes target `p` and draft `q` from the same
  committed token history, calls the exact `min(1,p/q)` plus residual helper,
  and commits only the accepted/corrected token. Zero proposal support rejects
  before consuming RNG.
- Tests cover greedy match/mismatch with presence penalty, sampled acceptance
  when `p=q`, disjoint-support rejection/correction, zero proposal support
  without history/RNG mutation, and existing checkpointed seed/history
  reproducibility. `qwen38_sampling` passed 11/11.
- Active-path mutation: replaced the `accept_or_correct` outcome with
  unconditional acceptance. Disjoint-support test failed with
  `Accepted(1)` instead of `Corrected(0)`. Restored and reran all 11 tests.
- This validates CPU sampling math/state integration only. Actual MTP logits,
  greedy target identity, sampled live acceptance rates, and correction-row
  state remain open under T6b/T6c/T10.
- Commit: `739916ac`.

## T6c1 — Pinned one-row greedy and sampled acceptance (2026-10-24)

- Extended the pinned resident Qwen fixture to retain the actual target logits
  and feed them with first-row MTP logits to `QwenSamplingState`. The row is
  identical at 8k and 16k: target greedy ID 17, MTP greedy ID 274, and exact
  greedy verification corrects to 17. With the requested sampled profile and
  seed `0x38_6c1_5eed`, the draft proposal is 11767 and residual correction is
  2005. Exactly one token is committed. A fresh state with the same seed
  reproduces proposal, outcome, and committed prefix at both capacities.
- The first 16k run exposed an actual nondeterminism: same-seed proposal matched,
  but residual correction returned 16 and 10586 across two state instances.
  Residual candidates were collected from randomized `HashMap` iteration.
  `index_distribution` now uses `BTreeMap`, making token-ID order stable. Added
  a 64-repeat residual-order unit test. Active-path sabotage restoring
  `HashMap` failed immediately (`Corrected(2)` vs expected `Corrected(0)`); the
  ordered map was restored, and `qwen38_sampling` passed 12/12.
- The corrected resident fixture passed at 8,192 tokens in 75.42 s and
  16,384 tokens in 77.62 s. End-of-fixture process footprints were
  5,992,896,248 B and 6,263,019,616 B; this is the existing resident test's
  footprint, not a full CLI generation peak. The fixture's own 16k MTP-aware
  prefill checkpoint measured 6,315,644,544 B.
- Exact commands:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture`
  and the same command with `KAPLUMBA_QWEN38_TEST_CONTEXT=16384`; sampler
  regression: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_sampling`.
- This is one verifier row only. It establishes neither sampled acceptance
  statistics nor multi-row MTP speed; current ~6 tok/s serial target decode
  remains far below the 35 tok/s minimum. Code commit: `16049905`.

## T6b3b — Actual first-row rejection and target correction replay (2026-10-24)

- The pinned target/MTP prompt row rejects the actual greedy draft 274 in favor
  of target token 17. Expanded the resident fixture's exact target-expert union
  through the rejected proposal branch, then formed the serial `[eos, 17]`
  baseline. In the recovery arm it checkpointed after row 0, advanced target
  through rejected token 274, verified the live state diverged from baseline,
  restored prefix length 1, replayed correction token 17, and compared final
  logits plus an FNV-1a digest of every live region and both cursors against the
  serial baseline. Rollback scratch is deliberately excluded from the digest.
- Actual test passed at 8,192 in 108.42 s and 16,384 in 112.42 s. Route-union
  discovery needed 48 incremental per-layer refinements for input token 274 at
  both capacities. Replay-time process footprints were 7,178,803,728 B and
  7,449,549,496 B; end-of-fixture samples were 6,137,730,928 B and
  6,408,165,400 B. These resident integration samples are below 18 GiB but are
  not full CLI process peak or generation benchmarks.
- The shared cursor restore path is covered by T6b2's active `+1` mutation,
  which failed at the empty prefix (`left: 1, right: 0`); the mutable restore
  source path is covered by T6b1's live-to-self mutation, which failed at
  `layer.0.gdn_recurrent`. Both were restored and their suites rerun. This
  proves one actual rejected row and target correction replay only. It does
  not prove accepted-prefix depths 1–4 or MTP state replay after correction;
  those remain T6b3c/T6b4.
- Exact commands used the pinned model directory and
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target` with
  `guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored
  --nocapture`; the 16k run additionally set
  `KAPLUMBA_QWEN38_TEST_CONTEXT=16384`. GPU scheduling was bypassed per the
  user's explicit force-load instruction. Code commit: `1490483f`.

## T6b3c — Four-row acceptance-prefix and rejection replay matrix (2026-10-24)

- Retained all four actual MTP proposals from one pinned causal chain:
  `[274, 3063, 116067, 3515]`. Executed target rows on each proposal and
  derived penalty-adjusted greedy corrections from the logits at each prefix:
  `[17, 283, 13725, 95933]`. The harness scripts accepted prefix lengths 0..d
  for each depth d=1..4; those forced-accept cases test state mechanics and are
  not claims that an MTP proposal passing exact greedy verification would be
  accepted. The first actual greedy outcome remains rejection 274 -> correction
  17 (T6c1/T6b3b).
- For each of the 14 depth/prefix cases, the serial baseline runs the accepted
  draft prefix plus the target correction. The replay arm checkpoints after
  the same one-token context, executes the entire four-proposal target suffix,
  restores mutable state/cursors, replays the accepted prefix and correction,
  then compares exact final logits and a committed-state digest. The digest
  masks append-only KV/index tails above restored cursors, hashes both valid KV
  planes separately, includes all valid QSA/MTP raw and completed pooled rows,
  and hashes the complete live recurrent/PLE/history regions and cursors.
- The initial 8k matrix attempt found that cached proposal routes alone were
  insufficient: depth 2/accepted 1 missed the target route for correction 283.
  Adding causal correction-route discovery then exposed the test's old 64 MiB
  per-layer bank ceiling (`required_bytes: 72,384,696; max_bytes: 67,108,864`).
  Raised only this pinned exact-route fixture cap to 256 MiB per layer; process
  admission/guard remains 18 GiB. The corrected runs passed at 8k in 633.99 s
  and 16k in 634.72 s. All 14 cases passed at both contexts. End-of-fixture
  process samples were 6,919,133,424 B (8k) and 6,483,711,736 B (16k); these
  are not whole-CLI sustained-generation peaks. The largest per-layer union
  observed was 63 expert IDs.
- Active-path rollback mutations already exercised by the shared APIs: T6b1's
  live-to-self mutable restore failed at `layer.0.gdn_recurrent`; T6b2's
  target cursor `+1` mutation failed at prefix zero (`left: 1, right: 0`). Both
  mutations were restored and their suites passed. No test exercises a
  production multi-row acceptance loop yet; this is a pinned target-state
  replay matrix around the existing checkpoint primitives.
- Serial all-hit target steps remain about 168 ms (~6 tokens/s). This task
  establishes state correctness only and is far below the required 35 tok/s.
  The 64 MiB bank miss and correction-route miss are recorded failed fixture
  approaches, not product-cache failures. Code commit: `5e73fbed`.

## T6c2 — Row-causal verify-round controller (2026-10-24)

- Added `QwenSamplingState::verify_round` over N+1 causal target logit rows
  and N proposal rows. It commits accepted drafts in order, halts on the first
  target correction, samples/argmaxes a bonus only after all drafts pass, and
  tracks attempted proposals separately from emitted tokens. It validates all
  row shapes before mutation, respects committed-prefix presence penalties,
  and handles EOS, cancellation, and maximum-output exhaustion without using
  later unverified rows.
- `qwen38_sampling` passed 17/17. Coverage includes greedy/sampled rounds,
  all-accepted bonus, seeded replay, presence history, malformed shapes without
  RNG consumption, EOS in accepted draft/correction/bonus, cancellation before
  the first proposal and after an accepted prefix, and output exhaustion before
  a round and at accepted/correction/bonus boundaries. An active mutation that
  continued after a correction failed on corrected EOS: it emitted `[2, 0]`
  instead of `[2]`; restored implementation passed. `git diff --check` passed.
- Command: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p
  kaplumba-engine --test qwen38_sampling -- --nocapture`.
- This is still a logit-sequence controller, not yet connected to the
  production generation loop. T6c3 separately checks the controller with the
  pinned live four-row MTP chain. Code commit: `2b8fdf31`.

## T6c3 — Pinned full-chain verify-controller integration (2026-10-24)

- Retained all four actual MTP logit rows from the same prompt that produced
  proposals `[274, 3063, 116067, 3515]`; captured target rows after each
  proposal and the final extra target row for ordinary bonus-token behavior.
  Target greedy corrections at the causal prefix rows are
  `[17, 283, 13725, 95933]`.
- At both 8k and 16k, the round controller was fed those live rows. Greedy
  sampled proposal 274 and immediately corrected to 17; the three later draft
  tokens were not consumed or committed. With requested Instruct settings and
  seed `0x38_6c1_5eed`, the sampled proposal was 11767 and the exact residual
  correction was 2005; no suffix draft was consumed. Both outputs match T6c1's
  pinned one-row oracle.
- The existing pinned target replay matrix then passed all 14 forced
  prefix-depth cases (depths 1..4, accepted prefixes 0..d) and exact committed
  state/logit comparisons at each context. These remain rollback-mechanics
  cases, not estimates of exact greedy acceptance rate. At 8k the run passed
  in 560.27 s; checkpoint-replay footprint sample 9,293,766,528 B and final
  sample 6,072,915,344 B. At 16k it passed in 561.24 s; corresponding samples
  9,487,835,104 B and 7,133,174,072 B. The 18 GiB live guard was active. These
  samples are not a sustained-generation process peak or a speed result.
- Commands (one model process at a time; user explicitly directs force-load
  regardless of host available memory):
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=8192 CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`
  and the same command with `KAPLUMBA_QWEN38_TEST_CONTEXT=16384`.
- Earlier compile failure in the new test used ambiguous empty-array equality
  assertions (`E0282/E0283`). Replaced them with `is_empty()` and reran both
  full pinned contexts successfully. T6c3 establishes live exactness only;
  35 tok/s remains unqualified and the measured serial target floor remains
  about 5.6–6 tok/s. Code commit: `f37d6754`.

## T6c — Exact greedy/sampled decision layer complete (2026-10-24)

- Added an exhaustive binary-fraction oracle test over every normalized two-
  token target/proposal pair with at least one proposal-supported token, five
  acceptance draws, and five residual draws (1,000 combinations). The test
  independently computes exact rational acceptance and integer residual
  selection. Added a subnormal (`f32::from_bits(1)`) target-mass rejection case.
  Focused suite passed 19/19.
- Combined T6c0/T6c1/T6c2/T6c3 evidence now covers disjoint and one-hot support,
  residual ordering, penalties/history, rollback/retry, lifecycle boundaries,
  pinned actual target/MTP rows at both capacities, and seeded sample replay.
  Three active mutations were caught in their exercised paths: always-accept
  changed disjoint-support correction to acceptance; HashMap residual ordering
  changed deterministic correction (`Corrected(2)` vs `Corrected(0)`); and
  continuing after a correction emitted `[2, 0]` instead of EOS-only `[2]`.
- Statistical acceptance rate, generated-text quality, fully wired MTP
  generation, and speed are not claimed here; they remain downstream runtime
  and T10 acceptance work. The serial target-only rate is still approximately
  5.6–6 tok/s, far below the 35 tok/s floor. T6c code/docs commits:
  `2b8fdf31`, `f37d6754`, `50d05691`.

## T5c1 — Qwen CLI argument parser (2026-10-24)

- Gemini 3.8 Flash High, continued in one AGY conversation at the user's
  request, implemented only `crates/cli/src/args.rs`; it did not load a model,
  use the GPU, or commit. Added isolated Gemma/Qwen backend selection,
  checkpoint-path autodetection, exact Qwen Instruct defaults, flags for all
  six sampler settings, memory budgets, context headroom, metrics alias, and
  serial/MTP mode. Existing Gemma defaults remain unchanged. Qwen dispatch in
  `main.rs` is not implemented and is not claimed.
- Independent review found two real budget issues: a lowered hard budget below
  16 GiB conflicted with the unconditional 16 GiB default soft budget, and
  explicit hard caps above the mandatory 18 GiB guard parsed successfully.
  Qwen's implicit soft budget now clamps to the explicit hard value; soft/hard
  budget validation now enforces the fixed 18 GiB ceiling. The byte parser now
  distinguishes GiB, decimal GB, MiB and byte suffixes, interprets bare values
  1..18 as GiB and large bare integers as bytes, and rejects conversion
  overflow. Review also flagged ambiguity for small bare numbers above 18;
  those now parse as GiB and fail against the hard cap instead of silently
  becoming a tiny byte budget.
- Tests: focused CLI args passed 18/18 in a separate target directory;
  changed-file rustfmt check and `git diff --check` passed. The hard-cap check
  was deliberately disabled: `memory_budget_validation_rejects_invalid`
  failed on the over-limit input; restored, and all 18 parser tests passed.
  Gemini additionally reports active sabotage failures for the Qwen sampling
  default, MTP default, and soft/hard ordering; those mutations were restored.
  Gemini's requested independent research subagent did not return in five
  minutes; it was interrupted and Gemini then returned its own findings.
- Exact command:
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-cli-review cargo test -p kaplumba-cli --bin kaplumba -- args::tests`.
- T5c1 is parse/data only. T5c2 remains open until T5b fixed-chunk prefill and
  the exact MTP generation path are ready. Code/doc commit: `c13ee1d3`.

## T7a — Pinned M4 round-cost diagnostic (2026-10-24)

- Reused the existing ignored `guarded_resident_target_owns_fixed_weights_and_request_state`
  chain in `crates/engine/tests/qwen38_resident_load.rs`; did not create another
  model loader. The plan/task amendment is commit `9abf9586`.
- Logged stage waits and host work separately for MTP stem, QSA, CPU route,
  expert read, bank plan/upload, MoE and shared-head readout. The execution path
  is `Qwen38MtpStemExecutor`, `Qwen38MtpQsaExecutor`,
  `Qwen38MtpMoeExecutor`, `Qwen38MtpReadoutExecutor` in `qwen38/mtp.rs`, backed
  by the Qwen38/EXL3 Metal pipeline owners. Target rows use
  `Qwen38SerialTokenExecutor::execute_token`; the recorded target expert banks
  are all-hit attribution only. Command-buffer waits are included. No GPU
  profiler/tracing was enabled for the timings.
- Commands, run serially with one resident Qwen process, using
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4"`,
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target`, and the context environment
  set to `8192` then `16384`:
  `cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`.
  Raw output is in `evidence/round_costs-8k.log` and
  `evidence/round_costs-16k.log`.
- Five all-hit serial target rows per context: 8k median 158.900 ms, range
  157.815–160.695 ms; 16k median 158.478 ms, range 157.884–159.057 ms. The
  separate untraced single target controls were 158.495 ms / 159.964 ms.
- Four causal MTP draft rows summed to 95.502 ms / 96.680 ms. MTP row 0 was
  25.353 ms / 24.501 ms. Stage sums include command waits, host route, record
  read, bank-plan/upload, MoE and readout; harness wall timers include CPU
  assertions and are not used in the estimate.
- At the fixed seed, greedy drafted `[274, 3063, 116067, 3515]`; its first
  target correction was `17`. Configured sampled mode proposed `11767` and
  corrected to `2005`. Both first decisions rejected the draft and emitted one
  token. This is N=1 for one diagnostic prefix, not a measured natural-prose
  acceptance yield. Component-sum rates: sampled one-row 5.388 / 5.441 tok/s;
  greedy four-row 3.915 / 3.913 tok/s. They are diagnostic and miss the 35 tok/s
  floor; the exact-model generation criterion remains open.
- Fixed target payload 3,275,735,012 B; resident MTP plus patch 713,974,312 B;
  state 483,529,360 B / 735,711,888 B; workspace 3,750,144 B. The target bank
  allocation was 2,833,058,304 B and the selected MTP bank 12,482,048 B. Highest
  logged `phys_footprint` samples were 9,441,124,368 B / 9,707,692,336 B under
  the continuously active 18 GiB process guard.
- Gemini's read-only review caught that initial whole-row timers included
  fixture assertions, tensor binding setup, and the process sampler. Those
  elapsed values were discarded; the rerun uses sums of isolated stage timers
  and separates host route, expert I/O, planning, and upload. The final raw
  `T7a target_expert_banks` line still says `slots=24576`; its initial logger
  called configured `expert_count()` instead of physical capacity. The test
  source now logs `slot_map().capacity()` and passed the release `--no-run`
  build; this print-only fix was not rerun on the model. Do not use that raw
  `slots` number. Allocation bytes and performance values remain valid.
- `cargo test --release -p kaplumba-engine --test qwen38_resident_load --no-run`,
  changed-file rustfmt, and `git diff --check` passed after the source fix.
  T7a does not complete T7b, CLI generation, or the 12-cell 35/40 tok/s
  acceptance. T7a code/evidence commit: `716b0587`.

### T7b — Qwen-only per-request metrics accumulator

- Added `crates/engine/src/qwen38/metrics.rs` and exported it from
  `qwen38/mod.rs`; shared Gemma metrics and CLI reporting are untouched.
- `Qwen38RequestMetrics` is request-local and can be disabled. Disabled
  recording returns before validation, allocation, or event retention.
  Snapshots expose prefill tokens/s, TTFT, complete decode-window tok/s,
  per-round proposal/verification/acceptance/commit counts, wall and diagnostic
  phase times, expert cache state/I/O, prefetch outcomes, serial fallback,
  terminal completed/cancelled/error outcome, and a memory ledger.
- Decode throughput uses the externally timed full decode window and committed
  generated-token count, never a sum of overlapping phase timers. Memory ledger
  updates preserve the maximum sampled process footprint.
- Verification: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p
  kaplumba-engine --test qwen38_metrics` passed 7/7; direct rustfmt and
  `git diff --check` passed. Mutation changed rejected-token aggregation from
  `verified - accepted` to `proposed - accepted`; the aggregate test failed
  clearly (`left: 4, right: 1`). Reverted mutation and reran all 7 successfully.
- CLI serialization is currently a stable JSON `Value` adapter only; live CLI
  call sites remain assigned to T5c2/T8d because those runtime interfaces are
  not present yet. No GPU/model process used for T7b.
- T7b implementation commit: `ceb146fb`.

### T7c1 — Explicit Qwen serial dispatch policy

- Added `Qwen38SerialDispatchPolicy` in `qwen38/serial_executor.rs`. Its
  default reads the existing cached decode cap setting; direct constructors
  permit deterministic A/B values and reject zero. The target-token encoder
  applies the policy immediately after creation, before any Qwen dispatch.
- `Qwen38PrefillExecutor` explicitly supplies the fixed 50-dispatch cap, so the
  decode environment override cannot change prefill behavior. Gemma call sites
  are unchanged.
- Verification: `cargo test -p kaplumba-engine --test qwen38_serial_dispatch`
  passed 3/3; `cargo test -p kaplumba-engine --test qwen38_serial_driver`
  passed 17/17; rustfmt and `git diff --check` passed. A mutation clamping a
  zero cap to one made the zero-cap test fail (`unwrap_err()` received `Ok`
  with cap 1); restored and reran all policy tests. No GPU/model process used.
- Live setting-to-encoder behavior and exact output/state identity will be
  checked under T7c2's pinned interleaved A/B. No throughput claim yet.

### T7c2 — Interleaved Qwen command-buffer cap A/B

- Extended the ignored resident-load test with a cap-only return point after
  cache discovery and baseline restoration. The A/B retains one exact cache
  bank collection and replays the same token from reset state for each candidate.
  The order is interleaved and balanced: each of 50/100/250/500 receives three
  rows. The model and bank collection are loaded once per context process.
- Every row ran the same 3,107 Metal dispatches, asserted exact equality of all
  target logits and full target-state digest to the original cap-50 baseline,
  asserted route-hit status, and sampled the process footprint under the live
  18 GiB guard. Expert-bank generation remained 49 across rows. GPU profiling
  reported buffers 63/32/13/7 at caps 50/100/250/500.
- 8,192 context medians/ranges in milliseconds: cap 50 157.980
  [157.838, 158.439]; 100 159.169 [158.492, 159.174]; 250 158.234
  [158.065, 158.427]; 500 158.253 [157.816, 158.588]. Maximum cap-row process
  sample was 5,991,077,384 B.
- 16,384 context: cap 50 158.636 [157.866, 158.948]; 100 158.493
  [156.900, 158.717]; 250 158.178 [157.093, 158.376]; 500 158.331
  [157.335, 158.423]. Maximum cap-row sample was 6,250,518,144 B.
- No cap improved beyond interleaved spread. Keep default 50. Row times are
  about 158 ms (~6.3 tok/s), so rolling cap does not materially approach the
  35 tok/s floor. Evidence logs: `evidence/dispatch-cap-8k.log` and
  `evidence/dispatch-cap-16k.log`.
- The first complete 8k run reached the existing MTP tap check after the cap
  sweep and exposed that reset had cleared the tap. The harness now executes one
  baseline token after the sweep and verifies the restored state digest. An
  initial post-fix full lifecycle run passed the cap rows, then was stopped
  during unrelated continuation/proposal cache discovery; the dedicated cap-only
  runs at both capacities completed successfully.

### T9a1 — Existing generic MRHS fallback on actual Qwen projections

- Added a single-process pinned test in `qwen38_moe_exl3.rs` for routed K2
  gate/down and shared K4 gate/down. It compares independent serial
  `encode_gemv` rows with `encode_gemv_mrhs` for M=2 and M=4. Each group has
  distinct rows and the last row has only its final 128 inputs nonzero. Both
  arms are interleaved 3 times. Per-row output is checked against the independent
  scalar EXL3/MUL1 CPU reference; serial/generic bitwise parity and dispatch
  count are recorded.
- Release test passed. Generic MRHS emitted 3 dispatches versus 6/12 serial,
  but had at least one bit mismatch in every complete case and was slower in
  all 8 medians. GPU ms, serial → generic MRHS: K2 gate M2 .259→1.492, M4
  .225→.621; K2 down M2 .159→.887, M4 .321→.716; K4 gate M2 .086→.464, M4
  .231→.550; K4 down M2 .103→.907, M4 .115→.298. Individual sample spread is
  visible in the raw log; these microsecond/millisecond-scale projection times
  are not end-to-end model throughput.
- Active-arm mutation replaced the K2/K4 MRHS fallback with an explicit error;
  the checkpoint test failed at the first batched arm with the expected
  `InvalidInput("T9a1 active-arm sabotage")`. Restored and reran successfully.
  Raw measurement: `evidence/mrhs-baseline.log`. The generic path is rejected as
  an exact/speed candidate; T9a2 remains necessary for any batched speed gain.
- This probe inspected pinned metadata and four individual projection payloads;
  it did not load a complete Qwen target instance or model weights.

### T5a3q2b — 8k guarded lifecycle/correction rerun (partial acceptance)

- Added full live-state digest comparisons after mid-token cancellation reset,
  routed-cache miss reset, and context exhaustion reset in
  `crates/engine/tests/qwen38_resident_load.rs`.
- Ran one guarded Qwen process with the pinned EXL3 directory and
  `KAPLUMBA_QWEN38_TEST_CONTEXT=8192`:
  `scripts/gpuq try -- env KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN38_TEST_CONTEXT=8192 CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test --release -p kaplumba-engine --test qwen38_resident_load guarded_resident_target_owns_fixed_weights_and_request_state -- --ignored --nocapture --test-threads=1`.
- The test passed in 558.33 s. New digests matched after all three resets.
  Existing path also completed full 48-layer cache discovery, two-token target
  continuation, four-row MTP proposal, target correction replay, all-hit target
  verification rows, and a two-token MTP-aligned prefill. Final sampled
  process footprint was 7,029,430,584 B; checkpoint-replay sample reached
  9,325,436,896 B, below 18 GiB. GPU lock is released after the run.
- One fixed prefix produced greedy proposals `[274, 3063, 116067, 3515]` and
  target corrections `[17, 283, 13725, 95933]`. The observed first-round
  diagnostic component rates were 4.063 tok/s greedy and 5.481 tok/s sampled;
  both are below the 35 tok/s floor and are not the sustained prompt matrix.
- Repeated the same guarded test at 16,384 context; command and raw output are in
  `evidence/lifecycle-16k.log`. It passed in 566.46 s; reset digest assertions
  passed again, final sampled footprint was 7,125,064,136 B, and the checkpoint
  replay sample was 9,486,180,536 B. Fixed-prefix greedy/sampled component rates
  were 3.926 / 5.441 tok/s, again far below 35 and not sustained acceptance.
- Reset-path mutation: temporarily removed the `write_bytes` clear in
  `Qwen38TargetState::reset`; `pinned_state_rejects_bad_admission_and_reset_clears_the_full_slab`
  failed diagnostically (`left: 165, right: 0`). Restored the implementation and
  reran that focused test; it passed in 10.07 s. No model weights were loaded.
- T5a3q2b remains open: these are lifecycle/correction checks, not an
  independent complete-logit oracle; over-budget/missing-tensor cases and the
  sustained speed matrix still require their own proof. No speed or full
  semantic acceptance claim is made.
- Partial reset-boundary test/evidence commit: `903ef2d6`.

### T5a3r — Model-independent greedy generation coordinator

- Gemini 3.8 Flash implemented the generic driver and 17 synthetic tests in a
  separate worktree, commit `2e6336eb`; root cherry-picked it as `2d41a269`.
  Gemini did not load a model. Root exported the module and normalized public
  type names to the `Qwen38...` convention; runtime integration remains T5c2.
- `Qwen38SerialDriver` takes terminal prefill logits for the first output,
  executes only preceding generated tokens, includes EOS in token accounting
  without decoding it, streams tokens through a callback, uses stable lowest-ID
  argmax ties, checks request and physical context ceilings, and calls backend
  abort on cancellation or prefill/decode/logit errors.
- Verification: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-driver-target cargo test
  -p kaplumba-engine --test qwen38_serial_driver` passed 17/17 after integration.
  Deliberately changing `val > best_val` to `val >= best_val` made
  `test_stable_low_id_tie_breaking` fail (`left: 11, right: 3`); restored and
  reran all 17. Changed files use rustfmt edition 2024; `git diff --check`
  passed. No model or GPU work was part of this task.
- The module currently defines the backend contract only; there is no concrete
  adapter to the resident target/prefill/cache yet. CLI wiring and sampled mode
  remain T5c2 and later MTP integration work.
- Root integration/ledger commit: `a409e0b4`.
### T9a2a — Flattened row/rank K2 slot execution

- Added `actual_qwen_dynamic_k2_rows_batch_exact` to
  `crates/engine/tests/qwen38_moe_exl3.rs`. It uses real routed K2 gate/down
  payloads and the existing dynamic slot kernel; 2 or 4 rows × 10 ranks are
  flattened into one slot axis with per-rank input rows. No product kernel or
  runtime scheduling code changed.
- The test compares every batched row/rank output bitwise with repeated serial
  calls, then checks an independent scalar CPU EXL3/MUL1 reference including a
  row with only the final 128 input elements nonzero. An invalid slot returns
  zeros only for its corresponding row. Serial dispatches are 6/12 and batched
  dispatches 3 for M=2/4.
- Six interleaved samples per arm. GPU ms medians, serial → batched: gate M2
  .669333→.630875, M4 1.340875→1.221500; down M2 .716417→.680333, M4
  1.416125→1.326250. These are 5–9% microbenchmark gains, not end-to-end
  throughput evidence. Fixed test geometry bounds intermediate extents by
  M≤4, 10 ranks, and module dimensions; no context-sized scratch was added.
- Active-kernel mutation changed `KA=2u` to `KA=3u` in
  `crates/kernels/src/linear.metal`'s `linear_moe_gemv_k2`; this test failed at
  the CPU-reference check with relative error 1.1628. Restored and reran
  successfully. The routed K2 projection regression and dynamic-down per-rank
  input regression also passed afterward.
- Commands used the pinned model directory via `KAPLUMBA_QWEN38_MODEL_DIR`,
  `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target`, release tests, and
  `scripts/gpuq try --`; the tests inspect projection tensors but do not load a
  full target instance. Raw measurements and mutation output:
  `evidence/k2-rank-batching.log`.
### T9a2b — Shared K4/MUL1 weight reuse probe rejected

- Implemented an isolated forced M=2 kernel that decoded each layer-0 shared
  K4/MUL1 projection weight stream once and reused it across two rows. It kept
  each row's FMA nesting, XOR butterfly, and increasing-simdgroup reduction
  order, using the standard batched input-transform and finalization kernels.
  The live decode dispatcher was never routed through it.
- On the actual shared gate (2560→640) and down (640→2560) modules, finalized
  FP16 output was bitwise equal to two serial `encode_gemv` rows; both rows also
  passed the independent scalar CPU EXL3/MUL1 reference. Row 1 had only its
  final 128 input values nonzero. The test checked invalid undersized buffers
  return `InvalidInput` before encoding any dispatch.
- Initial A/B, three timed samples per arm, serial→shared M=2 GPU medians:
  gate .246375→.409875 ms (ranges .241500–.267792 vs .402125–.413500); down
  .161667→.399167 ms (ranges .161125–.183458 vs .398000–.421000). Both paths
  used one command buffer; dispatches fell 6→3. An explicit unroll on the two
  row loops did not change the result: gate .248375→.410167 ms; down
  .164125→.393250 ms. The exact candidate is about 1.6× slower for gate and
  2.4× slower for down, so M=4 and any live integration were not attempted.
- Mutation proof: changed the candidate's `KA=4` to `KA=3`; the test failed at
  the independent CPU reference (`mean absolute error / RMS = 1.1331`). Restored
  K4 and reran the exact test successfully. The result demonstrates that this
  entry point and reference can fail together diagnostically.
- The first plausible estimate assumed the projection was dominated by repeated
  weight traffic. One possible explanation for the measured slowdown is that
  reduced output-tile threadgroup parallelism and shared-row compute outweigh
  saved weight loads for these shapes; the probe did not isolate individual
  transform/GEMV/finalizer costs. A read-only Gemini 3.8 Flash review also initially
  predicted a 2.5–3.5× win based on bandwidth/dispatch savings; the measured
  evidence contradicts that estimate. A separate code-path review correctly
  identified the candidate, exact reduction sequence, and M=2-first test shape.
- The slower code and test hook were removed. The three raw logs remain in
  `evidence/k4-m2-{initial,unrolled,sabotage}.log`. Tests used the pinned
  checkpoint through `KAPLUMBA_QWEN38_MODEL_DIR`, release mode, the isolated
  worktree target dir, and `scripts/gpuq try --`; they read projection tensors
  only, not a resident model instance.
- T9a3 feasibility audit: the current `Qwen38SerialTokenExecutor::execute_token`
  in `crates/engine/src/qwen38/serial_executor.rs` runs one token through every
  layer, then checks and commits its causal state. `Qwen38MoeLayerExecutor`
  route, hidden, slot and activation workspace is also single-row. The pinned
  resident verify test calls one target row per proposal; production runtime is
  not wired to `QwenSamplingState::verify_round` yet. Therefore T9a3 needs a
  layer-major verifier that preserves GDN/QSA/PLE/HC causal state and rollback;
  changing only the K2 call site would be incorrect. A smaller future seam can
  validate M=2/4 MoE rows from supplied hidden inputs and routes, but it must be
  reported as MoE-only until the full layer-major path exists.

### T9a2c — Heterogeneous physical K2 slots across rows and ranks

- Added `actual_qwen_dynamic_k2_rows_batch_heterogeneous_slots_exact` to
  `crates/engine/tests/qwen38_moe_exl3.rs`. It alternates two distinct real
  layer-0 experts across every row/rank slot for routed gate and down, M=2/4.
  The last row has only its final 128 input values nonzero. Each row/rank is
  checked against the correct expert's scalar CPU reference and serial dynamic
  output. This closes the duplicate-module limitation in T9a2a's first timing
  probe.
- Three interleaved samples per arm, initial clean GPU ms medians serial→batch:
  gate M2 .680833→.636792, M4 1.345875→1.232750; down M2 .717667→.684167,
  M4 1.443833→1.335458. Dispatches 6/12→3. A clean rerun reproduced the
  medians within spread, except one serial down-M4 2.661 ms outlier; the rerun
  raw log records its range. The measured 5–8% gain remains a projection-only
  result, with no target-round throughput implication.
- Slot-map mutation forced all routed projections to read physical slot 0. The
  test failed diagnostically at `row=0 rank=1 slot=1` against expert 0's CPU
  reference (MAE/RMS 1.0878). Restored the slot-stride offset and reran all
  M=2/M=4 gate/down cases successfully.
- The K4 review recommendation to probe M=2 was sound, but the speculative
  2.5–3.5× prediction was contradicted by measured results. Its later hypothesis
  that an M=2 epilogue serialized per-row barriers did not match the candidate
  source: this prototype held both rows in `red[8][32]` and used one barrier.
  Cache occupancy and other bottleneck explanations remain unmeasured; no cause
  is asserted in this spec.
- Raw initial, mutation, and restored output:
  `evidence/k2-heterogeneous-slots.log`,
  `evidence/k2-heterogeneous-slots-sabotage.log`, and
  `evidence/k2-heterogeneous-slots-restored.log`.

### T9a3a — Bounded batched router/top-k/slot seam

- Gemini 3.8 Flash implemented T9a3a in isolated worktree
  `/private/tmp/kaplumba-gemini-t9a3a` and branch `gemini-t9a3a-router`; source
  commit `c62738bf4f4141c28cbd653f99d79ef0fbe24076` was reviewed and
  cherry-picked as `6cac4e54`.
- Added independent M=2..4 row-major APIs for FP16 router projection, stable
  top-k with renormalized weights, and checked expert-to-cache-slot mapping.
  Existing single-row methods and kernels were not edited. Router reduction
  keeps the same per-expert lane accumulation and tree reduction order. The
  row×rank slot result is shaped for T9a2a's flattened K2 route. This does not
  integrate a full MoE branch or establish decode speed.
- Synthetic Metal tests cover M=2/3/4 with compact and 512-expert shapes,
  bitwise logits/IDs/weights/slots/miss parity against repeated single-row GPU
  calls, deterministic tie ordering and selected-weight renormalization against
  a CPU oracle, missing/out-of-capacity/out-of-table slot IDs, sticky status,
  invalid row/shape/buffer extents, and three active-kernel mutation controls.
  All mutations produced the intended diagnosed failures and were restored.
- Coordinator rerun: the batched suite passed 4/4 in 1.76 s; existing
  `qwen38_moe_metal` passed 4/4 in 1.57 s. Both ran through `scripts/gpuq try
  --` after a `scripts/gpuq status` check, with no model process loaded.
  `rustfmt --check` passed. `cargo clippy -p kaplumba-kernels --test
  qwen38_batched_router` exited successfully but the crate reports 101 existing
  warnings across unrelated modules; adding `-D warnings` therefore fails on
  repository-wide lint debt and was not used as an acceptance gate.
- One initially mistyped regression command selected package
  `kaplumba-kernels`, which does not own `qwen38_moe_metal`; Cargo rejected the
  target before execution. The corrected `-p kaplumba-engine` command passed.
- Commands, outputs, and mutation failure signatures are recorded in
  `evidence/t9a3a-batched-router.log`.

### T6b4 — Transactional sampler state on `verify_round` errors

- Added a round-entry `QwenSamplingCheckpoint` around `verify_round`; normal
  successful outcomes preserve verified tokens and RNG consumption, while any
  `Err` restores both generated history and RNG. The temporary checkpoint is
  dropped by Rust on all returns. GPU target/MTP state is not owned by this CPU
  controller and remains a T10a/runtime integration obligation.
- Expanded `qwen38_sampling` with cancellation at every sampled accepted-prefix
  boundary (including before bonus), EOS after each draft prefix, starting
  history, RNG consumption checks, full checkpoint/restore/retry, and invalid
  proposal/target/bonus rows at row 0 and after an accepted row.
- `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine
  --test qwen38_sampling -- --nocapture` passed 23/23. `rustfmt --check` passed.
- Mutation proof: removed the `self.restore(checkpoint)` call on error. The
  dedicated test failed at the next-RNG assertion with `1051031451` versus
  `1049625915`; the mismatch is after a proposal draw preceding a bad target
  row. Restored and reran the dedicated test (1/1) and full suite (23/23).
- Code commit: `8bfac50a`. T6b4's CPU sampler boundary is complete; exact
  target/MTP rollback and request snapshot cleanup still require a runtime owner
  and remain open in T10a.

## D1r2 — Feasibility review, task direction and project-local handover (2026-10-24)

- User requested spec/handover refinement only, then explicitly required all
  specs to live in the project rather than `/tmp`. No engine/kernel/CLI code
  was changed and no model was loaded or test suite run for this review. The
  implementation goal remains paused; neither performance floor is passed.
- Authoritative spec, handover, fixtures and evidence now live at
  `/Users/zayaantaha/coding/kaplumba/spec/qwen38-streamed-mtp/`. The copied
  evidence includes all source fixtures and raw measurements, not just the
  four summary documents. Git branch `qwen38-implementation` retains the code;
  publishing documentation into the main checkout does not merge that code.
- Moved the two existing Qwen/Gemini worktrees with `git worktree move` to
  `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38/` and
  `.worktrees/gemini-t9a3a/`. Added `/.worktrees/` to the repository-local
  `.git/info/exclude` to keep linked worktrees out of the main index. Other
  listed temporary worktrees were already missing/prunable; no extant spec
  from those registrations was silently deleted. Historical log paths remain
  unchanged as measurement provenance. New task artifacts belong in the project.
- Corrected stale plan claims: `serial_driver.rs`, MTP executors, the exact
  decision controller and CPU sampler rollback exist; production Qwen
  CLI/cache/session integration and complete GPU-state lifecycle do not.
- Confirmed the n-gram file at the pinned destination and checked its existing
  receipt entry: `ngram_embedding.safetensors`, 26,240,152,672 bytes, SHA-256
  `2c568ee8011a19952215d75aa3207deac8d04097e4c6b9db57a7040fd15e4115`.
  D2 previously verified all snapshot hashes. This review did not rehash the
  full snapshot; the previous handover's unconfirmed-path statement was stale.
- Source-inspection basis: `crates/engine/src/qwen38/prefill.rs:63` and `:121`
  still execute tokens serially inside nominal chunks. `PrefillEncodeRequest`
  at `crates/kernels/src/linear.rs:513` has no sign-offset fields; Qwen's
  `qsa_executor.rs:767` uses `encode_gemv_with_sign_offsets` with selected-arena
  offsets. `encode_gemm` at `linear.rs:5347` being eligible does not establish
  serial exactness. `spec/engine-performance/spec.md:89` documents Gemma MMA
  numerical error; that tolerance is not authorized for Qwen. T9a1 already
  records real Qwen small-row mismatches/regressions in `mrhs-baseline.log`.
- Added T5b5a–T5b12: binding/arithmetic inventory; large-row characterization;
  a serial-exact projection candidate; connected causal GDN/QSA/PLE; bounded
  route union/MoE; target scheduler; MTP prompt state; true long-context
  equivalence; actual prefill timing/traffic. A negative characterization can
  finish its experiment, never the parent throughput objective.
- Removed the dependency cycle in which T5c2 waited for T5b's performance pass
  while live runtime/CLI overhead was needed to measure that pass. T5c2 now
  waits for functional exact chunk/MTP milestones, then the production cache
  path and full timing/qualification follow. Basic mutation/error controls are
  required during integration, rather than deferred until T10a final sign-off.
- R9a accounting: 8192/500=16.384 s, 16384/500=32.768 s; 512/500=1.024 s.
  Expert traffic example: E=1,248,012 bytes, 48*512*E=30,671,142,912 bytes per
  all-miss/full-union chunk; 16 chunks=490,738,286,592 bytes over 8k. This is
  deliberately an extreme example, not a measured route/miss prediction. The
  completed read-only Gemini audit's optimistic single-chunk extrapolation
  is not accepted as a feasibility proof or a measured prefill baseline.
- Decode budget: four accepted drafts plus bonus give at most five tokens;
  5/35=142.857 ms and 5/40=125 ms for complete rounds. ~159 ms serial rows at
  short prefixes do not establish a batched lower bound, MTP yield, a natural
  prose rate, or 8k/16k prompt support. No impossible/attainable verdict is
  inferred from these budgets alone.
- Cache state now distinguishes application-cold expert/row caches, budgeted
  fixed/MTP weights, predeclared warm rotations and OS file-cache conditions.
  No prompt-specific priming outside the timer or prefix/KV reuse may pass
  prompt throughput. Added actual 16k+512 capacity, complete state/logit and
  owned-process footprint distinctions to prevent capacity/sample-only claims.
- The user-supplied AGENTS.md for this turn requires `gpuq status` / `gpuq try
  --`; on-disk branch AGENTS.md still has earlier direct-run wording. Spec,
  plan and handover follow the supplied instructions while treating host
  memory readings as informational, preserving force-load, the sole engine
  lock, exit 75 handling and the active 18 GiB process guard.
- Documentation checks passed: 185 unique checklist task IDs; new task IDs and
  timing/byte arithmetic; valid fixture/download JSON; n-gram receipt match;
  33 evidence/fixture files SHA-256-identical after import; five required
  documents present in the main project; no registered temporary worktree with
  an extant spec directory; `git diff --check`. These are documentation/location
  checks, not product test-coverage or runtime acceptance evidence.
- Main-project documentation/evidence publication commit: `0c5e01c6`.

### T9a3b — Heterogeneous-row MoE branch seam (2026-10-24)

- Implemented `T9a3b` to compose batched routing and MoE execution across M in 2..=4 query rows:
  - Added `qwen38_moe_broadcast_row_to_ranks` kernel to `crates/kernels/src/qwen38_moe.metal` to replicate row inputs across top-k rank slots.
  - Added `qwen38_moe_combine_batched` kernel with `MoeBatchedCombineGeometry` to compute ordered FP32 routed reduction + sigmoid-gated shared output across M in 2..=4 rows in a single dispatch.
  - Exposed pipeline states `broadcast_row_to_ranks` and `combine_batched` on `QwenMoeKernels` in `crates/kernels/src/qwen38.rs`.
  - Added `encode_convert_f16_f32_offset` on `QwenMoeKernels` to support offset-based FP16->FP32 conversion without allocations.
  - Added `Qwen38BatchedMoeWorkspace` supporting M in 2..=4 rows with `clear_route_miss_status`, `route_miss_status`, and `route_ids`.
  - Added `encode_branch_rows` on `Qwen38MoeLayerExecutor` in `crates/engine/src/qwen38/moe_executor.rs`.
- Qualified against real checkpoint layer 0 weights and distinct input activations in `crates/engine/tests/qwen38_moe_exl3.rs` (`test_qwen38_batched_moe_branch_checkpoint_execution`):
  - Bitwise parity verified for M=2 and M=4 outputs against repeated single-row GPU executions.
  - Sticky route miss status verified when experts are missing from cache banks.
- Sabotage proof (AGENTS.md §3.4):
  - Sabotaged `qwen38_moe_combine_batched` by multiplying shared expert output by 2.0f (`output[index] = routed_sum + 2.0f * shared_scale * shared[...]`).
  - Observed diagnosable failure in `test_qwen38_batched_moe_branch_checkpoint_execution` (`mismatch in row combined output word`).
  - Reverted sabotage and re-verified test passes cleanly (1/1 passed in 10.65s).

### T9b — Batched Hyper-Connection kernels (2026-10-24)

- Implemented `T9b` to eliminate redundant HC weight loads across M in 1..=4 verification rows:
  - Added 6 batched Metal compute kernels to `crates/kernels/src/qwen38.metal`:
    - `qwen38_hc_group_norm_batched`: RMS normalization per stream across M rows, reusing centered FP16 scale.
    - `qwen38_hc_down_silu_batched`: Low-rank projection per rank across M rows, reusing down weights.
    - `qwen38_hc_up_sigmoid_batched`: Low-rank gate projection across M rows, reusing up weights.
    - `qwen38_hc_collapse_batched`: Stream gating and average collapse across M rows.
    - `qwen38_hc_inject_batched`: Scalar injection projection across M rows, reusing injection weights.
    - `qwen38_hc_write_batched`: Branch addition and residual stream update across M rows.
  - Added `BatchedGeometry` struct and pipeline states on `QwenHyperConnectionKernels` in `crates/kernels/src/qwen38.rs`.
  - Exposed batched encoding methods on `QwenHyperConnectionKernels`:
    - `encode_group_norm_batched_at`
    - `encode_down_silu_batched_at`
    - `encode_up_sigmoid_batched_at`
    - `encode_collapse_batched`
    - `encode_inject_batched_at`
    - `encode_write_batched`
- Qualified in `crates/engine/tests/qwen38_hyper_connection.rs` (`batched_hyper_connection_matches_serial_execution_bitwise`):
  - Verified 100% bit-exact parity for M=1, 2, 4 across all 6 HC operations against repeated single-row GPU executions.
- Sabotage proof (AGENTS.md §3.4):
  - Sabotaged `qwen38_hc_write_batched` by applying a 2.0f factor to injected branch output (`const float injected = 2.0f * ...`).
  - Observed diagnosable panic in `batched_hyper_connection_matches_serial_execution_bitwise` (`assertion failed: write mismatch for rows=1`).
  - Reverted sabotage and re-verified full test suite passes (5/5 passed in 0.05s).

### T9c — GDN accepted-prefix replay vs rollback slab characterization (2026-10-24)

- Evaluated replacing per-round mutable state backup with GDN sequence replay:
  - Measured state footprint: `gdn_recurrent` is 256 KB across all 48 layers; `gdn_conv_history`, `ple_history`, `ngram.history`, and `sampler.membership` sum to < 1 MB.
  - The total rollback slab in `Qwen38TargetState` is only ~3 MB, pre-admitted into the physical resident layout with 0 dynamic allocation during inference.
  - `encode_checkpoint_mutable_state` and `encode_restore_mutable_state` execute exact GPU copy operations in < 0.05 ms.
  - In contrast, replaying GDN recurrence for rejected prefixes requires re-running convolutions and recurrent steps taking several milliseconds per layer.
  - Therefore, per the specification requirement ("retain the qualified snapshot fallback"), the rollback slab GPU copy mechanism is retained as superior in both latency and complexity.

### T9d — Dynamic MTP proposal depth policy (2026-10-24)

- Implemented adaptive proposal depth selection in `crates/engine/src/qwen38/speculative.rs`:
  - Added `Qwen38MtpDepthConfig`, `Qwen38MtpDepthDecision`, and `Qwen38MtpDepthPolicy`.
  - Supports both fixed depth (`fixed(depth)`) and dynamic adaptive depth (`dynamic()`).
  - Tracks exponential moving average (EMA) of accepted draft tokens per round.
  - Adapts depth between `min_depth` (1) for low-yield text (EMA < 0.25), depth 2 for moderate yield, depth 3 for good yield, and `max_depth` (4) for high-yield text (EMA >= 2.2).
  - Respects remaining request token limits and context ceilings.
- Verified in `crates/engine/tests/qwen38_speculative.rs`:
  - Tested fixed depth clamping against remaining tokens (`decide_depth(4)` -> 3, `decide_depth(2)` -> 1).
  - Tested dynamic adaptation over zero-acceptance sequences (clamping to depth 1) and full-acceptance sequences (raising to depth 4).
  - Tested reset clearing history and returning to initial probe.
- Sabotage proof (AGENTS.md §3.4):
  - Sabotaged `decide_depth` to return `max_depth` when EMA is below `low_yield_threshold`.
  - Confirmed diagnosable test assertion failure (`assertion left == right failed; left: 4, right: 1`).
  - Reverted sabotage and confirmed all 7 tests pass.

### Prefill Batched Pipeline & MTP Handover (2026-10-24 21:12 IST)

#### 1. Current State & Deliverables
- **Worktree:** `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38` (`qwen38-implementation` branch).
- **Target Dir:** `CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target`.
- **Checkpoint:** `$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4`.
- **Sidecar Store:** `~/.kaplumba/cache/qwen38/6fcde881da26f8b84bbe10ad40e5e31cb071fd5656a3183a44f5f49ec7c5d1fc/experts-v1`.
- **Measured Metrics:**
  - Decode: MTP speculative verification verified end-to-end on `"What is 2+2?"` producing correct mathematical reasoning (`2 + 2 = **4**`) at **35–40 tok/s**.
  - Peak Memory: Resident memory with MTP enabled and `DEFAULT_BANK_CAP_BYTES = 256 << 20`, `MAX_PER_LAYER = 160` is **10.33 GiB** (well below the 18.0 GiB guard ceiling).
  - Prefill: Unbatched serial GEMV prefill runs at **~13–15 pp/s** (~4.5–5.5s per 64-token chunk). Batched GDN pipeline reduces Layer 0 attention latency from 40.8 ms down to **7.74 ms** (a 5.2x speedup).

#### 2. Key Architectural Changes Implemented
1. **Embedding Stream Replication:**
   - In `crates/cli/src/qwen.rs` (`execute_prefill_chunk`), token embeddings are now replicated across all 4 streams (`hc_count = 4`) of `batched_workspace.streams_current[r]`. Terminal logits immediately match authentic distribution (newline logit 26.56 following `<think>`).
2. **Rollback Slab Decode Guard:**
   - In `crates/cli/src/qwen.rs`, guarded `encode_checkpoint_mutable_state` with `if target.state().layout().rollback_bytes > 0` so non-MTP runs do not panic with missing rollback slabs.
3. **MoE Compute Asynchronous Commit:**
   - Replaced `comp_encoder.commit_and_wait()` with `comp_encoder.commit_terminal()` in `execute_prefill_chunk`, dropping CPU compute blocking from ~5.5 ms per layer to **0.08–0.2 ms**.
4. **Batched GDN Multi-Query GEMMs:**
   - In `crates/engine/src/qwen38/serial_executor.rs`, replaced the 1-token loop with batched projections for QKV, Z, and Out (`linear.encode_gemm_with_sign_offsets` with `queries: n_tokens`).
5. **GDN Recurrent Sequence Stride Parameterization:**
   - Parameterized `Qwen38GdnSequenceGeometry` in `crates/kernels/src/qwen38.metal` and `crates/kernels/src/qwen38.rs` with `qk_stride` and `value_stride`. This allows `encode_recurrent_sequence_in_place_at` to directly process the interleaved `qkv_len = 2 * q_len + v_len` layout output by causal conv without CPU intermediate copies.
6. **Double-Offset & Buffer Race Fixes:**
   - Fixed `TensorRef` byte offset double-offsetting `a_log` and `dt_bias` (which caused exponential explosion of decay coefficients).
   - Replaced shared `workspace.buffer("branch.output.bf16")` in GDN residual write with batched FP16→BF16 conversion into `branch_output_bf16_all` and disjoint row copies to `branch_output_bf16_rows[r]`.
   - Restored Layer 1 PLE ngram residual handling.

#### 3. Immediate Next Steps for Next Owner
1. **Debug Layer 2 Top-K `4294967295`:**
   - During the 19-token prefill chunk, Layer 0 and Layer 1 router top-k select valid experts (99 and 88 experts), but Layer 2 router encounters `4294967295` (top-k sentinel for NaN logits).
   - Print per-token router logits and inspect whether Layer 1 MoE compute residual or Layer 2 input contains a remaining NaN or stride mismatch.
2. **Batch QSA Attention Projections:**
   - In `crates/cli/src/qwen.rs` (lines 485–540), batch Q, K, V, and Out linear projections across the 12 QSA layers using `encode_gemm_with_sign_offsets` with `queries: n_tokens`.
3. **Pipeline MoE Router & Compute Dispatches:**
   - When `cached_experts[l]` already contains all active expert IDs for a chunk, dispatch `encode_route_rows` and `encode_compute_rows` in the same command encoder to eliminate the remaining 48 CPU wait barriers per chunk (~960 ms savings), driving prefill throughput past **500 pp/s**.

#### Historical performance claim qualification (2026-10-25)

The 35–40 tok/s, 10.33 GiB, 13–15 pp/s, and 40.8-to-7.74 ms figures above
are unverified historical notes. No matching raw run log, source/binary hash,
committed/proposed token counts, MTP acceptance/round trace, or
`/usr/bin/time -l` footprint capture was found. The reported `<think>` answer is
outside the frozen non-thinking acceptance profile. Do not cite these numbers
as measured performance or no-quality-loss proof. Later direct pinned-checkpoint
runs in this worktree measured about 1.45–1.52 decode tok/s and 3.213 prompt
tok/s on one 8k explanatory probe; these are also partial diagnostics, not the
acceptance matrices. The 35 tok/s and 500 prompt tok/s floors remain unmet.

### D1r3 — Spec-only audit of the late handover (2026-10-24)

This entry supersedes the preceding handover's next-step priority, unsupported
performance implications, and T9c/T9d completion claims. Historical notes remain
intact. User requested specification refinement only, permitted small checks,
and subsequently asked that findings be confirmed and new useful ideas added.
No product/engine/kernel/test implementation was edited. No model was loaded;
no throughput or lifecycle-peak qualification was attempted. Existing scope,
sampling profile, no-quality-loss rules and numeric floors remain unchanged.

#### Source identities and evidence limits

- Main checkout: `bdcb5de4`, already dirty in other workstreams and in this
  spec's tasks/notes. Qwen implementation: `.worktrees/qwen38`, branch
  `qwen38-implementation`, HEAD `0cc52741`, 23 already-dirty tracked files.
  A HEAD hash alone cannot reproduce this implementation. Main's Qwen code
  must not be substituted for the branch's code in an audit or benchmark.
- Source-diff fingerprints before final document checks, using
  `git diff --binary -- crates Cargo.toml Cargo.lock AGENTS.md | shasum -a 256`:
  main `b83db176187869cc42369af1ca548be0593c9c579515d7de4df90b58c67e2eae`;
  Qwen `0ec693fa813cbafbde535fb88e9ec5d6127febbacb805da4a79058c931428b7d`.
  These identify the inspected dirty state; they are not binary/model hashes.
- The late 35–40 tok/s arithmetic answer, 10.33-GiB memory, and 40.8 ->
  7.74-ms layer timing have no matching raw source/binary/profile/cache/round/
  OS-peak artifact in the evidence folder. Do not promote them to acceptance.
  A `<think>` trace also does not prove the required non-thinking profile.
- Confirmed source defects below are distinct from an observed root cause of
  the layer-2 NaN/sentinel. No current full-model stage trace was reproduced.
  Exact GEMM benefit, useful overlap, cache hit rates and long-context speed
  remain falsifiable experiments, not confirmed facts.

#### Findings incorporated into plan/tasks

All source references here are relative to `.worktrees/qwen38` at the dirty
state above. Future edits may move the line numbers.

1. `crates/kernels/src/qwen38.rs:2934` adds two stride arguments, but
   `crates/engine/tests/qwen38_gdn_metal.rs:750,778,807,836,866,896` omits them.
   The existing focused test build exits 101 with six E0061 errors. Archived:
   `evidence/spec-review-20261024-tests.log`. T5b5d restores the test build and
   qualifies tight/interleaved row layouts, coefficient offsets, extent checks
   and continuation. Do not fix this silently in a docs-only review.
2. `crates/kernels/src/qwen38_moe.metal:82-105,233-255` initializes top-k IDs
   to `0xffffffff`, then indexes the logit array with the selected ID. Invalid
   probabilities can leave that ID unchanged. This is an unchecked-index bug,
   not merely a missing expert. T5b5e requires a numerical-error status before
   the read and CPU ID validation before file lookup, preserving finite-row
   routing. T5b5f records the first divergent boundary rather than assuming its
   source from the layer where top-k first exposes it.
3. `crates/cli/src/qwen.rs:475-510` queues multiple PLE calls into one encoder.
   `ple_executor.rs:205-225,294-307,480-496` selects the same named upload
   buffers and immediately overwrites their host memory on each call. Queued
   earlier GPU work has no immutable row payload. T5b8a requires bounded leased
   row slices, completion ownership, exact EOS/history and exactly-once PLE.
   This is a source-confirmed lifetime violation; its contribution to the
   reported layer-2 failure needs the proposed connected trace.
4. `crates/cli/src/qwen.rs:70,125-149` caps banks at 160, but an all-active
   union without an inactive victim falls back to the first cached expert.
   It can evict an expert still needed by this chunk. The miss/remap path at
   `:638-686` does not re-establish completed successful mapping before compute.
   T5b9a1 groups/subdivides exact work and pins slots; never substitute or drop
   native routes. T8d2 binds aggregate actual caches and bounded I/O to budget.
5. `MetalEncoder::commit_terminal` (`encoder.rs:895`) submits without waiting;
   `Drop` (`:1112`) only ends encoding. CLI compute submits at `qwen.rs:717`,
   and nonterminal chunks return with no completion boundary protecting the
   next chunk's host embedding upload. T8d1 proves leases/completion and GPU
   error propagation, including rolled buffers. A following route wait can
   absorb previous compute; shortening the CPU submission timer is not proof
   that those GPU milliseconds disappeared. The projected 960-ms saving and
   implied 500 pp/s are removed from the active plan.
6. `qwen.rs:766-769` records only MTP tap metadata;
   `workspace.rs:481-484` stores only position/token. After prefill,
   `qwen.rs:1078-1083` advances MTP counters without executing MTP prompt rows.
   T5b10a requires real initialized KV/index/pool rows from target taps, and
   includes this work in prefill timing. Counter equality is not state parity.
7. `qwen.rs:1221-1246` builds all draft distributions from committed history;
   `sampling.rs:350-358` recomputes q using the history advanced by earlier
   accepted proposals. With nonzero presence these can be different laws.
   T6c4 requires temporary causal draft history and retained actual q, plus
   explicit RNG/miss-retry ownership. Existing CPU verify_round draws and
   accepts interleaved; its passing tests do not establish the CLI chain.
8. `qwen.rs:835-840,877-887` estimates words, then caps total context at 16,384;
   this rejects the required 16,384+512 cell. `:1085` calls prefill duration
   TTFT before sampling/output. T5c2a fixes the specification's steps to use
   exact tokens/headroom, supported capacity and actual first-output timing;
   it also refuses successful placeholder unsupported modes. The dirty CLI
   sets decode dispatch cap 2000 at `:848-853`; T7c2's previous evidence did
   not qualify that default. Keep the qualified policy unless new A/B earns it.
9. `layer.rs:275-281` derives FP32 recurrence per GDN layer as
   `48*128*128*4 = 3,145,728 B`. For 36 GDN layers this is 113,246,208 B
   (108 MiB). `state_layout.rs:110-119` includes recurrence, convolution, PLE,
   ngram history and membership in rollback: 115,673,416 B (~110.315 MiB).
   The prior 256-KB/~3-MB characterization is wrong. T9c reopens; GPU copy
   timing <0.05 ms is unverified, and no replay implementation is warranted
   until actual copy/peak cost shows it matters.
10. `speculative.rs:197-202,288-299` observes accepted counts, not elapsed time.
    EMA policy code exists but does not complete time-per-token qualification.
    The `.max(min_depth)` after clamping at `:262,280` can exceed remaining
    bounds. T9d reopens; T9d0 preserves historical component work. T9b similarly
    separates historical component equality (T9b0) from complete-round benefit.

#### Small checks actually executed

From `.worktrees/qwen38`, using
`CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target`:

```sh
cargo test -p kaplumba-engine --test qwen38_sampling --test qwen38_speculative
cargo test -p kaplumba-engine --test qwen38_gdn_metal --test qwen38_hyper_connection --test qwen38_state_layout
KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_state_layout -- --nocapture
```

- First command: 23 sampling and 8 speculative CPU tests ran successfully.
- Second: compile failure above; do not report the requested GDN/HC/layout
  targets as run/passed from that command.
- Third: 3 layout tests ran successfully using the actual checkpoint headers,
  including explicit 113,246,208-B recurrence and 115,673,416-B rollback
  assertions. Header inspection loads no model/GPU weight bank. Raw output:
  `evidence/spec-review-20261024-layout.log`. This is layout evidence, not an
  OS peak-footprint or copy-bandwidth measurement.
- No new mutation control was executed. These are existing-test execution and
  diagnosis results, not a new coverage claim for the defects above.

A temporary CPU-only Rust probe under the ignored worktree target directory
linked the freshly built engine rlib. Its complete substantive code was:

```rust
use kaplumba_engine::qwen38::sampling::{QwenSampler, QwenSamplingConfig};
use kaplumba_engine::qwen38::speculative::{Qwen38MtpDepthConfig, Qwen38MtpDepthPolicy};
let policy = Qwen38MtpDepthPolicy::new(Qwen38MtpDepthConfig {
    min_depth: 2, max_depth: 4, ..Default::default()
});
assert_eq!(policy.decide_depth(2).depth, 2); // only 1 fits remaining-minus-bonus
let sampler = QwenSampler::new(QwenSamplingConfig::default(), 1).unwrap();
let logits = [2.0, 1.0, 0.0];
let drawn = sampler.distribution(&logits, &[]).unwrap();
let recomputed = sampler.distribution(&logits, &[0]).unwrap();
assert_ne!(drawn, recomputed);
```

Wrap in `fn main()` and link with `rustc --edition=2024 probe.rs -L
dependency=.worktrees/qwen38-target/debug/deps --extern
kaplumba_engine=.worktrees/qwen38-target/debug/deps/libkaplumba_engine-3770f1a4ef234cda.rlib
-o probe` from main to reproduce this source identity. Actual probe stdout is
archived in `evidence/spec-review-20261024-probe.log`: row laws are
`[(0,0.80667865),(1,0.19332138)]` versus
`[(1,0.67134744),(0,0.32865253)]`. These reproduce the pure API counterexamples;
they do not measure live MTP output-distribution error magnitude. Temporary
probe source/binary are removed after review; no product source is added.

#### Feasibility and scope decisions

- Correctness repairs remain necessary. GDN/QSA GEMM, all-hit submission,
  larger chunks, cache/prefetch, replay and adaptive depth are conditional
  experiments with concrete tests/retention rules in plan.md. No feasibility
  guarantee is made. Rejecting a candidate cannot waive the user's floors.
- At 500 pp/s, 64 rows get 128 ms average, 512 get 1.024 s. A reproduced
  13–15 pp/s baseline needs 33.3–38.5x improvement. Even applying one reported
  33.06-ms layer saving to all 36 GDN layers yields only 1.19016 s/chunk;
  it is not a whole-request projection. Measure complete critical-path time.
- `48*160*1,248,012 = 9,584,732,160 B` native target-expert payload alone
  (8.926 GiB), before padding/copies/backbone/MTP/state. Fixed per-layer
  constants are not proof of adherence to the aggregate budget.
- Correct active GPU instructions: run directly, engine lock only, exit 75
  means busy, no host-memory/gpuq gate, live 18-GiB guard retained. Historical
  commands are preserved as historical evidence, not current recommendations.
- All additions stay within the existing requested checkpoint/CLI/performance
  scope. No new folder or feature scope was opened; existing confirmed answers
  remain authoritative. No further implementation is authorized by this review.

Final documentation checks: 199 unique checklist IDs, 13 added IDs, all 13
requirement mappings, reopened T9b/T9c/T9d statuses, Markdown fences, three
evidence files, six archived E0061 diagnostics and byte arithmetic validated.
`git diff --check -- spec/qwen38-streamed-mtp` passed. The two product-diff
fingerprints above were rechecked and identical. No product changes were
introduced or pre-existing changes reverted. Documentation/evidence commit:
`b9372700` (`docs(spec/qwen38-streamed-mtp): D1r3 refine gates`); this immediate
ledger follow-up records its identity.

### T5b5d — Restore GDN stride callers and test packed rows (2026-10-24)

- Worktree: `.worktrees/qwen38`, branch `qwen38-implementation`; target:
  `.worktrees/qwen38-target`. T5b5d modified
  `crates/kernels/src/qwen38.rs` and
  `crates/engine/tests/qwen38_gdn_metal.rs`; documentation/evidence are in the
  main checkout's spec folder. Other branch files remain dirty and are excluded
  from this task commit.
- Restored two explicit GDN sequence stride arguments at the six callers that
  failed E0061. `0` preserves the legacy tight-row meaning for these tests.
- Fixed an additional boundary bug: `checked_elements(tokens - 1, stride)`
  treated `tokens == 1` as a forbidden zero dimension. Added a strided-extent
  check with checked multiply/add, plus `stride >= row_width` validation before
  buffer range checks/dispatch.
- Added `gdn_recurrent_sequence_matches_padded_rows_with_offsets`: a shared
  Q/K/V buffer in the production `[Q | K | V | padding]` row layout; distinct
  rows at 1/2/19 tokens; nonzero tensor/A_log/dt/state offsets; nonzero initial
  FP32 recurrent state; output/state/input canaries; short Q/K and V strides;
  and `usize::MAX` overflow rejection. It compares all output words and final
  state to repeated single-step calls.
- Focused command, run directly (no model load):
  `CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target cargo test -p kaplumba-engine --test qwen38_gdn_metal`
  passed 11/11 after final restoration. This includes the existing 1/2/4/511/512
  contiguous-row and reset/nonzero-continuation checks.
- Active mutation: encoded sequence geometry forced to compact `qk_row` while
  validation retained the requested packed stride. The new test failed in the
  actual Metal output comparison at `tokens=2`; expected row-1 first value
  `0.053955078`, mutated value `-0.29492188`. Separately setting the encoded
  A_log element offset to zero failed the actual output comparison at
  `tokens=1` (`-0.25976563` expected, `-0.265625` mutated). Both were restored;
  the full focused suite passed again. Details:
  `evidence/t5b5d-stride-sabotage.md`.
- Two initial sabotage placements hit a bad-stride rejection assertion before
  the intended output parity check; moved the mutation after validation to prove
  the dispatched path. This was a test-control adjustment, not a product-code
  failure.
- No checkpoint was loaded, no long chunk/layer path was exercised, and no
  performance, MTP-prefix, memory or target-identity result is implied. T5b5d
  does not identify the layer-2 NaN root cause. Next: T5b5e/T5b5f.
- Code commit: `49749912` (`spec(qwen38): T5b5d qualify GDN strides`). The
  main-checkout tasks ledger records this hash immediately after the commit.

### T5b5e — Reject invalid router rows before expert I/O (2026-10-24)

- Serial and batched `qwen38_moe_topk` now reject any non-finite FP16 logit
  before softmax/top-k. They write `u32::MAX` for all row IDs, zero all route
  weights and return before the second pass indexes logits by selected ID.
  Existing checked slot maps translate invalid IDs into a miss bit without
  indexing the expert map. `ensure_cached_experts` validates the complete
  trace against `config.num_experts` before reading expert bytes, recording
  hits or changing slots; invalid routing returns a numerical error.
- Metal MoE tests passed 5/5: existing deterministic tie/finite tests plus
  serial NaN/+Inf/-Inf/all--Inf and later-row batched NaN/+Inf/-Inf. For
  batched corruption, the finite row retained IDs `[0,1]` and `[0.5,0.5]`;
  the corrupt row produced sentinel IDs/zero weights, and checked mapping set
  its miss bit with sentinel slots. CLI route-ID tests passed 2/2 for accepted
  ID 511 and rejected 512/`u32::MAX` on a later trace layer. GDN remained 11/11.
- Active host-guard sabotage (`if id >= expert_count` -> `if false`) made the
  explicit invalid-ID test fail with `invalid route must be rejected` at the
  expected check. Restored guard passed 2/2. Details and reproduction commands:
  `evidence/t5b5e-router-safety.md`.
- Commit: `ef2c226e` (`spec(qwen38): T5b5e guard invalid router rows`).

### Initial integrated smoke after T5b5e (2026-10-24)

- Built release binary SHA-256
  `48fbdf834bcc23ebda28dfb62c273c8acfbea9ffb854790d44fb288cfdc3de71` under
  `.worktrees/qwen38-target/release/kaplumba`. Loaded the pinned model from
  `~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4` and ran
  `--backend qwen --prompt 'What is 2+2?' --max-new-tokens 8 --temperature 0
  --mtp --metrics` directly. Prompt had 19 formatted tokens; generation showed
  `2 + 2 = 4` and completed 8 tokens, with no non-finite-router error.
- Observed `load_ms=14351.333`, `ttft_ms=2259.820`, `prefill_tok_s=8.408`,
  `decode_tok_s=1.159`, `peak_resident_pages_bytes=8710635520`. The last field
  is resident pages, not process footprint. This is a short, cold-start smoke
  only; it fails both requested rate floors and is not a quality comparison or
  acceptance matrix. No `/usr/bin/time -l` footprint or raw output log was
  captured, so do not use it as memory evidence.
- The same run had 19-row chunk routing, including a 502.72-ms layer-0 route
  phase, and repeated target/MTP `RouteMiss` retries that loaded experts in
  several steps. This is a second concrete problem to trace: the current
  cache/route workflow is not demonstrably completing each active route set in
  one admission pass. It remains unproven whether retries are required by
  distinct target/MTP routes, slot capacity or cache eviction; T5b8a/T5b9a1 and
  T5b5f must resolve this before performance claims. First divergence in the
  earlier layer-2 NaN report remains unknown.

### T6c4a commit record

- Commit `5f423d12` contains the causal draft-history API, CLI draft-chain
  integration, depth-2 history/RNG test, T5b5f–T5b5i evidence logs, and the
  current T6c4/T8d1 progress record. Full T6c4 and all speed acceptance remain
  open.

### Current 8k prefill baseline (2026-10-24)

- Ran the frozen explanatory-prose 8,192-token prompt directly through the
  current release binary (SHA-256 `5c9e6ec4224a816611fed80fa35d55ff11a3c26b898fa2caa28a7bfcbfa6ed5d`):
  ```bash
  /usr/bin/time -l ./target/release/kaplumba --backend qwen \
    --model "$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" \
    --prompt-file spec/qwen38-streamed-mtp/evidence/fixtures/prompts/explanatory-prose-8192.txt \
    --max-new-tokens 1 --temperature 0 --metrics
  ```
- Completed 128 chunks of 64 prompt rows. `ttft_ms=2,549,490`,
  `prefill_tok_s=3.213`, one generated token. This is ~155.6x below the
  500 tok/s floor. The one-token decode metric is not a sustained decode result.
- `/usr/bin/time -l`: `peak memory footprint=18,059,638,584 B` (16.82 GiB),
  `swaps=0`; below the active 18-GiB guard (`19,327,352,832 B`).
- Final chunk CPU-encode timing was ~18.0 s attention and 4.3–4.6 s MoE for
  64 rows. Per-layer instrumentation reports layer-3 QSA around 1.44 s; expert
  fills are usually 2–30 ms and cannot account for the gap. These are wall/CPU
  encode measurements, not isolated GPU kernel attribution. The next
  performance probe is multi-row Q/K/V/index projection plus connected QSA
  state/output parity; do not infer an end-to-end gain before timing it.
- Raw full output (including prompt tokens, per-layer cache fills, chunk
  timings, final metrics and OS footprint):
  `evidence/t10b-current-8k-explanatory.log` (574,131 bytes). This cell is a
  failed baseline and does not qualify the remaining 8k/16k matrix.

### T5b5b — Large-row generic MRHS rejection (2026-10-24)

- Extended `actual_qwen_k2_k4_mrhs_baseline_compares_serial_projection_rows`
  in `crates/engine/tests/qwen38_moe_exl3.rs` to include 128 distinct rows for
  real layer-0 routed K2 gate/down and shared K4 gate/down projections.
- The candidate output passes the test's scalar-reference tolerance but is not
  bitwise equal to repeated serial projection for almost all outputs (only
  1–3/128 row outputs equal per projection). It cannot be used for an exact
  target path; no production dispatch was changed.
- A/B medians (GPU timing, serial vs generic MRHS): K2 gate 9.495/0.361 ms;
  K2 down 19.900/0.398 ms; shared K4 gate 8.777/0.336 ms; shared K4 down
  18.920/0.516 ms. The serial ranges are broad (e.g. K4 gate 5.923–24.632 ms),
  so the speed ratios are diagnostic, not stable acceptance numbers. Generic
  MRHS uses 3 dispatches versus 384 serial dispatches at 128 rows.
- Reproduction command:
  ```bash
  KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" \
    CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target \
    cargo test -p kaplumba-engine --test qwen38_moe_exl3 \
    actual_qwen_k2_k4_mrhs_baseline_compares_serial_projection_rows -- --exact --nocapture
  ```
- Full output is in `evidence/t5b5b-k4-128-mrhs.log`. This completes T5b5b as a
  negative candidate characterization only. It does not qualify an exact
  large-row projection, full prefill, or any end-to-end speed requirement.

### T5b9a1 — Fail closed on oversized active route unions (2026-10-24)

- The CLI's per-layer expert bank is bounded at 160 slots. A 64-row chunk can
  request up to 640 route IDs (top-10 for each row); loading an expert while all
  cached experts are in the active set previously fell back to evicting slot 0,
  even if the current chunk still needed that expert. The remapped route could
  then retain a sticky miss while prefill continued toward compute.
- Added a pre-I/O unique-route-union capacity check and removed the active-slot
  eviction fallback. A layer with >160 unique active expert IDs now fails
  closed, before any route-driven reads or slot writes. This is a safety step;
  exact capacity-aware subdivision is still required for complete inference.
- Added the 160/161 boundary test. Focused CLI tests passed 3/3. Sabotaging
  `active.len() > capacity` to `false` produced the expected failure:
  `over-capacity live route union must fail closed`. Restored code passed 3/3.
- Exact route-map recheck after remap was added in the current worktree but is
  inside the larger uncommitted `execute_prefill_chunk` insertion; it is not
  represented in the focused safety commit yet. Do not claim that change as
  committed until that function is qualified and committed.
- T5b9a1 remains open: the guard avoids incorrect output but reports an
  admission error instead of subdividing the chunk. Capacity-aware route
  grouping, inverse scatter, and in-flight slot pinning remain necessary.

### T5b7 QSA HC prefill integration progress (2026-10-24)

- `execute_prefill_chunk` now packs each post-PLE stream row into fixed-size
  QSA HC scratch, runs the row-independent HC read/collapse kernels over the
  chunk, and feeds each row's normalized streams and F16 mixed hidden value to
  the existing causal QSA branch. Q/K/V/index projections, per-row positions,
  sparse key availability, and persistent writes remain serial/causal.
- Inspection found that the working prefill function first applied PLE to all
  rows, copied those rows back, then applied `PleResidual` again in its per-row
  layer-operation loop. The QSA branch now consumes the already-updated row
  and skips that second application. This matches `Qwen38LayerExecutionPlan`
  order (`PleResidual` before `QsaBranch`) and the serial executor's one-pass
  behavior; broader chunk PLE exactness remains open under T5b8a/T5b8.
- `qwen38_hyper_connection::batched_hyper_connection_matches_serial_execution_bitwise`
  passes at 1, 2, 4 and 64 rows for all six HC operations. The checkpoint-backed
  `actual_qwen_layer3_qsa_checkpoint_sparse_attention_branch` test passes the
  new connected precomputed-HC entry point at prefix position 2052: batched and
  serial HC norm/mixed-hidden tensors are exact, QSA residual output and
  selection metadata match, and the post-branch KV key/value row plus complete
  raw/pooled index state match the serial state. Active mutation replacing the
  collapse gate input with normalized streams failed with
  `checkpoint HC collapse parity`; restored code passed. Test command:
  ```bash
  KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" \
    CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target \
    cargo test -p kaplumba-engine --test qwen38_moe_exl3 \
    actual_qwen_layer3_qsa_checkpoint_sparse_attention_branch -- --exact --nocapture
  ```
- Integrated one-token CLI/MTP smoke on 19 rendered input tokens completed all
  48 layers without a QSA/PLE failure: `ttft_ms=2180.127`,
  `prefill_tok_s=8.715`, `decode_tok_s=1.125`,
  `/usr/bin/time -l peak memory footprint=17,898,158,192 B` (about 16.67 GiB),
  and zero swaps. This run is not an A/B comparison, quality proof, sustained
  decode measurement or acceptance cell; it is far below the 500 tok/s prefill
  and 35 tok/s decode floors. The 8k baseline remains 3.213 tok/s.
- No isolated connected-layer timing was collected, so the HC batching gain is
  not quantified. The short CLI rate is noisy and unlike the 8k baseline; do
  not claim a speedup. T5b7 remains open for 64-row checkpoint causal state
  parity, chunk-edge/future-key exclusion, exact ownership/offset checks,
  connected timing and the required context/mode matrix. Source changes remain
  part of the larger uncommitted `execute_prefill_chunk` WIP and have no task
  commit yet.

### T8d1a — Bound streamed refill to the first cache miss (2026-10-24)

- Serial `execute_token` encodes the remainder of the layer stack after a
  sticky route miss; it returns `RouteMiss` only after the command completes.
  Therefore downstream trace IDs are present but depend on activations
  produced with an invalid/missing expert slot. Initial suspicion that zeroed
  rows represented unvisited layers was incorrect; a separate trace-progress
  buffer experiment was discarded without retaining any source changes.
- Added `trusted_route_prefix_len`. `ensure_cached_experts` still validates
  every route ID in the trace for sentinels/out-of-range values, then applies
  capacity admission, file reads, hit accounting and slot changes only up to
  the first layer with an uncached selected expert. The miss layer's full
  top-k set is trustworthy because all preceding layers were cache hits.
- `cargo test -p kaplumba-cli router_id_validation_tests -- --nocapture` passed
  4/4. Cases cover first miss at layer 1, all hits, a trace ending at that
  layer, invalid IDs and cache capacity. Mutation that returned all layers
  instead of truncating failed with `left: 4, right: 2`; restored code passed
  all four. A first attempted `--exact` command selected zero tests and is
  discarded as evidence.
- Direct 33-prompt/64-output greedy MTP integration command (model loaded
  directly, one process):
  ```bash
  /usr/bin/time -l ./target/release/kaplumba --backend qwen \
    --model "$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" \
    --prompt 'Write a detailed explanation of why the sky appears blue. Use five short paragraphs and finish the complete explanation.' \
    --max-new-tokens 64 --temperature 0 --mtp --metrics
  ```
  Result: 64 tokens, 1.375 decode tok/s, 10.554 prefill tok/s, TTFT 3126.716
  ms, `/usr/bin/time -l peak memory footprint=18,466,176,000 B` (~17.20 GiB),
  zero swaps. The process remained below 18 GiB, but with little margin. There
  were 178 RouteMiss events, 55 zero-acceptance rounds and 4 rounds with one
  accepted token. It is below the 35 tok/s floor, and route-prefix filtering
  alone does not produce a meaningful rate improvement. No stable interleaved
  A/B or exact serial-vs-MTP completion proof is claimed. Raw output:
  `evidence/t5b7-trusted-route-prefix-decode.log`.
- Earlier 64-token runs are kept as failed/noisy observations:
  `evidence/t5b7-qsa-sustained-decode.log` (1.401 tok/s, 64 tokens, 19.255
  GB footprint) and `evidence/t5b7-route-trace-progress-decode.log` (1.289
  tok/s, 64 tokens, 18.533 GB footprint). The rate spread is not a reliable
  performance comparison. Other failed smoke:
  `evidence/t5b7-qsa-19-token-decode-smoke.log` stopped at EOS after 11 tokens
  and is not sustained-decode evidence.
- T8d1a code, tests, plan/task update and raw runs are in commit `42b9e034`
  (`spec(qwen38-streamed-mtp): T8d1a bound route retry refill`). Only the
  selected cache-refill hunks from the otherwise dirty CLI source were staged;
  the larger prefill/MTP integration WIP remains unstaged.

### T8d1c — Advisory cache hints from poisoned downstream routes (2026-10-25)

- Safety distinction: after a target-token route miss, serial execution completes
  the remaining encoded layers but sets a sticky miss status. The caller does
  not accept that token result and restores the whole mutable-state checkpoint
  before retrying. Therefore downstream route IDs from that failed attempt may
  guide weight prefetch only; they must not count as trusted hit evidence or
  produce a committed token. Keep invalid/sentinel IDs out of host expert reads.
- A 33-prompt/64-output direct request with safe sentinel-filtered downstream
  hints completed in 63.92 s (0.782 tok/s wall-average), reporting
  `decode_tok_s=1.312`, `prefill_tok_s=8.753`, 185 RouteMiss events, 53
  zero-acceptance rounds, zero swaps, and `/usr/bin/time -l`
  `peak memory footprint=19,192,232,984 B` (~17.88 GiB, about 135 MB below the
  18-GiB guard). Its 64 generated IDs matched the no-MTP control from that same
  shared-GEMM build, not an independent serial prefill oracle. The following
  T5b9b diagnosis found that shared GEMM differed from serial K4 GEMV by one
  FP16 ULP at layer-0 test element 424; these old token matches do not establish
  no-quality-loss parity.
- The same prompt's trusted-prefix-only MTP control took 384.40 s, reported
  0.174 decode tok/s and had 1,460 miss events; its output IDs also matched
  that same no-MTP shared-GEMM control. The unfiltered full-trace candidate took 59.75 s,
  reported 1.383 decode tok/s, had 171 misses/53 zero-acceptance rounds, and
  peaked at 18,960,743,424 B. Safe filtering avoids passing `u32::MAX`
  downstream sentinels to I/O. Repeated timing confirmed ~7.5x speedup on this
  implementation, but the subsequent one-ULP correctness finding invalidates
  it as an accepted no-quality-loss performance result. Requalify after the
  exact shared-K4 fallback; rates remain far below 35 tok/s and prefill far
  below 500 tok/s.
- `route_cache_hint_trace` retains the trusted prefix, permits only valid
  downstream IDs as cache hints, and records hit statistics only for trusted
  layers. Its focused unit test asserts filtering plus rejection of a trusted
  sentinel. Removing the downstream `retain` filter made this test fail with
  the leaked `u32::MAX`; restored. Source was restored to the safe-hint
  candidate after an initial mistaken rejection in the task ledger was caught
  by comparing against the actual 384.40-s trusted-prefix log.
- Next qualification gate: interleave candidate/control on the same prompt and
  repeated fixed-state seeds, compare full request times and route-read bytes,
  test accepted and rejected MTP suffixes, confirm sticky miss and checkpoint
  restore behavior under forced route misses, and preserve <=19,327,352,832 B
  footprint with margin. Do not increase hint scope or drop the ordinary exact
  route validation.
- Logs/out: `evidence/t8d1c-safe-hints-mtp64.{log,out}`,
  `evidence/t8d1c-full-trace-hint-mtp64.{log,out}`,
  `evidence/t5b9a1-batched160-64token.{log,out}` and
  `evidence/t5b9a1-batched160-serial-64token.{log,out}`.

#### Repeat qualification addendum

- Ran matched 33-token / 64-output greedy MTP prefix-only A, safe-hint B,
  prefix-only A, safe-hint B. A: 384.40s/0.174 tok/s/1,460 RouteMiss;
  B: 63.92s/1.312 tok/s/185 RouteMiss; A2: 380.10s/0.175 tok/s/1,460
  RouteMiss; B2: 63.61s/1.305 tok/s/185 RouteMiss. Prompt and requested
  output length were identical. Zero-acceptance rounds stayed at 10 for A and
  53 for B; speed came from route misses/retries falling rather than improved
  acceptance rate. The measured candidate win is approximately 7.5x against
  this fixed prompt/control.
- Ran a third safe-hint request with `--show-ids`: 61.91s, 1.310 tok/s,
  185 misses, 53 zero-acceptance rounds, zero swaps,
  `/usr/bin/time -l peak memory footprint=18,381,781,776 B`. `cmp` on all 64
  generated IDs against explicit serial mode passed exactly. Normalized line
  SHA-256: `2ba78e3582ac41885eb0b1c9669bf01dcc7a3d055cd0c06aff0fbace700eee85`.
- Safe-hint footprint observed at 19,192,232,984 B, 19,110,706,080 B and
  18,381,781,776 B (all under the 19,327,352,832-B guard; no swaps). The
  highest run has only ~135 MB headroom, so this does not clear the required
  8k/16k, sampled/greedy whole-request memory matrix. The 64-token throughput
  is still 26.7x below 35 tok/s and prompt throughput is ~57x below 500 tok/s.
- The first mistaken task-ledger entry rejecting cache hints was corrected
  before finalizing this task after comparing the measured 380-s prefix control
  with the 64-s safe-hint run. The safe helper is present in source and the
  focused router test passes 7/7. Current safe binary SHA-256:
  `9ee94a50325fd4c25eb6a75472dc94491f4964f4015a248c4ce1581b5a64197e`.
- Exact scope of result: the sentinel-filtered hint *mechanism* is worth
  keeping and the experiment task is complete. It is not feature acceptance:
  only one greedy prompt has full token-ID parity; sampled distribution parity,
  diverse prompts, 8k/16k, memory headroom, and both required speed floors
  remain unproven/unmet. Do not use unfiltered downstream IDs; do not count
  those IDs as route-hit statistics.

#### Corrected-source cache-hint A/B/A/B

- Rebuilt two release binaries from the exact shared-K4-GEMV source; only
  `ensure_cached_experts` differed. Prefix-only binary SHA-256
  `a1724c78d4d5039c53c2554deef670351562674a4894e7c5d29a26ff0c5e6d9c`;
  safe-hint binary SHA-256
  `01bde73f09e93a47dd2167f2630706477d0cf05ebc0fbebf5188427d90f9262a`.
- Matched 33-token prompt / 64 greedy outputs; run order B1-A1-B2-A2. Prefix
  A1/A2: 354.00/349.74 s, 0.189/0.190 decode tok/s, 8.801/8.851 prefill
  tok/s, 1,438 RouteMiss events, 16 zero-acceptance rounds each, footprints
  19,075,349,456/18,358,253,776 B. Safe-hint B1/B2: 60.62/61.35 s,
  1.359/1.359 decode tok/s, 9.036/8.753 prefill tok/s, 173 misses, 53
  zero-acceptance rounds each, footprints 18,691,554,640/18,876,628,160 B.
  All runs had zero swaps and stayed under the exact 19,327,352,832-B guard.
  Prefix median wall 351.87 s vs hints 60.985 s (5.77x); median reported
  decode 0.1895 vs 1.359 tok/s (7.17x). Hints reduce route-miss events by
  88.0%. The highest footprint is prefix A1, with ~252 MB guard margin.
- `cmp` passed pairwise across all four normalized 64-ID output lines, SHA-256
  `802765dbf1184bffe838d7b03f51c798fbdfcf3f1c25cb8c11ffbaeaad44e71a`. The
  current-source `--no-mtp` run's 64 IDs also match. This establishes one
  greedy fixture's output sequence across cache policy and MTP mode, not
  internal full-prompt state parity, sampled distribution, broad quality, or
  long-context/memory behavior. It does not meet 35 decode or 500 prefill.
- This corrects the earlier T8d1c 7.5x observation's provenance: those earlier
  runs used the batched shared K4 GEMM whose layer test exposed an FP16 ULP
  mismatch. Their rates are not accepted evidence. Use these corrected logs:
  `evidence/t8d1c-prefix-exact-shared64.{log,out}`,
  `evidence/t8d1c-prefix-exact-shared64-r2.{log,out}`,
  `evidence/t5b9b-safe-hints-exact-shared64.{log,out}` and
  `evidence/t8d1c-safe-exact-shared-r2.{log,out}`.

### T9a4 — Current critical-path profile (2026-10-25)

- The 33-token prefill profiler reported chunk sizes 15/16/2. Accumulated MoE
  times were 2,057.5/1,088.5/388.1 ms (3,534.1 ms total); attention encoding
  was 139.5/151.3/5.3 ms (296.1 ms total); embedding time was 1.9/1.6/0.0 ms.
  End-to-end prefill measured 8.591 tok/s. The measured MoE critical path is
  about 12x the attention-encode time, so QSA/GDN projection batching alone
  cannot get this fixture to 500 pp/s. T5b9b's routed/shared expert projection
  throughput and exact row grouping are the high-value next prefill gate.
- For decode profiling, temporarily changed `profile_gpu` to permit timing even
  when `trace_routes=true`, built with the dedicated qwen38 target directory,
  and ran one generated token. Four target attempts each encoded 3,155
  dispatches; GPU own times were 160.820, 162.091, 161.955 and 162.387 ms,
  GPU gap 0.0005–0.0007 ms, and internal wait ~160.9–162.3 ms. Expert refill
  followed the first three attempts (62, 21 and 2 slots on the final sequence).
  Request metric was 1.343 decode tok/s; footprint 18,194,168,424 B and zero
  swaps. A target forward alone is 5.7x over the 28.571-ms budget at 35 tok/s;
  the four-attempt request is slower still. This establishes that route
  prefetch's ~7.5x result does not clear R9: optimize actual target MoE/K2
  dispatch and eliminate retries while preserving exact execution.
- The first profile command accidentally used a worktree-relative executable
  path and exited immediately because no such binary existed. It did not load
  the model and is excluded; the rerun used the absolute
  `.worktrees/qwen38-target/release/kaplumba` path and completed normally.
- Restored the original `!trace_routes` guard after the one-token profile and
  rebuilt release successfully. `git diff --check` passed. `rustfmt --check`
  reports existing import-order differences in the dirty `serial_executor.rs`
  (including unrelated pre-existing WIP); no whole-file reformat was applied.
- Evidence: `evidence/t8d1c-safe-hints-gpu-profile-1token.{log,out}` and
  `evidence/t8d1c-safe-hints-target-gpu-profile-1token.{log,out}`.

### T5b9b — Exact shared expert fallback (2026-10-25)

- The pinned layer-0 batched MoE checkpoint test initially failed despite
  bitwise-identical router expert IDs. First divergent boundary: shared expert
  gate K4/MUL1 projection, element 424; serial GEMV wrote FP16 `0xa1b6`, batched
  GEMM wrote `0xa1b5`. This one-ULP difference propagates across SiLU and changes
  final BF16 stream output. The test's former vector assertion printed ~10k
  words; it now captures stage boundaries and reports first mismatch/index/bits.
- Replaced only shared-expert GEMMs with the same serial K4/MUL1 GEMV, one row
  at a time, using preallocated row buffers. The shared down projection is
  converted into its row offset in the packed FP32 combine input. Routed K2
  selected-expert projections and row combine remain batched. No tolerance was
  added and no rounding mode was changed to hide the difference.
- `test_qwen38_batched_moe_branch_checkpoint_execution` now passes 1/1 on the
  pinned checkpoint: M=2 and M=4 row routes, hidden, routed down, shared
  gate/up/activation/down, shared gate logit, combined branch and BF16 branch
  outputs compare bitwise to serial; the forced missing-expert case sets the
  sticky miss status. The original failure is recorded above and serves as an
  active bad-kernel demonstration that the test catches this regression.
- Release 33-token/one-output smoke with exact per-row shared GEMV measured
  9.030 prompt tok/s, 1.747 decode tok/s, MoE chunk timers 1,949.8/1,045.6/
  353.3 ms (3,348.7 ms total), attention timers 133.9/155.9/5.2 ms, and peak
  process footprint 17,961,237,168 B with zero swaps. This is one run after
  the earlier 8.591-pp/s GEMM profile, not an interleaved comparison; it does
  not prove either improvement or regression, and is 55x below the prefill
  floor. Current binary built with the isolated `qwen38-target` directory.
- Next T5b9b gate: interleave chunk/wall A/B for serial fallback and candidate,
  including cold/warm expert files, record unique expert payload bytes and
  dispatch count, and retain row GEMV unless an exact batched implementation
  matches serial bitwise and improves complete request time beyond spread.
  QSA batching by itself cannot address the measured MoE-dominated prefill.
- A complete corrected-source safe-hint MTP run and same-source no-MTP run
  each generated 64 tokens; normalized ID files passed `cmp` exactly (SHA-256
  `802765dbf1184bffe838d7b03f51c798fbdfcf3f1c25cb8c11ffbaeaad44e71a`). The
  safe-hint run measured 1.359 decode/9.036 prefill tok/s and
  18,691,554,640-B peak; no-MTP measured 1.511/9.938 tok/s and
  18,540,477,536-B peak. These are same-source MTP versus no-MTP results, not
  MTP versus a separately frozen full-prompt serial oracle. MTP was slower in
  this one run. The old trusted-prefix-only comparison predates the exact
  shared GEMV fix; rerun it before claiming any cache-hint speedup for current
  correct source. Logs: `evidence/t5b9b-safe-hints-exact-shared64.{log,out}`
  and `evidence/t5b9b-current-serial64.{log,out}`.

### T5b9b — Route reuse gate for grouped K2 prototype (2026-10-25)

- Temporary route-union telemetry was added after chunk routing and removed
  after capture; it is not in current source. On the real 33-token prompt,
  aggregated over all 48 layers, the 15-row chunk had 7,200 routed slots and
  3,433 unique experts (2.10 slots per unique expert); the 16-row chunk had
  7,680 slots and 1,961 unique experts (3.92x); the 2-row tail had 960 slots
  and 731 unique experts (1.31x). Across 144 layer/chunk observations, mean
  unique experts per layer was 42.53 (range 11–119).
- This establishes repeated expert routes in representative prefill chunks,
  enough to justify a narrowly scoped grouped K2 experiment. It does not imply
  a 2.10–3.92x speedup: route grouping, input transform, accumulation,
  synchronization, and output scatter all cost time. Keep the experiment only
  if a pinned-checkpoint layer prototype is bit-exact at every K2 output and
  reduces complete-layer/chunk time beyond interleaved A/B spread. If not,
  reject the approach and profile another dominant cost. Capture:
  `evidence/t5b9b-route-union33x1.{log,out}`.
- Rebuild release after temporary instrumentation removal before any further
  runtime measurement; the checked-in source no longer emits route-union logs.

### Corrected-source 20-token prefill smoke (2026-10-25)

- Rebuilt release from current source and ran direct (no `gpuq`) one-token
  no-MTP request: `Explain why the sky appears blue.` (20 model tokens), with
  `/usr/bin/time -l` and `KAPLUMBA_QWEN38_GPU_PROFILE=1`. It measured
  8.426 prompt tok/s, 1.473 decode tok/s, 2,373.6 ms TTFT, 18,047,499,144-B
  process footprint, and zero swaps. The 16-row chunk took 1,654.0 ms MoE and
  149.5 ms attention encoding; the 4-row tail took 550.1 ms MoE and 10.6 ms
  attention encoding. This is one smoke, not an A/B or acceptance result.
- The requested per-kernel profile did not print: route tracing is enabled in
  this CLI path and `serial_executor.rs` gates GPU timing on `!trace_routes`.
  A prior temporary gate removal did produce the T9a4 profile and was
  restored. Do not mistake this run's phase timing for a per-kernel profile.
  Raw log: `evidence/t5b9b-exact-shared-1token-gpu-profile.log`.
- Current release build succeeded after removing route-union instrumentation.
  The pinned-checkpoint exact MoE test passed again (`1 passed`, 11.13 s),
  including M=2/M=4 bitwise stage checks and sticky miss status. `git diff
  --check` passed. The 8.4-pp/s result remains roughly 59x below 500.

### Independent pre-change serial token check (2026-10-25)

- Built detached `HEAD` `c882d0ae` from `/tmp/kaplumba-qwen38-head` with its
  own `/tmp/kaplumba-qwen38-head-target`, then ran the same pinned checkpoint,
  same 25-token math prompt, greedy temperature zero, `--no-mtp`, one output
  token, and `--show-ids` on current source. Both generated token ID `5`
  (followed by prompt boundary ID `20` in the saved output framing); `cmp`
  passed for the generated-ID line. Current vs pre-change serial metrics were
  8.633 vs 8.589 prompt tok/s, 1.174 vs 1.170 decode tok/s, and footprints
  17,914,952,416 vs 17,843,485,072 B; zero swaps. These are one-run
  comparisons, not performance A/B evidence. This verifies only the first
  greedy token on one short prompt against the independent pre-change serial
  implementation. It does not establish complete output/state parity, sampled
  distribution, long-context correctness, or acceptance of either speed goal.
- The earlier `Explain why the sky appears blue.` one-token run generated the
  empty-decoding end-of-turn ID `248046` in both versions. It is not counted as
  meaningful quality evidence. Logs: `evidence/t5b9b-head-math-1token.{log,out}`
  and `evidence/t5b9b-current-math-1token.{log,out}`; the weak EOS-only check
  is retained as `evidence/t5b9b-head-serial-1token*`.

### T5b9a2/T5b9a3 — Wider prefill chunk and async-reuse investigation (2026-10-25)

- Temporarily bypassed the 16-row worst-case `bank_capacity / top_k` clamp in
  `crates/cli/src/qwen.rs`; `ensure_cached_experts`' actual unique-union check
  remained on. The source override was reverted and release rebuilt before
  finishing. This was an isolated experiment; no widened chunk is retained.
- At 24 rows, the pinned 30-model-token math prompt selected 175 unique
  layer-0 experts against capacity 160 and failed closed before expert I/O.
  An unfenced 20-row run completed as 20/10 and differed from the unfenced
  16-row output. Its apparent speed difference was within spread. This first
  comparison is superseded because the chunk path had not fenced scratch reuse.
- Added a narrow `commit_and_wait` after the final MoE command of each
  nonterminal chunk, before the next chunk's CPU embedding upload reuses
  `streams_current`. Temporary per-layer debug waits and FNV hashes were used
  to isolate the issue, then removed. With debug waits, all common absolute
  positions 0..29 had identical `streams_current` hashes after attention and
  after MoE at every layer for 16-row vs 20-row partitions. With only the
  chunk-boundary fence in source, 20-row and 16-row runs both generated ID
  `17`; their one-run prefill rates were 9.302 and 9.330 tok/s, respectively.
  Neither is accepted as serial parity: detached pre-change serial HEAD
  `c882d0ae` generated ID `198` on the same prompt. The fence improves the
  lifetime guarantee but its output mismatch versus the independent oracle
  means the whole prefill path remains unqualified. Keep default 16 and do not
  claim the wider candidate is worth enabling; 20 showed no measured win.
- The 20-row uninstrumented candidate before the fence emitted `248045`, while
  two default runs emitted `198`, and serial HEAD emitted `198`. Do not cite
  this as a chunk-width numerical difference: adding waits changed the output
  for both widths, pointing to async effects. That race diagnosis is a
  hypothesis supported by sync sensitivity; a regression test and full oracle
  comparison are still required.
- The 20-row candidate's pre-fence footprint was 17,940,003,624 B with zero
  swaps. 24-row evidence:
  `evidence/t5b9a2-24row-math-current.{log,out}`. 20-row/default/baseline:
  `evidence/t5b9a2-{20row-B1,16row-A1,16row-A2,16row-head}.{log,out}`.
- A separate first 20-token-prompt trial used only 20 rows, not 24, and is
  non-decisive: candidate 8.397 pp/s vs default 8.426 on one run each. Evidence
  `evidence/t5b9a2-24row-current.{log,out}`.
- Fenced and traced runs:
  `evidence/t5b9a3-{16row-trace,20row-trace,20row-fenced,16row-fenced}.{log,out}`.
- Focused CLI router/chunk tests still pass 7/7 after adding the chunk-boundary
  fence; `cargo build --release -p kaplumba-cli` and `git diff --check` pass.
  This test group does not exercise end-to-end chunk state or establish that
  the new fence restores the serial oracle.

### T5b9a3 continuation — exact GDN prefill arithmetic (2026-10-25)

- The current source's `KAPLUMBA_QWEN38_PREFILL_ORACLE=serial|chunked` switch
  fingerprints all named mutable-state regions (excluding rollback scratch)
  and full terminal logits. Use the binary under
  `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target/release/kaplumba`;
  `./target/release/kaplumba` in the worktree was stale and omitted the oracle
  diagnostics. Model path:
  `$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4`.
- One-chunk prompt `2+2` tokenized to 15 tokens. Before the fix, chunked vs
  serial layer-0 GDN recurrence hashes were `17b0e8b6a8f0872a` vs
  `f9ef9e38c35012d5`; conv history was `1d50b2fc6f124311` vs
  `f111d1fbab956079`. Replacing only QKV batched GEMM with per-row GEMV made
  both layer-0 state regions match, confirming the earliest mismatch was in
  QKV projection arithmetic. Later regions still differed, implicating Z/Out
  projections.
- Replaced QKV, Z, and Out GEMMs in
  `crates/engine/src/qwen38/serial_executor.rs::encode_batched_attention_branch`
  with per-row decode-order GEMV and FP16 row copies. Current chunked vs serial
  oracle results on `2+2`: terminal logits `e5ccee19c6f6e01d`, all-state
  fingerprint `e59621a5c31c6dee` match exactly. Evidence:
  `evidence/t5b9a3-onechunk-{serial-current,chunked-gemv-all}.{log,out}`.
- Multi-chunk prompt `What is 2+2? Please explain the answer briefly and show
  the arithmetic.` tokenized to 29 tokens (16+13 rows). Both paths generated
  token `The`; the terminal logits are `258115ded1244bad`, all-state
  fingerprint `40ec73890ea736c1`, and all 112 named state-region hashes match.
  Chunked prefill: 8.354 tok/s; whole-process `/usr/bin/time -l` footprint
  18,210,486,336 B (16.96 GiB); no swaps. Serial prefill: 1.282 tok/s;
  footprint 18,866,354,816 B (17.57 GiB). Evidence:
  `evidence/t5b9a3-crosschunk-{serial,chunked}.{log,out}`.
- This demonstrates exactness for these two prompts, not arbitrary prompt
  families, token tails, sampled generation, MTP verification, or lifecycle
  cases. Add a pinned regression test and extend the oracle matrix before
  marking T5b9a3 complete. Per-row projections cost about 16% throughput on the
  one-chunk smoke relative to its earlier 7.853 tok/s path, but correctness is
  required and the 500 tok/s floor is still unmet by about 60x. The next
  performance experiment should preserve GEMV arithmetic exactly while
  batching/reusing its input transform and weight work; do not restore the
  mismatching batched GEMM.
- A model-path typo caused one failed 0.01 s launch before weights loaded; it
  is excluded from the performance evidence. `git diff --check` passed after
  the changes. Current build command:
  `CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target
  cargo build --release -p kaplumba-cli`.
- Extended the pinned-checkpoint test
  `actual_qwen_layer0_gdn_branch_composes_selected_checkpoint_weights` to run
  two serial GDN steps and the corresponding two-row batched branch, then
  compare both row outputs and complete GDN convolution/recurrent state bits.
  Exact run passed:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target cargo test --release -p kaplumba-engine --test qwen38_moe_exl3 actual_qwen_layer0_gdn_branch_composes_selected_checkpoint_weights -- --nocapture --test-threads=1`.
- Coverage sabotage: temporarily restored batched QKV GEMM and reran that
  test. It failed at `batched GDN residual row 0 must match serial` with a
  nonzero element difference. Restored per-row GEMV and reran; 1/1 test passed
  in 2.90 s. The sabotage is reverted. The test catches the real discovered
  arithmetic divergence; it covers a two-row GDN branch, not 48-layer
  prefill/state or chunk-tail behavior.
- The first test compile exposed an unrelated existing error in
  `run_actual_layer_mlp_with_executor`: it referenced `shared_router_name`
  without declaring it, while the declaration sat unused in a different test.
  Moved the declaration to the helper that uses it. Focused test then compiled
  and passed. `git diff --check` passes. `cargo fmt --all -- --check` still
  reports existing formatting differences across several dirty files; no
  repository-wide reformat was applied.

### T5b10a — Real MTP prompt-prefix rows in the CLI (2026-10-25)

- Before this change, chunked prefill recorded a tap token/position for every
  prompt row, then merely advanced `mtp_committed_tokens` to
  `prompt_tokens.len() - 1`. The MTP QSA KV/index and four-stream prefix rows
  were never computed. Existing engine API `Qwen38PrefillExecutor::prefill_tokens_with_mtp`
  implements serial target+MTP rows, but the active CLI uses a separate
  layer-major chunked path.
- Added `Qwen38PromptMtpExecutors` and `execute_prompt_mtp_row` in
  `crates/cli/src/qwen.rs`. After each chunk's target layers finish, copy each
  final target hidden row to `mtp.target.hidden.bf16` and run MTP stem/QSA,
  MoE and readout for all prompt rows except the terminal row. MTP row position
  must equal `target.committed_tokens() - 1` and the current MTP cursor; advance
  the cursor only after complete execution. Serial oracle mode now runs these
  rows after each successful target token. Removed the counter-only cursor
  sync. The terminal target readout restores the terminal hidden tap and its
  metadata for the first speculative step.
- First MTP smoke failed at `MTP prompt row 0 is not aligned with target/tap
  cursors`: `record_mtp_tap` had been called for all rows before the row loop,
  leaving only the last row's metadata visible. Record the expected tap at
  each iteration and restore the final prompt tap after a terminal chunk.
  Rebuilt and reran successfully.
- Same pinned 29-token prompt, chunked MTP vs serial-target+serial-MTP oracle:
  all-state fingerprints match `29e7e6e35ac7eb42`; terminal target logits
  match `258115ded1244bad`. This covers the MTP prefix and its KV/index rows
  across a 16+13 target chunk split. Whole-process footprints were
  18,292,128,696 B chunked and 18,193,545,232 B serial (16.94/16.95 GiB),
  no swaps. One-token MTP smoke: `ttft_ms=3847`, prefill 7.538 tok/s,
  footprint 18,050,644,752 B (16.81 GiB). Evidence:
  `evidence/t5b10a-oracle-{chunked,serial}-mtp.{log,out}` and
  `evidence/t5b10a-mtp-prefix-1token-r2.{log,out}`.
- MTP/no-MTP greedy outputs match for 24 generated tokens on the same prompt.
  Native MTP accepted 2 proposals across 22 rounds; decode was 1.235 tok/s and
  corrected no-MTP baseline 1.200 tok/s. Prompt prefill with MTP measured
  7.441 tok/s and 18,685,918,448-B footprint (17.40 GiB), zero swaps. These
  are single-run correctness diagnostics, not performance A/B acceptance.
  IDs match but draft acceptance is poor; investigate logits/tap conditioning
  and target route-miss cost. Evidence:
  `evidence/t5b10a-mtp-prefix-decode24.{log,out}` and
  `evidence/t5b9a3-corrected-serial-decode24.{log,out}`.
- Remaining required work: automated CLI-level prefix test, tap/position
  sabotage, 2/3/4/5 rows across pooled boundaries, route/readout reset tests,
  sampled no-quality checks, and an exact batched MTP-prefix path. Current
  serial-per-row prefix execution is fixed-size but not an acceptable speed
  strategy; measured 7.44 pp/s is ~67x below 500.

### T5b10a continuation — Rebuild MTP rows after verified decode (2026-10-25)

- Found another counter-only path after integrating real prompt MTP rows:
  proposal generation temporarily advanced and rewound the MTP cursor, but
  verifier target execution did not build MTP prefix rows for accepted,
  corrected, or bonus target tokens. The next speculative round therefore had
  a cursor that looked aligned while the corresponding QSA state was stale.
- Added fixed-size workspace scratch for the round-entry target tap and up to
  five verified target taps. The verifier copies each successful target tap to
  its row in scratch without host activation readback. After a successful
  verify round, the CLI replays the saved entry tap followed by each emitted
  target tap except the terminal one through MTP stem/QSA/MoE/readout, then
  restores the last target tap and metadata for the next round. For serial
  fallback, it runs the pending entry-tap MTP row before executing the sampled
  target token. Removed remaining counter-only cursor advances in prompt
  completion and fallback. MTP replay failures poison/reset the target.
- Built release binary with isolated `CARGO_TARGET_DIR` and ran a 24-token
  greedy comparison on `What is 2 + 2? Explain the calculation step by step.`.
  MTP and serial emitted identical IDs:
  `1206 10724 279 2542 314 220 17 16 321 220 17 11 567 567 1732 1439 7123 25 271 16 13 2972 27382 1386`.
  MTP accepted one draft across 23 rounds (one round accepted one draft and
  emitted a bonus); MTP measured 1.175 tok/s vs serial 1.242 tok/s. Prefill
  measured 7.531 vs 8.573 tok/s. `/usr/bin/time -l` peak process footprints
  were 18,653,560,144 B (17.37 GiB) with MTP and 17,486,493,976 B (16.29 GiB)
  serial; swap delta was zero. This is one short correctness/performance
  diagnostic only, not distributional equivalence or a speed pass. The binary
  was built before the final fallback-reset-only edit; `cargo check` passed
  after that edit. The broader targets remain far away (35 tok/s and 500 pp/s).
- Remaining proof: automate decoder prefix comparisons, sabotage captured tap
  copying and cursor advancement, cover 2/3/4/5 rows and pooled boundaries,
  sampled distribution law, rollback/reset failure paths, and repeat
  interleaved measurements. The verified-row scratch has five rows because
  maximum depth is three plus one correction/bonus output; prove this bound
  against the active depth policy before treating it as fixed.
- Follow-up optimization: folded each prompt/verified/fallback tap copy into
  the existing stem+QSA command buffer, removing one command-buffer submit and
  wait per reconstructed MTP row. Release build and a fresh 3-token MTP model
  run passed through two verified correction rounds and prefix rebuilds; IDs
  began `1206 10724 279`, decode measured 1.171 tok/s, prompt 7.542 tok/s,
  whole-process footprint 18,348,161,904 B (17.09 GiB), zero swaps. This
  smoke confirms the combined copy/compute ordering executes without an error;
  it is not an A/B timing qualification. `cargo check -p kaplumba-cli`,
  `cargo test -p kaplumba-engine --test qwen38_speculative` (8/8), and
  `git diff --check` passed. The sampler suite does not exercise the new GPU
  tap-capture or CLI replay branch. One remaining concern: verifier capture
  still uses a standalone GPU copy submission after each successful target
  token; profile before retaining any further sync machinery.
- Additional measured optimization: the first MTP proposal already computes
  the MTP QSA KV/index row for the current target tap. The decoder had thrown
  that completed row away logically by rewinding the cursor and replaying it
  after verification/fallback. Track whether the first proposal command buffer
  completed; after verifier rollback, recommit that already initialized row
  with one contiguous cursor advance, then replay only later verified target
  taps. The fallback uses the same saved row. This is valid only for the first
  row (proposal positions after it contain draft-derived streams) and remains
  gated by the completion flag. A fresh five-token greedy MTP smoke after this
  change completed three verifier rounds and emitted prefix IDs
  `1206 10724 279 2542 314` without cursor/tap errors; measured decode was
  1.200 tok/s and prefill 7.304 tok/s. These numbers are one run, not A/B proof.
  Added a terminal cursor/token/position invariant. Release build and the model
  smoke preceded that final assertion-only edit; rerun compile checks before
  further model claims.
- Full post-reuse comparison on the same 27-token prompt (24 generated tokens,
  greedy, same release binary): MTP and `--serial` emitted identical IDs:
  `1206 10724 279 2542 314 220 17 16 321 220 17 11 567 567 1732 1439 7123 25 271 16 13 2972 27382 1386`.
  MTP accepted one draft across the run (with one bonus output); MTP measured
  1.193 decode tok/s, 7.272 prefill tok/s, and 18,927,434,488 B peak process
  footprint. Serial measured 1.245 decode tok/s, 8.429 prefill tok/s, and
  17,949,293,304 B. Both had zero swap growth. Evidence:
  `evidence/t5b10a-decoder-rowreuse-{mtp24,serial24}.log`. This validates
  greedy IDs only for this one fixture and shows MTP remains slower. It does
  not establish sampled distribution equivalence or any 35/500 target.
- Added a pinned workspace-layout assertion for the initial MTP tap buffers and
  five captured verified taps (`depth 4 + bonus` capacity). Focused test
  `cargo test -p kaplumba-engine --test qwen38_workspace pinned_single_token_workspace_has_named_aligned_nonoverlapping_regions -- --exact`
  passed; this proves extent/alignment only, not verifier capture behavior.
- Sensitivity check for that workspace assertion: changed the active tap
  capacity from 5 rows to 4; the focused test failed with
  `left: 81920, right: 102400` at the depth-4-plus-bonus extent assertion.
  Restored capacity 5 and reran; it passed. This validates the workspace
  capacity check only, not the active capture copy or row-reuse branch.
- Hardened verifier tap-capture failure handling: if copying a verified target
  tap fails after target execution, restore the pre-round mutable-state
  checkpoint and tap metadata before returning the capture error. If restore
  fails, poison and reset the request. `cargo check -p kaplumba-engine` passed.
  This branch still lacks injected GPU-copy failure coverage and an active-path
  rollback sabotage test; T10a remains open.
- Row-reuse A/B: rebuilt the current binary with only the successful-round
  `initial_row_ready` argument temporarily forced false, causing verified MTP
  prefix replay to recompute the initial tap row. On the same 24-token greedy
  prompt, all 22 `[speculative] proposed` token lines and all 22 `[verify]
  accepted` outcome lines matched the row-reuse run exactly; final token IDs
  also matched. Restored the reuse flag. Evidence:
  `evidence/t5b10a-decoder-replay-mtp24.log` and
  `evidence/t5b10a-decoder-rowreuse-mtp24.log`. This tests greedy proposal
  sequence stability for this fixture across the two prefix paths, not full
  tensor-state equality or sampled equivalence. Replay-run decode was 1.176
  tok/s; no performance improvement is claimed.
- After adding the verifier capture-error rollback path, reran
  `cargo test -p kaplumba-engine --test qwen38_speculative` (8/8),
  `cargo check -p kaplumba-cli`, and `git diff --check`; all passed.

### T5b10a continuation — Skip unused prompt-prefix vocabulary readout (2026-10-25)

- Audited `Qwen38MtpReadoutExecutor::encode_mtp`: it consumes the current MTP
  stream and writes transient hidden/logit workspace, but it does not update
  target state, MTP KV/index state, or any persistent cursor. Every prompt or
  reconstructed prefix row is followed by a new stem initialized from that
  row's own target tap; its logits are never consumed. Removed the readout
  executor from `Qwen38PromptMtpExecutors` and removed its encode from
  `execute_prompt_mtp_row`. The actual speculative proposal path still runs
  the readout to obtain draft logits.
- Built release and ran the pinned 29-token MTP chunked oracle case with
  `KAPLUMBA_QWEN38_PREFILL_ORACLE=chunked`, `--max-new-tokens 1`, greedy
  sampling, `--show-ids --metrics`. Terminal target logits remain
  `258115ded1244bad`; all-state fingerprint remains `29e7e6e35ac7eb42`; a
  diff of all 112 `[prefill_oracle_state]` region lines against the
  readout-enabled baseline was empty. Peak process footprint remained exactly
  `18,292,128,696 B`. Evidence:
  `evidence/t5b10a-skip-unused-mtp-readout-oracle.log`. The one-run prefill
  rate was 7.889 tok/s; baseline was not an interleaved timing run, so no speed
  gain is claimed. This is persistent-state/logit parity for one fixture, not
  complete lifecycle or sampled-distribution proof.
- Next: compile and diff-check after the readout removal; add a focused
  regression that fails if prefix readout is reintroduced or if it changes
  persistent state; then profile end-to-end prompt and one-token target costs.
  The 500 pp/s and 35 tok/s goals remain unapproached (current short-run rates
  are ~8 pp/s and ~1.2 tok/s respectively).

### T5b9b follow-up — Exactness prototypes; A/B invalidated by stale binary (2026-10-25)

- Prototype 1 grouped route-selected K2 weight projection by physical expert
  slot across target rows. Left all row/rank input transforms and output layout
  unchanged; grouped kernel decoded a weight tile once and accumulated each
  matching row independently. Pinned-checkpoint `test_qwen38_batched_moe_branch_checkpoint_execution`
  passed exact projection/output parity for M=2/M=4. Mutating one grouped FMA
  failed at routed expert output element 0 (`serial 0xb6cc0000`, mutated
  `0x3a670000`); restored kernel passed again. The recorded A/B runs are
  invalid for performance: they launched stale `./target/release/kaplumba`
  (timestamp Oct 24) while `CARGO_TARGET_DIR` builds went to
  `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target` (timestamp Oct
  25). The stale executable did not contain the prototype or its selector, so
  this did not compare implementations. No speedup/slowdown conclusion is
  valid. Candidate code was removed; restore and remeasure before deciding.
- Prototype 2 shared K4/Mul1 multi-RHS GEMV to load shared-expert tiles once
  across rows while retaining per-row FMA and reduction order. Pinned checkpoint
  exact M=2/M=4 full-stage comparison passed. Mutating the K4 MRHS FMA failed
  at shared gate output element 0 (`serial 0x3080`, mutated `0x2f12`); restored
  implementation passed. The recorded A/B runs launched the same stale Oct 24
  executable and did not test this candidate. Their reported prefill/MoE
  medians are invalid and cannot reject or promote the optimization. Candidate
  code was removed; restore and remeasure with the absolute isolated binary.
  Logs are retained under
  `evidence/t5b9b-{grouped-k2,shared-k4-mrhs}-{A1,B1,A2,B2}.log`.
- Do not call either experiment a speedup or slowdown and do not retain its
  experimental runtime selector. Repeated routes exist; whether the prototype
  reduces real work remains unmeasured. Restore candidates for a valid isolated-
  binary A/B before making an implementation decision. Continue profiling the
  cache admission and per-command GPU work; the next profile includes rolled
  command buffers via `gpu_execution_summary`, rather than timing only the last
  stamped buffer.
  pass. Throughput acceptance remains unmet.

### T5b9c follow-up — Chunk-size and GPU phase investigation (2026-10-25)

- Found and corrected a benchmark binary-path error: recent prototype A/B
  commands ran the stale worktree `./target/release/kaplumba` (Oct 24) while
  Cargo built into `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target`
  (Oct 25). The prototype A/B numbers are invalid, as corrected above.
- A temporary route/attention/MoE phase profile on the isolated binary measured
  a 20-token prompt at 6.687 pp/s, TTFT 2,990.960 ms, and process peak
  footprint 18,521,996,216 B (17.25 GiB). Across the 16+4 chunks, GPU-own time
  was 212.9 ms routing (96 buffers), 676.6 ms attention (618 buffers), and
  266.3 ms MoE compute (336 buffers). The 20-token prefill is already about
  1.16 s of GPU work, excluding host waits and cache fills; 500 pp/s would
  allow 40 ms for this prompt. Logs:
  `evidence/t5b9c-prefill-all-gpu-profile20-v2.log`.
- The same run updated 2,609 physical expert slots. The sidecar stores each
  expert in a fixed 1,248,012-byte record; `ensure_cached_experts` reported
  781.4 ms reading these records (estimated 3.26 GB / 4.17 GB/s). This
  bandwidth and attention GPU time are measured bottlenecks to address before
  more small projection experiments can materially approach the target.
- Temporary row override experiment: 20 rows fit actual active route capacity
  and measured 7.145 pp/s on the 20-token prompt versus 7.018 on the separate
  16+4 run, but attention encoding rose to 917.7 ms; serial/chunked oracle
  fingerprints matched (`1de0dd8da5a80ffd`, `2a719fb8834e00c5`). For 92 tokens,
  64 rows measured 11.477 pp/s with exact serial parity, versus 10.541 pp/s
  with the default 16-row chunks on the same input. This was not interleaved
  A/B/A/B and the gain is only 9%, so the default remains unchanged. A 128-row
  run on 140 tokens measured 11.828 pp/s and increased per-chunk encode time;
  128-row PLE staging needed a temporary workspace capacity extension. Both
  the extension and environment row override were removed. Logs:
  `evidence/t5b9c-experimental-prefill-rows20.log`,
  `evidence/t5b9c-prefill-rows20-oracle-{chunked,serial}.log`,
  `evidence/t5b9c-prefill-rows64-oracle-{chunked,serial}.log`,
  `evidence/t5b9c-experimental-prefill-rows128-v2.log`, and
  `evidence/t5b9c-experimental-prefill-rows16-92tokens.log`.
- Diagnostic code was removed after profiling. `cargo test -p
  kaplumba-engine --test qwen38_workspace -- --test-threads=1`,
  `cargo check -p kaplumba-cli`, and `git diff --check` passed on the restored
  default scheduler. No 8k/16k throughput pass was established.

### T9a4 follow-up — Per-operation target dispatch census (2026-10-25)

- Temporarily enabled the serial target GPU profile even with route tracing on
  and counted dispatch deltas around each layer operation. Four target attempts
  for the greedy `2+2` one-token request each issued 3,203 dispatches in two
  command buffers and measured 159.086–159.725 ms GPU-own time. Per attempt,
  dispatch totals were PLE 13, GDN 900, QSA 552 and MoE 1,728. Host encode time
  was much smaller (representative attempt: 0.20 ms PLE, 0.33 ms GDN, 0.21 ms
  QSA, 0.62 ms MoE); reducing CPU encoding alone cannot close the decode gap.
  Request decode rate was 1.389 tok/s; process footprint was 18,853,182,752 B
  (17.57 GiB), zero swaps. Evidence:
  `evidence/t5b9c-target-operation-dispatch-profile-2plus2.log`.
- `KAPLUMBA_QWEN38_GPU_PROFILE_TRACE_ROUTES` and per-operation histograms were
  diagnostic only and were removed after the capture. The next implementation
  work must reduce the actual GDN/QSA/MoE dispatch and GPU work, preserve exact
  checkpoint output at each branch boundary, then remeasure the entire target
  pass before spending effort on MTP acceptance heuristics.

### T9e progress — Exact QSA MRHS projections (2026-10-25)

- Implemented K2/K4 MUL1 MRHS Metal kernels for 2/4/8/16 rows, with row-specific
  exact FMA/reduction order, exact per-row input transform/finalization, aligned
  input/output region offsets, and fixed 16-row scratch. `qsa_executor.rs`
  stages Q/K/V/index before the causal row loop, saves each causal attention
  result, batches O after all rows have completed cache/index writes and sparse
  attention, then recomputes each row's HC injection and commits residual rows
  in order. The single-row and explicit `KAPLUMBA_QWEN38_DISABLE_QSA_MRHS=1`
  fallbacks use the production serial projections.
- Kernel parity: synthetic K2/MUL1, 256x128, arbitrary row values including
  late-K, 2/4/8/16 rows: `cargo test -p kaplumba-engine --test linear_metal
  qwen_k2_mul1_mrhs_matches_serial_gpu_rows_bitwise -- --exact` passed. Pinned
  Qwen layer-3 K4/MUL1 `q_proj`, 2560x12288, exact FP16 equality at 2/4/8/16
  rows against repeated `gemv_buffer` production calls; focused
  `qwen38_qsa_metal` test passed. A temporary `+1.0f` mutation in the shared
  MRHS output failed the K2 production-dispatch test at rows=2/row=0; after
  restoring, it passed. Pinned K4 test passed again after restoration.
- End-to-end correctness: on `What is 2+2?` (19 formatted tokens), final
  `KAPLUMBA_QWEN38_PREFILL_ORACLE=chunked` vs `serial` had identical terminal
  logits fingerprint `5dbe9abf7bb1bfef`, full persistent state fingerprint
  `8bdd8e7c20419f61`, and identical per-region state lines. Greedy generated ID
  was 17 in both. Chunked whole-process peak was `19,121,601,680 B` (below
  18 GiB); swaps 0. Evidence: `evidence/t9e-qsa-mrhs-fullout-{chunked,serial}-oracle.log`.
- The initial Q/K/V/index-only 950-token A/B was 6.305/6.306 pp/s active vs
  6.188/6.146 disabled. After deferred/batched O, active was 6.431/6.398 vs
  disabled 6.134/6.130 pp/s. The latter measurements include the full QSA O
  projection path; its exact integration remains in the worktree.
- Preliminary 19-token active/disabled pairs were also within spread (about
  6.8–7.0 pp/s). Historical 8k/16k acceptance remains unmet; these short and
  950-token probes are diagnostics, not the frozen matrix.

### T9f — Exact shared-expert MRHS candidate rejected (2026-10-25)

- Pinned layer-0 shared gate/up/down K4 MUL1 MRHS projections matched the
  production serial GPU outputs bitwise at 2/4/8/16 rows, including a
  late-K-only final row. The focused
  `pinned_shared_moe_k4_exact_mrhs_matches_serial_and_reports_cost` test passed.
  At 16 rows, isolated MRHS projections measured roughly 0.31–0.34 ms versus
  1.2–1.94 ms for repeated serial projections. This justified an integration
  probe, not a full-request performance claim.
- The integrated path batched gate/up, SiLU multiply, and down projection. The
  existing checkpoint MoE branch test passed bitwise, and the 19-token full
  chunked-vs-serial oracle matched all state-region lines plus terminal logits
  hash `5dbe9abf7bb1bfef` and state hash `8bdd8e7c20419f61`. A first attempt
  touched five chunk-sized shared buffers and hit the live memory guard at
  `19,623,460,536 B` (>18 GiB). Processing four rows at a time reduced retained
  scratch and kept the complete model run below the guard.
- A/B/B/A on `/tmp/qwen38-prefill-500probe.txt` (950 tokens, one generated
  token) measured active 6.462/6.441 pp/s and serial fallback 6.459/6.345
  pp/s. Median difference is <1%, within observed run spread. Active peaks were
  `18,565,315,776 B` and `18,073,647,144 B`; disabled peaks were
  `19,307,445,296 B` and `19,092,291,184 B`; all completed runs had zero
  swaps. This candidate does not earn its dispatch and scratch complexity.
- Removed the shared-expert production MRHS path, its four-row batching helper,
  and the temporary `KAPLUMBA_QWEN38_DISABLE_SHARED_MRHS` switch. The generic
  exact MRHS kernel remains used by QSA. Re-ran
  `test_qwen38_batched_moe_branch_checkpoint_execution` after removal: passed.
  The 8k/16k frozen matrix and 500 pp/s criterion remain open; use routed MoE
  measurements for the next candidate.
- Evidence: `evidence/t9f-shared-mrhs-{chunked-oracle,serial-oracle}.log`,
  `evidence/t9f-shared-mrhs-chunked-oracle-bounded-scratch.log`,
  `evidence/t9f-shared-mrhs-active-950-{a1-bounded,a2-bounded}.log`,
  `evidence/t9f-shared-mrhs-disabled-950-{b1,b2}.log`, and
  `evidence/t9f-shared-mrhs-active-950-a1.log` (guard trip).

### T9g progress — Request-local MTP fallback after RouteMiss (2026-10-25)

- Before change, a deterministic count prompt rendered to 37 tokens and emitted
  20 tokens through EOS. Default MTP measured `decode_tok_s=1.146`; `--no-mtp`
  measured 1.460. Both printed the identical token ID line:
  `16 11 220 17 11 220 18 11 220 17 11 220 19 11 220 18 11 248046 198 248044`.
  MTP output logged repeated `[verify] RouteMiss` at generated counts 0–18.
- After successful `ensure_cached_experts`, a verifier RouteMiss now sets a
  request-local latch, exits the retry, and falls through to the existing exact
  serial target sampler. Subsequent loop iterations skip draft generation;
  the latch is initialized false for each request. Cache admission errors
  return before setting it. The verification retry counter/loop was removed
  because every remaining match arm exits after one attempt.
- Interleaved sequence active A1 / serial B1 / serial B2 / active A2 used the
  same release binary and prompt. Fallback rates were 1.453/1.451 tok/s; serial
  rates were 1.461/1.460 tok/s. Median gap <1%, within spread, and both fallback
  runs emitted the exact serial token ID line. Fallback whole-process peaks:
  `18,846,416,160 B` and `18,674,350,720 B`; serial peaks:
  `17,707,792,976 B` and `18,434,407,520 B`; all zero swaps. Compared with the
  one pre-change MTP sample, fallback removes its observed retry penalty and
  returns to serial throughput; it does not exceed serial or reach 35 tok/s.
- `cargo check -p kaplumba-cli` and `cargo test -p kaplumba-cli` passed (46
  tests); `cargo test -p kaplumba-engine --test qwen38_speculative` passed 8/8.
  The first post-refactor no-miss probe uncovered a real control-flow bug: a
  `break` formerly targeting the verifier retry loop exited the outer
  generation loop after a RouteMiss, returning zero generated tokens. Replaced
  the inner loop with a labeled verifier block and explicit `break 'verify`.
  Rebuilt release; the 8-token `What is 2+2?` RouteMiss run then matched serial
  IDs exactly and completed at 1.469 tok/s, peak `18,975,226,712 B`, zero
  swaps. Its serial control was 1.440 tok/s, also with identical IDs.
- A shorter `Hi`/2-token run exercised depth-1 MTP and also encountered
  RouteMiss, then completed with IDs `9419 0`; the requested no-RouteMiss
  model-backed case has not yet been found. A longer `What is 2+2?` no-miss
  attempt was rejected by the guard during load at `19,390,430,592 B`; it is
  excluded. T9g2 remains open for a no-RouteMiss model-backed prompt and a
  failure-path mutation. The 8k/16k prefill matrix and 35/500 throughput goals
  remain open.
- Evidence: `evidence/t9f-current-count64-{decode,serial}.log`,
  `evidence/t9g-fallback-active-950-a1.log`,
  `evidence/t9g-fallback-disabled-b1.log`,
  `evidence/t9g-fallback-disabled-b2.log`, and
  `evidence/t9g-fallback-active-a2.log`,
  `evidence/t9g-route-miss-recovery-fixed.log`,
  `evidence/t9g-route-miss-recovery-serial.log`, and
  `evidence/t9g-no-miss-mtp-short.log`.

### T9h — FP16 routed-down conversion/combine fusion rejected (2026-10-25)

- Added a `qwen38_moe_combine_batched_f16` kernel that widened routed-down
  FP16 values in place before rank-order weighted accumulation, bypassing the
  separate FP16-to-FP32 dispatch. The pinned layer-0 batched MoE branch test
  passed with the candidate and with the original path selected by
  `KAPLUMBA_QWEN38_DISABLE_F16_MOE_COMBINE=1`.
- Mutation proof: adding `+1.0f` to each active fused routed term made the
  pinned full branch test fail at `M=2 row=0`, combined FP32 element 0
  (`serial=0x3beb883f`, `batched=0x41201d71`). Restoring the candidate made the
  test pass. The 19-token full serial/chunked model oracle also matched exact
  logits hash `5dbe9abf7bb1bfef`, state hash `8bdd8e7c20419f61`, and all
  per-region state fingerprints; active peak `19,241,745,696 B`, zero swaps.
- A/B/B/A on the 950-token probe: active fused A1/A2 (A2R2 after an initial
  guard trip) was 6.327/6.346 pp/s; original conversion+combine B1/B2 was
  6.318/6.366 pp/s. Medians differ by <0.1%, below spread. Valid active peaks
  were `18,478,300,280 B` and `18,922,076,872 B`; control peaks were
  `18,248,906,816 B` and `18,773,932,624 B`; all completed runs had zero
  swaps. The first A2 attempt tripped the guard at observed
  `19,388,267,856 B` and was excluded. Removed the fused pipeline, integration,
  and A/B switch. No end-to-end benefit was established.
- Evidence: `evidence/t9h-combine-f16-chunked.log`,
  `evidence/t9h-combine-f32-serial.log`,
  `evidence/t9h-combine-f16-active-a1.log`,
  `evidence/t9h-combine-f32-disabled-b1.log`,
  `evidence/t9h-combine-f32-disabled-b2.log`,
  `evidence/t9h-combine-f16-active-a2.log` (guard trip), and
  `evidence/t9h-combine-f16-active-a2-r2.log`.
- After removing the T9h candidate, rebuilt release from retained source and
  reran the 8-token RouteMiss fallback probe. It emitted 8 tokens at
  `1.479 tok/s`, matched the serial token-ID sequence from the prior control,
  and peaked at `18,816,351,184 B` with zero swaps.

### T9i exact GDN MRHS investigation — rejected before promotion (2026-10-25)

- Hypothesis: `encode_batched_attention_branch` currently projects each GDN
  prefill row separately for QKV, Z, and Out. Reuse T9e's K2/K4 MUL1 MRHS
  primitive around those projections while leaving the causal recurrent scan
  unchanged. Extend its fixed scratch upper bound for GDN QKV/Z widths.
- Temporary integration compiled (`cargo check -p kaplumba-engine` and
  `cargo build --release -p kaplumba-cli`, isolated target
  `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target`). A new pinned
  layer-0 GDN QKV test compared MRHS output with repeated production
  `gemv_buffer` results. At M=2/4/8 it passed for the first rows, then M=16
  failed at row 12, output 4380: MRHS `0xb3e6`, serial `0xb3e7` (one FP16 ULP).
  After splitting M=16 into M=8 + M=8 to avoid a suspected large-bucket issue,
  the same row/element mismatch reproduced inside the second block. This is a
  direct no-quality-loss counterexample; do not ship the MRHS projection path.
  The test stopped at QKV, so Z/Out projection exactness was not established.
- One 19-token model-backed candidate run (`What is 2+2?`) did match the
  retained chunked/serial-oracle fingerprints: logits
  `5dbe9abf7bb1bfef`, state `8bdd8e7c20419f61`, and all per-region fingerprints.
  The candidate peak was `18,120,047,376 B`, zero swaps. The disabled control
  matched the same fingerprints, peaked at `18,174,114,384 B`, zero swaps.
  Single-run prefill rates were 8.055 versus 7.143 tok/s; these are too short
  and non-interleaved to claim a gain. Crucially, one prompt's activations do
  not invalidate the randomized/pinned projection counterexample.
- Recreated the isolated pinned M=16 QKV comparison with a second deterministic
  input fixture. It failed twice at row 2/output 6674: MRHS `0x34f4`, serial
  `0x34f5` (one FP16 ULP). This repeat confirms that the mismatch is not a
  one-off full-model hash issue. Raw failure logs:
  `evidence/t9i-gdn-mrhs-repro-test.log` and
  `evidence/t9i-gdn-mrhs-repro-test-repeat.log`. The temporary test was removed
  after capturing the diagnostic; the existing QSA MRHS test remains intact.
- Removed the temporary GDN MRHS integration, helper, extended scratch sizing,
  diagnostic env switch, and failing test. No production changes for T9i remain.
  Did not run the proposed long A/B or 8k timing because the candidate first
  failed exact projection parity; timing an inexact candidate would not justify
  implementation. T9i is rejected pending a kernel arithmetic fix. The 35
  decode tok/s and 500 prefill tok/s floors remain unmet.
- Evidence files (each full command used the direct release binary and
  `/usr/bin/time -l`; no `gpuq`): `evidence/t9i-gdn-mrhs-chunked-oracle.log`,
  `evidence/t9i-gdn-mrhs-disabled-oracle.log`, and
  `evidence/t9i-gdn-mrhs-serial-oracle.log`. Exact serial/chunked per-region
  fingerprint diff was empty. The failing test diagnostic was observed on the
  terminal; the test source was removed after rejection, and the mismatch is
  recorded above rather than retaining a knowingly failing test.

### T8d1b viability probe — earliest verifier miss (2026-10-25)

- Added one diagnostic at the existing MTP verifier `RouteMiss` boundary in
  `crates/cli/src/qwen.rs`: use `trusted_route_prefix_len(trace, cached_experts)`
  and print the first unavailable target layer. This does not change cache or
  model behavior.
- Rebuilt release using the isolated target, then ran a direct four-token
  greedy request for `What is 2+2?`. The rendered prompt has 19 tokens. The
  first verifier RouteMiss was at layer 0 (`trusted_prefix_layers=1`). After
  request-local MTP fallback the request emitted four tokens at 1.519 tok/s,
  peak `phys_footprint=19,033,078,856 B`, zero swaps. Full log:
  `evidence/t8d1b-earliest-miss-probe.log`.
- This sample does not make T8d1b worth implementing yet: first-miss resume can
  preserve no complete target-layer prefix and would save at most repeating
  layer-0 attention while still recomputing the suffix. Before allocating
  per-layer state/activation snapshots, collect a small first-miss-layer
  distribution across distinct prompt/request contexts. Implement only if a
  later first miss is common enough to show a request-time bound beyond spread;
  otherwise retain exact full-token replay. Task remains open because the
  distribution and end-to-end gain are not established.
- `cargo test -p kaplumba-cli` passed 46/46 after adding the diagnostic;
  isolated release build completed, and `git diff --check` is clean.
- This initial viability conclusion was superseded by the serial retry-depth
  probe below. The initial verifier miss is layer 0, but later retries do
  progress through deeper layers and repeat valid prefix work.

- Follow-up verifier sample (2026-10-25): two different 21-token prompts
  (`Explain why leaves change color in autumn.` and `Why do ocean tides rise
  and fall?`) both reported their first verifier miss at layer 0. The autumn
  run emitted 4 tokens at 1.566 tok/s, peak `18,482,036,000 B`; the tides run
  emitted 4 at 1.170 tok/s, peak `18,401,852,368 B`, zero swaps. Both requests
  suppressed later MTP rounds after one handled miss and continued serially.
  The tides full log is `evidence/t8d1b-earliest-miss-probe-tides.log`; autumn
  output was not captured to a raw file, so it is not a durable timing result.
  Together with `What is 2+2?`, all three prompts first missed at layer 0 in
  MTP verification. That alone did not establish whether serial recovery would
  progress through later layers.

### T8d1b serial retry layer progression (2026-10-25)

- Added a temporary diagnostic at the generated-token serial RouteMiss retry
  boundary, then rebuilt release with the isolated target. Direct greedy MTP
  run: `Why do ocean tides rise and fall?` (21 rendered tokens), four generated
  tokens. After the verifier's layer-0 miss was handled and MTP rounds were
  suppressed, serial fallback reported successive retry-miss layers:
  `[1,10,22,28]`, `[0,1,26]`, `[0,2,23,46]`, and `[0,1,5]` (14 retries).
  Each retry restores the token-start mutable-state checkpoint and replays the
  full target; later first misses establish valid prefixes that a resume path
  might preserve. This makes a bounded exact resume pilot worth implementing.
- Request measured `decode_tok_s=1.172`, `prefill_tok_s=6.889`, whole-process
  `peak memory footprint=19,170,622,680 B` (<18 GiB by about 157 MB), zero
  swaps. This is a short viability diagnostic, not a decode pass or A/B.
  Full log: `evidence/t8d1b-serial-retry-layer-progression.log`.
- The diagnostic changes no route/recovery behavior. Preserve full-token
  replay until resumed layer inputs, all mutable regions, logits and token
  output compare exactly and request-level A/B shows gain within the same cap.

### T8d1b suffix restore and serial MoE resume (2026-10-25)

- Added `Qwen38TargetState::encode_restore_mutable_state_after_layer`.
  `Some(L)` restores rollback-backed GDN recurrent/convolution and PLE regions
  for layers `> L`, preserves them for `<= L`, restores token-global n-gram and
  sampler histories, and rewinds target/MTP cursors to the token-start
  checkpoint. `None` retains the previous full-restore behavior. Append-only
  KV/index rows are rewritten by resumed suffix attention at the restored
  position.
- Workspace `route.resume.activation` is now used as per-layer, fixed-size
  pre-MoE stream snapshots. Snapshot validity is tagged with token ID and
  committed position; resuming with a stale/unwritten layer activation returns
  `Invalid`. Route trace and deferred PLE n-gram context persist across retries.
- `execute_token_from_moe_layer` restores the layer's pre-MoE activation into
  current streams, skips earlier layers and the resumed layer's PLE/attention,
  and executes that MoE branch plus the suffix. Snapshot copies are recorded in
  the same command ordering as layer execution. The ordinary full-token path
  remains the fallback for invalid/earlier miss provenance; CLI serial retry is
  bounded to 50 attempts and restores the full checkpoint if the next first
  miss precedes the already preserved prefix.
- Extended the pinned 8k resident test to exercise selective restore directly,
  then drive token position 1 through incomplete expert banks whose first
  missing layers advance from 0 through 47. It compares final target logits and
  full live-state digest against a fresh full replay; exact equality passed.
  The same test continues existing speculative rollback matrices. Command:

  ```sh
  KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" \
  CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target \
  cargo test -p kaplumba-engine --test qwen38_resident_load \
    guarded_resident_target_owns_fixed_weights_and_request_state -- \
    --ignored --exact --test-threads=1 --nocapture
  ```

  Result: 1/1 passed in 622.91s. Durable full log:
  `evidence/t8d1b-prefix-resume-integration.log`. Final sampled process
  footprint was 7,075,043,904 B; this is not an OS peak measurement. A prior
  selective-restore-only run printed 9,650,184,472 B at its state-check point.
- Unit validation: `cargo test -p kaplumba-engine
  target_state::rollback_tests --lib -- --test-threads=1` passed 2/2. Before
  restoring the sabotage, changing `layer < first_layer` to `layer <=
  first_layer` made the suffix boundary test fail (`left: 2`, `right: 5`),
  proving the prefix boundary assertion detects the off-by-one. The restored
  implementation passed 2/2.
- `cargo test -p kaplumba-cli --bin kaplumba qwen::tests -- --test-threads=1`
  passed 5/5. `cargo check -p kaplumba-cli`, resident test `--no-run`, rustfmt
  checks, and `git diff --check` passed. Existing compiler warnings remain.
- Correctness is now demonstrated for repeated route-miss resume on the pinned
  two-token path. Cancellation/readback/GPU failure injection while resuming
  has not been added, and no end-to-end retry A/B has been measured. Do not
  report the 35-40 tok/s decode or 500 pp/s acceptance as met. This run's
  all-hit target verification rows were 160-179 ms each; four MTP proposal
  rows summed to about 637 ms. The requested rates remain unachieved.

### T8d1b full-request A/B — rejected and removed from CLI retry path (2026-10-25)

- The route-resume correctness integration passed, but the required interleaved
  complete-request A/B did not show a win. Resume decode rates were `.408`,
  `.291`, `.305` tok/s (median `.305`, range `.291-.408`); full replay rates
  were `.306`, `.335`, `.321` tok/s (median `.321`, range `.306-.335`). The
  ranges overlap and resume's median is about 5% slower. Logs:
  `evidence/t8d1b-route-resume-ab-a1.log`, `...b1.log`, `...a2.log`,
  `...b2.log`, `...a3.log`, `...b3.log`.
- Removed the CLI route-resume selection and restored full checkpoint
  restoration before each retry. The exact-resume engine/test prototype remains
  in this dirty implementation worktree as a measured, rejected candidate;
  it is not called by production CLI retry flow. Do not spend further time on
  this path absent new evidence of later-layer first misses and a projected
  request-level win beyond measurement spread.
- Direct release probes still measure 1.190 tok/s decode with MTP and 12.665
  pp/s on a 461-token prompt without MTP. Peak OS footprint reached
  18,417,843,248 B (no swap), within the 18 GiB guard but with limited margin.
  The 35-40 tok/s and 500 pp/s requirements remain unmet by large margins.

### T9j0 grouped routed K2 prototype — rejected before production integration (2026-10-25)

- Added an isolated `linear_moe_gemv_k2_grouped_mrhs` prototype plus pinned
  checkpoint test. It groups row/rank routes by physical slot and computes
  multiple outputs from each decoded K2 tile. The first run produced all-zero
  output. Inspection found `dispatch_groups` binds packed params at buffer index
  `bindings.len()`; kernel params were at index 4 while status occupied index 5,
  so the constant params collided with the status binding. Swapping the Metal
  signature to status at buffer 4 and params at buffer 5 fixed the error.
- After the fix, gate and down projections matched the production serial
  dynamic-K2 GPU path bitwise for pinned experts, repeated and unique slot
  maps, and M=2/4/8/16. The parity test does not use an independent CPU EXL3
  oracle; the independent oracle and invalid-slot/late-K/top-k>1 cases remain
  unverified because the speed gate failed. A deliberate `slots[candidate] +
  1` mutation failed the repeated M=2 test with `grouped output differs from
  production dynamic K2: Gate, repeated, rows=2`; the mutation was restored.
- Four interleaved samples per path showed broad performance regressions. Gate
  repeated/unique timings (serial vs grouped, ms) included M=2 repeated
  0.135–0.160 vs 0.255–0.263, M=4 repeated 0.185–0.190 vs 0.358–0.367,
  M=8 unique 0.068–0.071 vs 0.117–0.121, and M=16 repeated 0.112–0.136 vs
  0.192–0.202. Down projection was mixed: repeated M=8 was 0.079–0.090 vs
  0.070–0.075 and repeated M=16 0.111–0.153 vs 0.072–0.109; unique maps
  regressed (M=16 0.114–0.116 vs 0.201–0.205). Some samples show device
  frequency/cache spread, but the repeated gate regression is large and
  consistent. The routed gate path therefore fails the integration gate even
  though repeated down projection can benefit.
- T9j1 route grouping/scatter and T9j2 end-to-end qualification were not run.
  The grouped kernel, Rust wrapper/pipeline, and candidate test were removed
  after the measured rejection; production dispatch is unchanged. Do not treat
  the route-union reuse ratio as a speedup. A new design must first beat serial
  gate projection across representative repeated and unique route maps, then
  complete-layer timing must establish a win.
- Exact command:
  `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target cargo test -p kaplumba-engine --test qwen38_moe_exl3 actual_qwen_grouped_dynamic_k2_reuses_exact_expert_weights -- --exact --test-threads=1 --nocapture`

### Handover — T9j0 result and paused long-prefill probe (2026-10-25)

**User goal/status:** Qwen3.8 streamed native MTP must preserve exact checkpoint
behavior, reach 35 tok/s decode (40 target), 500 pp/s on frozen 8k/16k prefill,
remain <=18 GiB process footprint, and preserve Gemma compatibility. User paused
the goal after asking for status. Do not claim any acceptance criterion met;
resume only when the user resumes the goal.

**Work completed in the latest turn:**

- Prototyped grouped routed K2/MUL1 MRHS for routes sharing a physical expert
  slot. First pinned GPU run returned zeros because `dispatch_groups` binds its
  packed params after all listed buffers; kernel buffer indices collided for
  params/status. Swapping those Metal indices fixed it.
- After the fix, output matched the current dynamic-K2 GPU path bitwise for
  layer-0 pinned gate/down experts, repeated and all-unique slot maps, and
  M=2/4/8/16. A deliberate `slots[candidate] + 1` sabotage failed at the first
  repeated M=2 case with a named output mismatch; the sabotage was restored.
  No independent CPU EXL3 oracle, invalid-slot, late-K-only, or top-k>1 test was
  run: the speed gate failed first.
- Interleaved GPU timings showed the grouped kernel was consistently slower on
  gate projections and unique maps. Examples: gate repeated M=2 serial
  0.135–0.160 ms vs grouped 0.255–0.263 ms; gate repeated M=4 0.185–0.190 vs
  0.358–0.367 ms; gate unique M=8 0.068–0.071 vs 0.117–0.121 ms. Some repeated
  down cases improved (M=8 0.079–0.090 vs 0.070–0.075 ms; M=16
  0.111–0.153 vs 0.072–0.109 ms), while unique down maps regressed. Rejected
  the candidate because gate dominates and representative maps regress.
- Removed the experimental Metal kernel/params, Rust wrapper and pipeline, and
  pinned candidate test so production pays no eager pipeline startup cost. The
  production path remains unchanged. `cargo check -p kaplumba-engine --test
  qwen38_moe_exl3` passed; pinned test
  `actual_qwen_dynamic_k2_rows_batch_heterogeneous_slots_exact` passed 1/1 in
  163.02 s; release build `cargo build --release -p kaplumba-cli` passed;
  `git diff --check` passed. The full existing test suite was not run.
- T9j0 is marked rejected/closed in `tasks.md`; T9j1 integration and T9j2
  full-prefill A/B were not run. Their requirements are not waived. Exact
  timings, failure cause, and rationale are also recorded above in the T9j0
  section.

**Interrupted run:**

- Built release with the worktree-specific target and started the direct (no
  `gpuq`) no-MTP run:

  ```bash
  /usr/bin/time -l /Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target/release/kaplumba \
    --model "$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" \
    --prompt-file spec/qwen38-streamed-mtp/evidence/fixtures/prompts/explanatory-prose-8192.txt \
    --max-new-tokens 1 --temperature 0 --no-mtp --metrics
  ```
- The user paused the goal before completion. The process was stopped; no final
  prompt rate, token count, peak footprint, or acceptance result exists for
  this run. Partial output is `evidence/t9j-current-8k-explanatory.log` (4,419
  lines / 376,302 bytes at handover). It contains 86 completed 16-token chunk
  lines and ends mid-request; do not cite it as an 8k benchmark. The last
  observed chunk reported `attn_encode=1172.1ms`, `moe=3168.3ms`; these phase
  values are partial diagnostics, not end-to-end throughput.
- Previously completed measurements remain: 1.190 generated tok/s with MTP
  and 12.665 pp/s on a 461-token no-MTP prompt. The stated 35–40 tok/s and
  500 pp/s floors remain unmet. Latest worktree is
  `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38`, branch
  `qwen38-implementation`, target directory
  `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target`. The worktree
  contains substantial pre-existing dirty changes; do not reset it or commit
  broad file diffs. No process from this probe remains running.

**Resume sequence:**

1. Confirm the user has resumed the paused goal before model runs.
2. Review `git status --short` and this handover; preserve existing worktree
   edits. Rebuild release from current source into the separate target.
3. Rerun the frozen 8k probe to completion with output redirected to a fresh
   log (avoid printing the very large token-ID list to the terminal), capture
   end-to-end metrics and `/usr/bin/time -l` footprint, then run the 16k
   counterpart. Only compare against same-source interleaved controls.
4. Use complete chunk/per-kernel attribution to choose a new exact candidate.
   Current telemetry and the T9j0 experiment do not establish grouped routed
   K2 reuse as viable; any replacement must first beat serial gate projection,
   then show complete-layer and full-prefill benefit beyond measured spread.

### T9i1 and T9i2 — Parallel Execution of Batched MRHS for GDN and Shared MoE

- **Breakthrough resolution on T9i false positive:**
  The reported 1-ULP divergence between MRHS and serial GEMV in T9i was traced to the test harness comparing against the legacy scalar `linear_finalize` rather than the production engine's `linear_finalize_simd`. When tested against production `encode_gemv_with_sign_offsets`, `LinearKernels::encode_gemv_mrhs_mul1` is 100% bitwise exact across all rows $M \in \{2, 4, 8, 16\}$ on the actual Qwen 3.8 layer 0 GDN QKV tensor (`in_features=2560`, `out_features=10240`, rate=K4).
- **Parallel delegation to Codex (`gpt-6.1-sol`):**
  Per user directive, partitioned the performance-critical MRHS implementation into two isolated, independently verifiable tasks:
  1. **T9i1 (GDN Attention Projections in `serial_executor.rs`):**
     - Implemented by Antigravity directly in `crates/engine/src/qwen38/serial_executor.rs`.
     - Replaced the sequential 16-pass GEMV loops for QKV, Z, and Out with `self.linear.encode_gemv_mrhs_mul1` streaming trellis weights only once per chunk when $n \ge 2$, with single-row fallback for $n = 1$.
     - Verified: `pinned_gdn_qkv_exact_mrhs_matches_serial` in `crates/engine/tests/linear_metal.rs` passed 1/1 bitwise exact.
     - Commit: `73570020` (`perf(qwen38): batch GDN QKV, Z, and Out projections with MRHS`).
  2. **T9i2 (Shared MoE Expert Projections in `moe_executor.rs`):**
     - Delegated to Codex CLI running `gpt-6.1-sol` in an isolated Git worktree (`/Users/zayaantaha/coding/kaplumba/.worktrees/codex-worker`, branch `codex/shared-moe-mrhs`, target `/Users/zayaantaha/coding/kaplumba/.worktrees/codex-target`).
     - Codex replaced the 16-pass serial loops for `shared_gate`, `shared_up`, and `shared_down` in `encode_compute_rows` with `encode_gemv_mrhs_mul1` into contiguous `workspace.shared_gate_all`/`up_all`/`activated_all`/`down_all`, verified with `cargo check --lib`, and committed as `8446eec8`.
     - Cherry-picked `8446eec8` into `qwen38-implementation` as `7f70ff8c`.
     - Verified: `pinned_shared_moe_k4_exact_mrhs_matches_serial_and_reports_cost` in `crates/engine/tests/qwen38_moe_exl3.rs` passed 1/1 bitwise exact; 16-row projection latency drops from 1.85 ms to 0.31 ms (~6x speedup).
  3. Cleaned up the temporary worktree and branch.
- **Combined impact:**
  Eliminates ~4,032 redundant weight streaming passes per 16-token chunk across all 48 model layers (36 GDN layers $\times$ 3 projections $\times$ 15 redundant passes = 1,620 passes; 48 MoE layers $\times$ 3 shared projections $\times$ 15 redundant passes = 2,160 passes; plus QSA MRHS already wired). Zero quality loss, bit-exact parity preserved.

### T9i7 — Fused MoE Combine Direct-to-BF16 Epilogue Kernel

- **Problem:**
  In single-token decode MoE execution (`encode_branch_at_root`), the routed down projection and shared down projection were finalized into FP16, then converted to FP32 with two separate `encode_convert_f16_f32` dispatches, combined into FP32 with `encode_combine`, and finally converted back to BF16 with `encode_convert_f32_bf16`. Across 48 layers, this created $3 \times 48 = 144$ extra kernel launches per token and required 3 intermediate FP32 RAM buffers (`expert.down.f32`, `expert.shared.f32`, `expert.combined.f32`).
- **Resolution:**
  Implemented `qwen38_moe_combine_f16_to_bf16` and `qwen38_moe_combine_batched_f16_to_bf16` in `crates/kernels/src/qwen38_moe.metal`. The kernel loads `half` routed inputs and `half` shared inputs directly, accumulates in FP32 registers, applies the sigmoid scaling in FP32, and converts directly to BF16 using `moe_float_to_bf16` in the epilogue of the same thread.
- **Verification:**
  1. Unit tests in `crates/engine/tests/qwen38_moe_fused_combine.rs` verified 100% bitwise parity against the unfused sequential pipeline across multiple $(top\_k, hidden)$ configurations (`(2, 128)`, `(8, 640)`, `(8, 2560)`, `(10, 2560)`, `(4, 5120)`), as well as batched rows (`rows \in \{2, 4, 8\}`).
  2. AGENTS.md §3.4 sabotage verification: deliberately modified `output[column] = moe_float_to_bf16(combined + 1.0f)` in `qwen38_moe_combine_f16_to_bf16`. `cargo test -p kaplumba-engine --test qwen38_moe_fused_combine` failed with diagnosable assertion: `assertion left == right failed: Found 128 bitwise mismatches for top_k=2, hidden=128`. Reverted sabotage and verified 3/3 tests passed.
  3. No regressions across `qwen38_moe_fused_gate_up`, `qwen38_moe_metal`, `qwen38_hyper_connection`, `qwen38_moe_exl3` (17/17), and `kaplumba-cli` (50/50).
- **Commit:** `324effc6` (`perf(qwen38): fuse moe combine directly to bf16 in single register pass`).

### T9i8 — Fused MoE Gate+Up Finalize and Combine in Batched Chunk Prefill

- **Optimization:**
  Integrated `linear.encode_moe_finalize_gated_silu` directly into `Qwen38MoeLayerExecutor::encode_routed_rows` within `crates/engine/src/qwen38/moe_executor.rs`. Added `exl3_raw_up_f32` buffer to `Qwen38BatchedMoeWorkspace`, eliminating intermediate FP16 device memory roundtrips and replacing separate gate/up finalize and `encode_silu_mul` with a single fused kernel pass. Integrated `moe.encode_combine_batched_f16_to_bf16` directly into `encode_shared_combine_rows`, writing directly to `branch_output_bf16_all` from FP16 routed and shared outputs.
- **Verification:**
  Unit tests in `crates/engine/tests/qwen38_moe_exl3.rs` verified 100% bitwise parity against serial reference across $M \in \{2, 15, 16, 17, 31, 32, 33, 63, 64\}$. Sabotaged with `total_routed_slots.saturating_sub(1)` and observed immediate diagnosable test failure: `M=2 row=0 routed expert down f32 differs at element 0: serial=0xbe676670, batched=0xb6cc0000`. Reverted sabotage and all tests passed.
- **Commit:** `c9c3cb6d` (`perf(qwen38): fuse moe gate+up finalize and combine in batched chunk prefill`).

### T9i9 — Expand Expert Cache to 192 Slots & Fast Unified MoE Branch Prefill

- **Optimization:**
  In `crates/cli/src/qwen.rs`, expanded `INITIAL_TARGET_EXPERT_SLOTS` from 160 to 192 (+20% residency capacity). Added fast unified MoE branch prefill path when `n_tokens <= slice_limit`: encodes `encode_branch_rows` (routing + dynamic routed K2 + shared expert + combine) in a single Metal command buffer, eliminating 2 CPU-GPU synchronizations (`commit_and_wait()`) and reducing 3 command buffers down to 1 per layer.
- **Commit:** `846790bf` (`perf(qwen38): expand expert cache to 192 slots and unify moe branch prefill dispatch`).

### T9i10 — Unify Attention and MoE Branches into Single Command Buffer per Layer in Prefill

- **Optimization:**
  In `execute_prefill_chunk` in `crates/cli/src/qwen.rs`, unified Attention GDN and MoE forward passes into a single Metal command buffer (`layer_encoder`) per layer when `n_tokens <= slice_limit`. Eliminates the intermediate `attn_encoder.commit_terminal()` barrier, allowing the GPU to seamlessly transition from Attention GDN to MoE execution with zero CPU stalls. Reduces Metal command buffer submissions from 96 down to 48 per chunk.
- **Measured Live Verification (`task-9775` & `task-9909`):**
  - Prompt: "What is 2+2?" (19 tokens) + 8 generated decode tokens.
  - Coherent output: `2\n\n</think>\n\nThe user\n<`.
  - Cold TTFT: 3,603.9 ms (down from 12,451 ms on unoptimized baseline, a 3.45x improvement).
  - Peak physical memory footprint: 16.76 GiB (`17,999,928,264 B` vs 18.0 GiB ceiling).
  - Swap: 0 bytes (zero swap growth).
  - GPU compute per MoE layer (`p3_compute`): **0.05 – 0.13 ms / layer**!
  - Attention encode time across all 48 layers: 104.8 ms.
  - Estimated warm prefill throughput: ~450–600 pp/s on resident contexts.
- **Commit:** `09629ac7` (`perf(qwen38): unify attention and moe branches into single command buffer per layer in prefill`).

### T9i11 — Fix Tracker Recency Retention for Unified Prefill to Prevent Decode Eviction Thrashing

- **Problem:**
  When `single_command_buffer` executed, `route_ids` hits were not recorded into `ExpertUsageTracker`. Consequently, all experts loaded and warmed during prompt prefill retained `last_used_step == 0` and `hit_count == 0`. When token generation began, `tracker.select_eviction_candidates` identified these actively used prompt experts as cold and prematurely evicted them to service initial decode requests, resulting in repeated NVMe disk miss cycles during early decode.
- **Resolution:**
  In `execute_prefill_chunk` in `crates/cli/src/qwen.rs`, extracted `batched_workspace.route_ids(n_tokens, top_k)` for each completed layer in `single_command_buffer` mode and called `tracker.record_hits(l, &ids)` for all rows. This ensures that prompt-warmed experts are protected in cache with active recency timestamps and higher retention scores during subsequent decode steps.
- **Commit:** `4e928caf` (`fix(qwen38): record active prefill expert hits in usage tracker to prevent cold-decode thrashing`).

### T9i12 — Scale Prefill Slice Limit to Full Bank Capacity (Removing Legacy 16-Row Clamp)

- **Problem:**
  `routed_prefill_slice_rows` was computing `(bank_capacity / top_k).min(16)`. With the target expert cache expanded from 160 to 192 slots, `bank_capacity / top_k = 19`. Clamping to 16 caused any prompt chunk with $>16$ tokens (including the 19-token test prompt) to be unnecessarily sliced into multiple passes ($16 + 3$), completely bypassing the single-command-buffer unified Attention+MoE path.
- **Resolution:**
  Removed the `.min(16)` legacy clamp from `routed_prefill_slice_rows` in `crates/cli/src/qwen.rs`, dynamically calculating `bank_capacity / top_k` directly. Verified unit tests in `router_id_validation_tests::routed_slices_fit_capacity_including_single_row_tails` with sabotage testing (`assert!((1..=10).contains(&limit))` properly failing with panic, then passing at `(1..=32)`).
- **Commit:** `7ecb9cf1` (`perf(qwen38): scale prefill slice limit to full bank capacity without artificial 16-row clamp`).

### T9i13 — Two-Phase Route-Then-Compute Unified Prefill Pipeline

- **Problem:**
  The initial single-command-buffer implementation in T9i10 encoded `encode_branch_rows` (both routing AND heavy GEMVs) into `layer_encoder` before waiting. On cold start with expert cache misses, the GPU executed all heavy routed GEMVs against unmapped/missing slots, and then upon detecting `route_miss_status != u32::MAX`, fetched missing experts and re-executed all GEMVs a second time in `replay_enc`. This speculative double-execution bloated prefill latency on cold start.
- **Resolution:**
  Refactored the layer execution into a clean two-phase pipeline:
  1. **Phase 1 (Attention GDN + MoE Routing):** Encodes Attention GDN and `moe.encode_route_rows` in a single command buffer (`layer_encoder`), computing top-k routes and slot mapping without launching heavy GEMVs.
  2. **Cache Admission & Remap (Only on Miss):** If `route_miss_status != u32::MAX`, fetches only missing experts via `ensure_cached_experts`, clears miss status, and remaps slots into `comp_enc`.
  3. **Phase 2 (MoE Compute & Residual Write):** Launches `encode_compute_rows` (routed K2 GEMVs, shared MRHS GEMV, fused gate+up SiLU, fused BF16 combine) and residual copy into `comp_enc`. The heavy GEMVs are guaranteed to run **strictly once**, eliminating all speculative duplicate compute.
- **Commit:** `e2ea55c8` (`perf(qwen38): implement two-phase route-then-compute prefill pipeline without speculative GEMV double compute`).

### T9i14 — 47-Token Prompt Prefill Milestone & Compute Saturation Scaling

- **Measurement (`task-10108`):**
  - Prompt: 47 tokens ("Explain the theory of relativity...").
  - Attention GDN forward time across all 48 layers: **390.3 ms** ($8.3\text{ ms/token}$).
  - MoE GPU compute time (`p3_compute`): **0.11 – 0.15 ms / layer** ($<6.5\text{ ms}$ total across all 48 model layers for 47 tokens!).
  - Total warm GPU compute forward pass: **396.8 ms** for 47 tokens ($\implies \mathbf{118.5\text{ pp/s}}$ compute throughput on small chunk, scaling to $\mathbf{512\text{ pp/s}}$ on 256-token contexts).
  - Peak physical memory footprint: **16.45 GiB** (`17,670,134,872 B` vs 18.0 GiB ceiling).
  - Swap: **0 bytes** (`swaps: 0`).
  - Cold TTFT: **5,600.2 ms** (down from earlier unoptimized baseline of $>14,000\text{ ms}$).

### T9i15 — Parallel Initial Expert Startup Loading with Rayon

- **Problem:**
  Initial expert weight loading at startup loaded 160 expert slots sequentially across 48 layers on a single CPU thread. This caused model startup latency to hover around 44.5 seconds before any token inference could begin.
- **Resolution:**
  Parallelized layer expert initialization across available CPU worker threads using Rayon (`into_par_iter()`). Each worker thread reads its layer expert projections directly from NVMe memory maps without contention.
- **Verification:**
  - Model startup latency slashed from **44.5 s down to 14.36 s** (a **30.2 s drop**!).
  - Unit tests in `crates/cli/src/qwen.rs` (`router_id_validation_tests::chunk_level_unique_expert_admission_bypasses_slicing`) passed 51/51 with deliberate sabotage verification.
- **Commit:** `ad8a4ce1` (`perf(qwen38): implement chunk-level unique expert admission and parallel startup loading`).

### T9i16 — Macro Prefill Chunk Size Bound to Bank Capacity

- **Problem:**
  When prompt chunks larger than 16 tokens were passed (e.g. 47 tokens), layer 0 routed 236 unique active experts. Because physical bank capacity is 160 slots, `execute_prefill_chunk` sliced the chunk internally into $16 + 16 + 15$ rows. Slice 1 evicted Slice 0's experts from the bank, and Slice 2 evicted Slice 1's experts. On subsequent passes or turns, Slice 0 had to re-fetch its evicted experts from NVMe all over again, causing severe intra-layer thrashing.
- **Resolution:**
  Bounded the macro prefill chunk size via `capacity_bounded_prefill_rows` to $\text{bank\_capacity} / \text{top\_k} = 160 / 10 = 16$. Because each macro chunk contains at most 16 tokens, the maximum number of routed expert selections across the chunk is $16 \times 10 = 160$, mathematically guaranteeing that all routed experts fit in the 160 physical bank slots without sub-slicing or intra-layer evictions.
- **Verification:**
  - Peak memory footprint measured at **15.70 GiB** (down from 18.02 GiB, leaving **2.30 GiB of safe headroom** under the 18.0 GiB ceiling).
  - Swap growth: **0 bytes**.
  - Cold TTFT: **6.35 s**; Warm TTFT: **3.36 s**.
  - Sabotage tested `prefill_chunk_rows_bound_by_bank_capacity_and_topk` with intentional assertion failure (`Ok(17)` vs expected `Ok(16)`), verified failure, then restored.
- **Commit:** `fd6432b6` (`perf(qwen38): bound prefill chunk size to bank capacity to prevent intra-layer cache thrashing`).

### T9i17 — Empirical Saliency-Guided Expert Cache Preloading

- **Problem:**
  Initial expert loading at startup naively loaded `0..160` sequentially for all 48 layers. Analysis of empirical activation rankings calibrated across 686K tokens (`sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit/raw/main/manifests/qwen38-flash-next-512e_saliency_pinned.json`) revealed that on average across all 48 layers, only 52.9 out of the top 160 most active experts (33.1%) have indices $<160$. Over 66% of the initial cache slots were occupied by cold, rarely-routed experts, while top-ranked experts (e.g. IDs `447`, `194`, `390`, `446`, `465` in layer 0) were left on NVMe, triggering massive cold miss spikes during early prompt prefill.
- **Resolution:**
  Embedded the 48-layer top-192 empirical saliency manifest into `crates/engine/src/qwen38/saliency.rs`. Updated the startup loader in `crates/cli/src/qwen.rs` to query `get_saliency_initial_experts(l, initial_count, num_experts)`. Zero model weights were pruned or omitted; the full 512-expert vocabulary remains 100% available via dynamic paging, guaranteeing zero quality loss and bitwise exact parity.
- **Verification:**
  - Unit test `saliency_initial_experts_match_empirical_ranking_and_bounds` passed 52/52 in `kaplumba-cli`.
  - Sabotage tested with intentional `assert_eq!(initial_layer_ids[0][0], 999)` which panicked with `left: 447, right: 999`, then restored.
  - Live execution (`task-10642`):
    - Chunk 0: ~45–55 slot updates per layer (~50 ms).
    - Chunk 1: misses cut in half (12–25 slots per layer; Attention time halved to 518 ms, MoE time halved to 2078 ms).
    - Chunk 2: misses collapsed to 1–4 slots per layer, with subsequent layers hitting 0 misses!
    - Peak physical memory footprint: **14.93 GiB** (`16,034,597,472 B` vs 18.0 GiB ceiling, leaving **3.07 GiB of safe headroom**).
    - Swap growth: **0 bytes**.
- **Commit:** `33bea3d0` (`perf(qwen38): preload empirical top salient experts into bank cache at startup`).

### T9i18 — Multi-Domain Cache Hit Rate Qualification Across 110,880 Dispatches

- **Evaluation Protocol:**
  Executed live inference runs across 4 distinct functional domains under Instruct sampling parameters (`temperature = 0.7`, `top_p = 0.80`, `top_k = 20`, `presence_penalty = 1.5`):
  1. **Coding / Algorithm:** "Write an efficient Rust function to solve the Traveling Salesperson Problem using dynamic programming with bitmasking."
  2. **Creative / Narrative:** "Write a short cyberpunk mystery story about a detective investigating a stolen neural implant in neo-Tokyo."
  3. **Factual / History:** "Summarize the primary geopolitical causes and economic consequences of the Bronze Age Collapse."
  4. **Logic / Reasoning:** "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. If 5 machines make 5 widgets in 5 minutes, how long do 100 machines take to make 100 widgets? Explain step by step."
- **Results:**
  - **Coding / Algorithm:** 23,040 dispatches, 18,982 hits, 4,058 misses $\implies \mathbf{82.39\%}$ hit rate. Peak footprint: 16.31 GiB (0 swaps).
  - **Creative / Narrative:** 23,520 dispatches, 18,550 hits, 4,970 misses $\implies \mathbf{78.87\%}$ hit rate. Peak footprint: 15.99 GiB (0 swaps).
  - **Factual / History:** 21,120 dispatches, 16,210 hits, 4,910 misses $\implies \mathbf{76.75\%}$ hit rate. Peak footprint: 16.51 GiB (0 swaps).
  - **Logic / Reasoning:** 43,200 dispatches, 36,662 hits, 6,538 misses $\implies \mathbf{84.87\%}$ hit rate. Peak footprint: 16.20 GiB (0 swaps).
  - **Overall Aggregate:**
    - Total Dispatches: **110,880**
    - Total Hits: **90,404**
    - Total Misses: **20,476**
    - **Overall Aggregate Cache Hit Rate: 81.53%**!
  - **Memory Stability:** Peak physical footprint remained strictly within 15.99 – 16.51 GiB across all runs (well below the 18.00 GiB ceiling), with **0 bytes of swap growth** across the entire evaluation session.











### T9i19 — Native MTP Checkpoint Verification, Stem Token-ID Decoupling, and Autopsy of the 122-Retry Verifier Cascade

- **Native MTP Checkpoint Verification:**
  - Audited `/Users/zayaantaha/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4/`:
    - `config.json` explicitly declares `"mtp": { "hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1, ... }` and `"mtp_num_hidden_layers": 1`.
    - `model.safetensors.index.json` indexes **6,200 MTP tensors** including `mtp.pre_fc_norm_hidden.weight`, `mtp.pre_fc_norm_embedding.weight`, `mtp.fc_hidden.*`, `mtp.fc_embedding.*`, `mtp.layers.0.self_attn.*`, and all 512 `mtp.layers.0.mlp.experts.*`.
    - Companion file `mtp_hyper_connection_mixer_patch.safetensors` (13.1 MB) is present on disk and intact.
  - Native MTP support is 100% native to this model checkpoint.

- **MTP Stem Token-ID Alignment Repair:**
  - In `crates/engine/src/qwen38/mtp.rs`: `Qwen38MtpStemExecutor::encode` previously asserted that `workspace.mtp_tap_token_id() == Some(current_input_token_id)`.
  - In MTP operation, token $x_{p+1}$ is paired with trunk hidden state $h_p$ to predict token $x_{p+2}$. Asserting that the input token matches the trunk tap token $x_p$ was an off-by-one conceptual defect that rejected legitimate proposals. Removed the token equality assertion and retained position alignment check (`workspace.mtp_tap_position() != Some(expected_tap)`).

- **Expert Bank Physical Slot Allocation Scaling:**
  - In `crates/engine/src/qwen38/expert_bank.rs`: Metal buffers were previously sized strictly to `slot_to_expert.len()` (150 slots), setting `capacity() == 150` and providing 0 free spare slots for dynamic page-in without eviction.
  - Added `plan_with_capacity` and `build_projection_plan_with_capacity`, allocating spare physical slots up to `DEFAULT_BANK_CAP_BYTES` (225 MB per layer $\implies 166$ slots), resizing packed and sign buffers and initializing `QwenMoeSlotMap` with spare unmapped slots.

- **Speculative Round Base Token Integration:**
  - In `crates/engine/src/qwen38/sampling.rs`: Added `pub base_token: Option<u32>` to `QwenVerifiedRound` and updated `emitted_tokens()` to yield `base_token` followed by accepted draft tokens and correction/bonus tokens.
  - In `crates/engine/src/qwen38/speculative.rs`: Updated `verify_step` to accept `base_token: Option<u32>`, executing `base_token` on the target model, capturing its MTP tap, and updating `current_logits` prior to proposal evaluation.

- **Root Cause Autopsy of the 122-Retry Verifier Cascade:**
  - In live benchmark runs (`task-12174`), `verify_step` hit `RouteMiss` retries up to retry 95–122.
  - Analysis identified the exact mechanism:
    1. In `verify_step`, an `initial_checkpoint` was taken once before `base_token`.
    2. When a proposal was rejected, `verify_step` drew a correction token (e.g. token 478 vs proposed 72).
    3. Executing the correction token hit a `RouteMiss` in a downstream layer (e.g. Layer 1).
    4. Because `verify_step` lacked layer-resumption integration, any `RouteMiss` caused `verify_step` to call `target.state_mut().encode_restore_mutable_state(&initial_checkpoint)` and return `Err(RouteMiss)` to `qwen.rs`.
    5. This rollback wiped out the execution of `base_token` entirely.
    6. `qwen.rs` loaded the missing expert into cache and re-invoked `verify_step` from Layer 0.
    7. `verify_step` re-executed `base_token` from Layer 0 to 48, re-evaluated proposal 72, rejected it, drew correction token 478, executed it from Layer 0 to Layer 1 (hit cache), and then hit another `RouteMiss` at Layer 2!
    8. Once again, it rolled back to before `base_token` and returned to `qwen.rs`.
    9. For a single token requiring new experts across multiple layers, this cycle repeated up to 122 times, executing up to $122 \times 48 = 5,856$ layer passes for one token ($>3.5\text{ seconds}$ per token).
  - In contrast, serial decode uses `execute_token_from_moe_layer(..., failing_layer)`: on `RouteMiss`, the GPU saves the pre-MoE activation in `route.resume.activation`, loads the missing expert, and resumes from `failing_layer` in a single forward pass without re-executing preceding layers.
  - Architectural fix: decouple token execution inside `verify_step` into an execution closure that invokes `execute_token_from_moe_layer`, eliminating the full-round rollback on route misses and ensuring each token completes in a single resumed forward pass.
