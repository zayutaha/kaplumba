# Task ledger

The user authorized implementation on 2026-10-16 after the documentation-only
draft. The pilot closed no-go at the first 8k exactness failure. This closes the
research decision, not the >=30% throughput objective. Unstarted tasks below
are waived for this stopped design; do not resume them without a new scoped
task. The plain production path remains unchanged.

- [x] **D1 — Draft the confirmed MTP-only specification.** Files: `spec.md`,
  `plan.md`, `tasks.md`, `implementation_notes.md` in this folder. Record native
  assistant identity/semantics, corrected historical evidence, +30% per-cell
  acceptance, complete cost model, bounded pilot and future tasks. Validate
  document consistency, source pointers, byte/time arithmetic, links, whitespace
  and docs-only scope. Structure/source/arithmetic validation passed; all
  future tasks remain unchecked. No runtime or test-coverage claim. Commit:
  `93ada92`; this ledger follow-up records the resulting hash.

## Future diagnostic stages: G0/G1

- [x] **T0a — Pin code and model provenance.** Files: new
  `evidence/provenance.json`, this ledger/notes. Record exact source commit and
  dirty-tree status, binary identity if already built, target/assistant/tokenizer
  paths, sizes and hashes, runtime/config details, and current OS memory/swap.
  Validate the manifest against deliberately changed expected values. Do not
  load a model for this task. Hash-mutation check passed. Commit:
  `5179de6` (ledger follow-up).
- [x] **T0b1 — Freeze exact tokenizer-backed prompt fixtures.** Files: new
  `crates/engine/examples/mtp_fixture_tokens.rs`,
  `evidence/fixtures.json`, nine frozen prompt fixtures, this ledger/notes.
  Use distinct repository prose, Rust source, and technical documents; render
  through the target tokenizer/chat template and freeze exact 8,192/16,384/
  20,480-token inputs. Reject unsupported media markers, missing/empty sources,
  wrong counts and changed hashes. Keep the helper deterministic and CPU-only.
  Validate it against the target tokenizer and a deliberately changed hash.
  Validation passed: 9 exact fixture hashes/counts verified; deliberate hash
  mutation rejected; malformed inputs rejected; 9 tokenizer/chat tests and 2
  helper tests passed. Commit: `110f32a`.
- [x] **T0b2 — Measure the plain long-context baseline.** Files:
  `evidence/baseline.csv`, this ledger/notes. For each frozen fixture, run
  greedy and default sampled generation through the existing production
  `generate_gpu` path with 256 requested output tokens and fixed seed. Record
  actual output count/EOS, binary hash, prompt hash, timings and before/after
  OS memory/swap; preserve all failures and contaminated runs. Check timing and
  token-count boundaries independently. Requires T0b1 and a free GPU; serialize
  runs through `scripts/gpuq try --`. This is the contemporaneous plain
  baseline, not final interleaved acceptance. All 18 cells completed with 256
  tokens and no EOS; metrics, hashes and before/after resource state are in
  `evidence/baseline.csv`. Every cell is marked resource-contaminated because
  swap was already 3.1–5.2 GiB before runs and remained elevated. Decode-rate
  medians across the three prompt families: 8k greedy 13.680/sample 13.764,
  16k greedy 13.042/sample 12.990, 20k greedy 12.824/sample 12.542 tok/s.
  These characterize throughput only and do not pass memory acceptance.
  Commit: `5f5b8a2`.
- [x] **T1a — Validate the native assistant config before loading weights.**
  Files: `crates/engine/src/drafter.rs`, focused CPU-only config tests.
  Reject incompatible model type, dimensions, layer types, RoPE/window/MLP
  settings, embedding/head tying, ordered embeddings, or affine quantization
  before allocating Metal buffers. Pin the accepted local config hash and test
  each rejected boundary by mutating one field. This validation subtask can run
  while T0b2 uses its isolated benchmark binary. Passed the native synthetic
  config cases and actual installed config; deleting the sliding-window check
  made the boundary test fail with `unwrap_err` receiving `Ok`, then restoring
  it returned all 4 tests to passing. Implementation commit: `aa66484`; this
  ledger follow-up records its hash.
- [ ] **T1b — Make the native assistant oracle durable.** Files:
  `crates/engine/tests/drafter_forward.rs`, new bounded native-MTP fixture data.
  Pin the installed native reference contract and test 10752 ->1024 ->5376
  hidden flow, own 1024-wide head, target embedding scale, fixed position and
  shared masks at early and wrapped contexts. Required fixtures fail if absent;
  never count an early-return skip as validation. Use predeclared assistant
  numerical tolerances without weakening target exactness. Mutate hidden-row
  selection, embedding scale and query position independently; record failures.
- [ ] **T2 — Repair native acceptance measurement.** Files:
  `crates/engine/examples/mtp_acceptance.rs`, focused new
  `crates/engine/tests/native_mtp_acceptance.rs`, notes/evidence. Match the
  unprocessed-token contract; retain actual KV positions; remove the 900-token
  truncation and hardcoded projected throughput; use greedy proposals with
  target-only RNG draws. Measure K=1..5 survival and actual emitted counts at
  8k/16k/20k on frozen fixtures. Test first/last rows, rejection depth, bonus,
  real-context limit and zero rounds; mutate pairing, absolute positions, bonus
  counting and target draw cursor. Record G0 outcome and no-go cases.
- [ ] **T3 — Measure existing verifier exactness and cost.** Files: new
  `crates/engine/tests/native_mtp_verify.rs`, `evidence/verify.csv`, notes/ledger.
  Replay known target continuations through B=2..6; compare every capped target
  logit and retained cache/hidden state with sequential production decode,
  including later continuation and ring/growth boundaries. Time full target
  body+head and rollback; derive per-cell remaining budget using corrected
  acceptance. Mutate selected rows, positions, cache retention and timing/count
  records. **Waived:** the first complete 8k MTP output already differed from
  plain decode; G3's early hard-failure stop made verifier optimization and
  remaining cells unnecessary for this design. Do not treat this as a passed
  verifier or a measured speedup.

## Waived after the G3 no-go: bounded pilot G2

- [ ] **T4 — Expose frozen GPU shared-KV views.** Files:
  `crates/engine/src/model.rs`, `gpu_cache.rs`, `drafter_model.rs`, focused
  `native_mtp_views` tests. Retain buffers and explicit absolute-position,
  physical-slot, valid-prefix and layer-type metadata without copying cache
  contents. Validate early/wrapped/grown caches, stale-view rejection and
  buffer lifetime while work retires. Mutate slot/valid-end selection and observe
  numerical/state failure. Record owned-byte accounting.
- [ ] **T5 — Add encoder-facing affine projection.** Files:
  `crates/kernels/src/affine.rs`, `crates/kernels/tests/affine_gemv.rs`.
  Encode caller-owned buffers into the caller's encoder; retain synchronized
  diagnostic wrapper. Validate shapes, group size, nonzero offsets where
  supported, undersized buffers and output equality; mutate the encoded
  weight/scale binding and prove the selected new path fails. No kernel tuning
  without cost evidence.
- [ ] **T6 — Encode the complete native assistant.** Files:
  `crates/engine/src/drafter_model.rs`, conditional assistant-only changes in
  `crates/kernels/src/affine.metal`/`attention.{rs,metal}`, focused
  `native_mtp_draft` tests and evidence. Own reusable scratch; encode target
  embedding input, four shared-KV layers, own head/argmax and recurrent hidden
  without per-operation waits/host vectors. Compare all stages/proposals to T1,
  including head and long-context attention. Mutate head input and shared-cache
  bindings. Report full K-step cost and <=64 MiB owned scratch. If tuning is
  needed, amend this task into separately verifiable edits before proceeding.
- [ ] **T7a — Conditional exact small-block FFN projections.** Files:
  `crates/kernels/src/linear_repacked.metal`, `linear.rs`, focused native-MTP
  kernel tests. Only if T3 proves a gap, implement B=2..6 gate/up/down work
  sharing with each row's production FP/split-K order. Test actual loaded
  weights, independent gate/up signs, offsets, tails and split partials;
  mutate extraction in the reached candidate. At most two measured variants
  per family. Record exactness and weighted full-model cost contribution.
- [ ] **T7b — Conditional exact small-block attention projections.** Files:
  `crates/kernels/src/linear_repacked.metal`, `linear.rs`, focused tests.
  Apply only a T3-proven necessary change to QKV/QK/O, keeping independent
  transforms and per-row arithmetic. Validate all actual sliding/full shapes,
  offsets, signs and split reductions; mutate the selected candidate and
  record numerical failure. Same two-variant limit; commit separately.
- [ ] **T7c — Conditional exact all-row 6-bpw target head.** Files:
  `crates/kernels/src/linear.metal`, `linear.rs`, focused tests. Preserve full
  vocabulary, actual row-major packed offset, softcap and target FP16 store
  semantics. Test B=2..6 against production head on loaded hidden rows,
  including close/tied ranks and sampled inputs. Mutate actual head binding;
  require diagnosable failure. No approximate vocabulary shortcut.
- [ ] **T8a — Conditional per-row target transforms.** Files:
  `crates/kernels/src/elements.{rs,metal}`, focused tests. Fix only proved
  norm/RoPE/residual/final-hidden differences between existing batch and decode
  semantics. Test raw stored bits at every row and both attention layer types;
  mutate row stride/final-norm selection and record failures.
- [ ] **T8b — Conditional exact target attention.** Files:
  `crates/kernels/src/attention.{rs,metal}`, focused tests. Match per-row
  production reduction/masking while using bounded online-softmax scratch.
  Test future-key exclusion, 1024 window edges, full attention, cache growth
  and rejected-tail masking. Mutate actual mask/reduction input and record
  failures; measure whole-block cost, not just one attention shape.
- [ ] **T9 — Integrate an isolated exact verifier.** Files:
  `crates/engine/src/model.rs`, `gpu_cache.rs`, `native_mtp_verify` tests.
  Route B=2..6 through proved components, return normalized hidden rows, retain
  needed ring history and expose state without altering default M=1 dispatch.
  Skip T7/T8 items only with explicit passing existing-path evidence. Verify
  all logits/KV/hidden bits plus repeated accepted-pattern continuation;
  mutate routing and selected cache position. Record G2 cost/memory decision.

## Stopped round pilot: G3

- [ ] **T10 — Build a native MTP transaction runner.** Files: new
  `crates/engine/src/mtp.rs`, `lib.rs`, focused `native_mtp_round` tests;
  `model.rs`/`gpu_cache.rs` only for proved rollback gaps. Use the pending-token
  contract and reached target-draw walk; no draft RNG or extra anchor forward.
  Test all acceptance depths, short remaining budgets, EOS, ties, target RNG/
  policy state, repeated ring rejections, errors and cancellation. Mutate
  rollback, bonus count and unused-row target draws independently. No CLI or
  product chat wiring in this task.
- [x] **T11 — Earn the implementation decision (early hard-failure stop).**
  Files: `evidence/pilot_decision.md`, this ledger/notes. A complete 8k greedy
  K=3 run returned 256 tokens but differed from plain decode (7 accepted
  proposals across 248 rounds). This fails exactness, so the remaining contexts,
  modes, CI schedule and product gates were stopped. The elapsed figures include
  separate prefills and are explicitly not decode throughput. No product code
  was enabled. The 30% goal remains unmet. Commit: `297936b`.

## Waived product work (G3 failed)

- [ ] **T12 — Add opt-in engine configuration/generation.** Files:
  `crates/engine/src/mtp.rs`, `generate.rs`, `lib.rs`, focused engine tests.
  Validate assistant path/K; use the shared runner for one-shot generation and
  plain fallback. Test disabled, unsupported policy, missing/corrupt model,
  invalid K, short budget and output failure. Mutate routing to plain decode;
  selected-path test must fail. No implicit downloads.
- [ ] **T13 — Integrate cached ChatSession turns.** Files:
  `crates/engine/src/chat.rs`, `crates/engine/tests/multi_turn_chat.rs`, focused
  native-MTP chat tests. Preserve pending-token state, prompt suffix reuse,
  system-prompt changes, reset/branch history, sampler updates and early EOS.
  Validate multi-turn output against fresh canonical replay after rejection,
  reset and output error. Mutate retained prefix/cursor; record failure.
- [ ] **T14a — Wire CLI opt-in flags.** Files:
  `crates/cli/src/args.rs`, `main.rs`, `chat.rs`, `serve.rs`, CLI tests. Pass the
  same optional assistant path/K to engine and serving initialization. Test
  errors, disabled behavior, explicit file paths and one-shot/chat parity.
  Mutation must prove the requested MTP route was reached.
- [ ] **T14b — Wire the resident server worker.** Files:
  `crates/server/src/worker.rs`, affected server configuration/worker tests.
  Carry validated optional engine config without loading a second target or
  adding a UI flow. Amend touchpoints before editing if worker configuration
  requires another module. Test retained chat, cancellation, failure and
  unchanged disabled behavior; mutate worker-to-session config propagation.
- [ ] **T15 — Complete quality and lifecycle regression checks.** Files:
  focused `native_mtp_*` tests, existing affected suites, notes/ledger. Run
  AC1 across long/short contexts and multiple seeds; validate full-target
  sampler rows, every acceptance depth, state after rejection/growth/error,
  repeated turns, EOS and unsupported-policy fallback. All coverage claims
  require named selected-branch sabotage failures and restored passing runs.
- [ ] **T16 — Demonstrate acceptance or report the unmet bar.** Files:
  `evidence/`, future `results.md`, this ledger/notes. Run AC2-AC5 with the
  predeclared interleaved schedule, CIs, memory inventory and complete user-
  visible timing. Publish every sample and negative result. Reconcile AC1-AC6
  explicitly; do not relabel a retained plain default as a throughput success.
  Remove temporary harnesses/worktrees and leave no model process running.

The encoded single-step oracle and assistant prototype were exercised during
the stopped pilot. The later host-path oracle failure used transposed fixture
K/V and is invalid; with raw layout, host hidden output is within 0.015625 of
the frozen oracle, but the corrected encoded and recurrent oracle have not
been rerun. The required mutation suite was not completed. The full round
prototype was removed after its failed output comparison. T1b/T2/T4-T10 and
T12-T16 remain unchecked or are waived above; none is to be represented as
complete.

## Reopened correctness and 95% acceptance follow-up

The active acceptance target is sampled decoding at temperature 1.0, top-k 64
(top-p remains the configured 0.95 default). Short context must reach 95%
before any new 8k acceptance run. Sampled assistant proposals use a
distribution-exact accept/reject walk; fixed-seed sampled token equality is not
required, but the output distribution must remain exact.

- [x] **T20 — Diagnose sampled token-equality acceptance.** Files:
  `crates/engine/src/sampler.rs`, `crates/engine/src/mtp.rs`, sampler/MTP unit
  tests, this ledger and notes. Compare greedy proposals, common-random-number
  proposals and assistant sampling. Preserve exact seeded target output during
  this diagnosis, then replace token-equality sampling when evidence shows it
  cannot serve the 95% gate. Result: common random numbers reached 16/65 =
  24.62% at K=3 and were superseded by T21. Evidence:
  `evidence/sampled_acceptance_2026-10-16.md`.
- [x] **T21 — Implement distribution-exact sampled acceptance.** Files:
  `crates/engine/src/sampler.rs`, `crates/engine/src/mtp.rs`, tests and notes.
  Expose the configured truncated distribution and implement p/q acceptance and
  p-q residual correction. Test normalization, support, q=p, disjoint support,
  and target-distribution reconstruction. Count accepted proposals over all
  proposals issued. The residual sign sabotage failed with a diagnosable test
  error, and the restored implementation passed. Statistical end-to-end
  validation remains under T22. Commit: `77f1d4e`.

- [ ] **T22 — Pursue the 95% short-context threshold.** Files: proposal policy,
  short-context evidence and notes. Keep target temperature 1.0/top-k 64 and
  exact target distribution. Tune only assistant proposal policy; raw counts
  include unverified tails. Do not run 8k before a >=95% short-context result.
  Current best stable estimate is 87/168 = 51.79% at K=1, draft temperature
  0.0; the diagnostic MTP arm is slower than plain decode. The one-step MLX
  oracle passes. If the installed assistant cannot reach the gate, record the
  result and request a scope change before using another drafter or target
  logits.

T20 experiment: K=3 reached 16/65 = 24.62%, despite fixed-seed output equality.
T21's p/q path is implemented and unit-tested, but its statistical end-to-end
distribution check remains open. Short-context evidence
now includes a 256-token K=1 run at target temp=1/top-k=64: 87/168 = 51.79%;
plain 14.39 tok/s, MTP 7.61 tok/s. One-step assistant oracle passes early and
wrapped. The 95% bar remains unmet; no 8k run has been made.

- [ ] **T17 — Localize the 8k mismatch with row-level evidence.** Files:
  focused `native_mtp_diagnostic` test/example, `evidence/`, this ledger and
  notes. Reconstruct only the opt-in diagnostic path needed to log pending
  token/position, K proposals, each target row decision, cache cursor, accepted
  prefix, rollback and first mismatch. Compare sequential and batched target
  rows/cache from the same frozen 8k fixture, including the production-pipeline
  versus serial discrepancy at output index 32; compare every recurrent
  assistant step to the pinned reference. Count all proposed tokens. Run the
  existing target-verifier regression first. Do not benchmark throughput.
  Sabotage row selection and proposal ordering to prove the diagnostic catches
  each fault.
  The diagnostic scaffold and 8k row-zero replay are in `2b25c7d` and
  `evidence/followup_8k.md`; recurrent-oracle comparison, full cache-state
  comparison, and row/order mutation coverage remain incomplete, so T17 stays
  open. Durable early/wrapped assistant-oracle and 8k pipeline-vs-serial tests
  have been added and compile with `--no-run`; runtime validation is pending
  the 14 GiB GPU-load gate. Source review corrected the sliding-cache bound:
  it can reach `sliding_window + prefill_chunk` (2,048 default), not the
  8,192-token prompt length. The 1,024-entry prototype buffer was too short,
  but that fact alone does not identify the original divergence.
- [x] **T18a — Match the wrapped assistant mask boundary.** Files:
  `crates/engine/src/drafter_model.rs`,
  `crates/engine/tests/native_mtp_assistant.rs`, this spec/plan and evidence.
  Keep rotary/causal position at `kv_valid_len - 1`; shift only the sliding
  lower boundary to match MLX's local offset. Early/wrapped host and Metal
  oracle passed, and adding a stale key at `kv_valid_len` leaves all outputs
  bit-identical. Reverting the lower-boundary shift makes wrapped hidden error
  1.0; moving causal position to `kv_valid_len` leaks the stale key. No target
  model or 8k prompt is loaded by this oracle. Commit hash will be recorded
  after the corrected implementation is committed.
- [ ] **T18 — Fix the remaining target decode divergence.** Files: only the failing
  engine/kernel module(s), focused regression tests and this evidence. Amend
  this spec and plan before widening scope. Require exact greedy token/state
  agreement with sequential target decode through rejection, rollback and later
  continuation at the failing context. Keep a serial reference path for the
  test. Do not weaken tolerances or enable production MTP. Test all relevant
  boundaries and prove a targeted mutation fails. Recovered assistant position
  metadata now uses the target cache's full live positions buffer; affine
  scalar constants use the shader's three separate slots. At 8k, 33-token
  greedy output matched serial non-pipelined target decode across accepted and
  rejected rounds. The scalar-binding mutation failed with zero outputs and
  the restored affine suite passed 2/2. These are diagnostic scaffold repairs,
  not an isolated fix for the original divergence: the recovered position
  defect lacks a controlled before/after result, and default pipelined decode
  still diverges at output index 32 (token 600 vs 532). The previous
  assistant-oracle failure was a transposed-KV fixture bug; raw-layout host
  comparison is within tolerance, and T18a closes the wrapped mask defect.
  The full target-pipeline mismatch remains open.
  Diagnostic scaffold commit: `2b25c7d`.
- [ ] **T19 — Measure the 95% acceptance objective.** Files: diagnostic runner,
  frozen evidence and notes. Start with the fixed short-context cell; run the
  frozen 8k workload only if short-context acceptance reaches >=0.95. Report
  raw proposals, accepted proposals, unverified suffixes, per-depth survival,
  rounds, and ratio. Count every issued proposal. If the installed assistant
  misses the bar after correct conditioning, record the shortfall and stop
  rather than manipulating K, denominator or fixture selection. Revisit 30%
  throughput only if R2 and R9 pass. The corrected 8k prose, greedy, K=3
  rerun measured 13/51 = 25.49%, with exact output against the serial
  non-pipelined baseline. The initial short prompt ended at EOS after six
  proposals (3/6); the fixed open-ended prompt issued 55 proposals and
  accepted 20 (36.36%), with exact output. The short gate fails, so do not run
  another 8k measurement or the broader matrix. No speedup is claimed.
  Evidence: `evidence/followup_8k.md` and the 2026-10-16 implementation notes.

The user authorized T17-T19 on 2026-10-16. Product tasks T12-T16 remain waived
until the reopened gates pass; no product MTP path is enabled.
