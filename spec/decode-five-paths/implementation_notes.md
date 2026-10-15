# Handover

## Forced-load profiling completed

- User's “just force load it” explicitly waived the low-memory prerequisite for these runs; retained engine GPU lock. Model loaded in 2166 ms with 12,046,221,312 eligible bytes locked. No swap growth; low unused-memory warning did not predict load failure.
- Sequence A1/T/A2/K/A3 + automatic-chat PTY smoke completed. Uninstrumented rates 14.29/14.40/14.47 tok/s, identical normalized output text. CPU timing median encode/wait 1.89/66.96 ms. Kernel attribution MLP gate/up + down 57.72%. See `evidence/chat-profile.md` and raw logs for commands, hashes and limitations.
- Corrected profiler command before running: `KAPLUMBA_DECODE_PROFILE=kernel` does not create a profile in `forward_step_pipelined`; use `KAPLUMBA_GPU_PROFILE=1 KAPLUMBA_GPU_PROFILE_DECODE=1`. Remove load warmup/prefill tables, then first eight decode samples, when aggregating. Profiling forces synchronization; no claimed production speed from profile rates.
- Automatic chat requires terminal stdin. A redirected file without `--chat` enters one-shot generation, so used a PTY, sent the first fixture prompt, waited for response, then `/exit`.
- `/usr/bin/time -l` footprint was unexpectedly ~1.24 GB while max resident set was ~13.36 GB. Preserve raw fields; do not claim memory acceptance. Shard hashing performed only after inference completed.
- No engine changes or optimization tests. T0, T2a/T2b, T4c, T5a and T6 retain outstanding acceptance work. Next technical candidate should target measured MLP cost; occupancy/ALU-vs-bandwidth attribution and quality-preserving A/B remain unresolved.

## Chat profiling follow-up

- User authorized profiling actual chat and controlled baseline. Prepared `evidence/chat-profile.md` and fixed three-turn input; T0/T2a/T3a/T5a remain incomplete until runtime evidence exists.
- Found stale 350-dispatch assertion: source deferred sparse path hardcodes 100 and overrides the generic decode setting. Corrected plan. Existing profiling modes force synchronous sparse execution, so their rates cannot stand in for ordinary chat throughput.
- GPU checks reported 0.9 then 0.3 GiB unused; no model run attempted. Requested user free memory. No new speedup claimed, no runtime change or tests in this documentation step.

## 2026-10-15 — follow-up static audit; user restricted work to spec amendment

- Found loader/inference queue mismatch in T4b: `weights.rs:424` attaches `MetalContext::queue`; `model.rs:3845` creates a different inference queue; `chat.rs:422` uses the latter. No missing attachment to the inference queue is tested by the existing allocation-count assertion.
- Identified swallowed residency creation errors (`model.rs` `.ok()`), missing explicit detach ownership, and insufficient mutation evidence. Added T4d before T4c to resolve these in future implementation; do not claim a measured leak or speed penalty from static inspection.
- Read primary Apple residency-set guidance: https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets and https://developer.apple.com/documentation/metal/mtlresidencyset/requestresidency%28%29 . Queue attachment and residency preparation are distinct operations; preparation was already present before T4b.
- User changed the request from investigation/fix to “jst amnd spec no fix” before any runtime edits. Only this spec folder changed. No tests/model loads performed. GPU status during read-only investigation: 1.1 GiB unused, 2513 MiB swap, no live queue owner reported.
- User then explicitly said “impl it”, authorizing T4d implementation/tests; this supersedes only the prior no-fix instruction for the queue-wiring correction. Implement one T4d commit; no model run until `gpuq status` reports at least 14 GiB unused.

## T4d — inference queue registration

- `WeightArena` and `TextWeights` residency creation now require the caller's target `CommandQueue`; `TextModel::finish_construction` passes its `forward_queue`, which chat uses. `ResidencyRegistration` owns the queue and set together; it supports idempotent detach and unregisters before releasing the Objective-C set. The set itself does not retain the queue, avoiding a retain cycle.
- Kept optional-residency fallback. `finish_construction` now prints `warning: Metal weight residency unavailable: ...` instead of discarding creation errors via `.ok()`.
- Focused test creates separate loader and inference queues and checks registration follows the requested queue, then explicit detach twice and drop. Wrong-queue mutation (routing builder to `self.context.queue()`) fails at `registration.is_attached_to_queue(&inference_queue)`. Omission of registration fails with `sabotage: skipped queue registration`. Both reverted; final focused test passes 1/1.
- `cargo test -p kaplumba-engine --lib`: 148 passed, 2 ignored. `cargo test --workspace --no-run`: passes. User stopped workspace runtime at `dflash_golden`; do not rerun it.
- No model process run. Latest `scripts/gpuq status` before closing task: 1.8 GiB unused, 2005 MiB swap, below the 14 GiB requirement. Queue correction has no measured decode gain; T4c remains pending.
- Ownership review caught a potential retain cycle in the first draft (`ResidencySet` owning its queue while `MTLCommandQueue` retains registered sets). Replaced it before acceptance with `ResidencyRegistration { set, queue }`, whose Drop removes the registration first; the set itself does not own the queue. Focused, library, and workspace compile checks below are from the final guard design.

## 2026-10-15 — user chat result and documentation-only amendment

- User supplied a six-turn automatic interactive chat transcript for `Gxma-repacked`: 390 generated tokens / 27.3 s, reported 14.29 tok/s; longest turn 272 tokens at 14.29 tok/s. Recorded in `results.md`. No paired baseline exists; no speedup claim is supported and 22 tok/s is unmet.
- User explicitly requested no code changes, only a spec amendment. Updated spec/plan/tasks/results to distinguish existing paths from the residency repair and to require real chat acceptance. No tests or model runs are part of this amendment.
- Previous full workspace run was stopped at `dflash_golden` at the user's request; do not resume that unrelated suite for this spec. The subsequent `fused_bit_exact` run was interrupted with exit 130 after two progress dots; it is not a completed test result.
- Release build `cargo build --release -p kaplumba-cli` succeeded before this amendment. The initial `-p kaplumba` invocation failed because that is the binary name, not the package name. Default model directory in older instructions does not exist here; current checkpoint is `~/.kaplumba/models/Gxma-repacked`.
- No agent model benchmark was run. Latest pre-amendment GPU status showed 11 GiB unused and 2633 MiB swap; earlier temporary 15 GiB headroom did not persist through the release build. The user-provided transcript is separately attributed evidence, not an agent-controlled benchmark.

## 2026-10-15 — D1

- User explicitly requested a spec for the five reviewed options. Earlier certified-skipping proposal was rejected; no implementation was authorized or performed here.
- Source evidence: `spec/alu-decode-tgs-audit/findings.md` final T3/T4 section records existing scalar QKV extraction and synthetic ~4.2–4.8% gains, with end-to-end acceptance outstanding. Do not present this as new code to write or established application speedup.
- `crates/engine/src/generate.rs:992` selects device sampling; `:1021` defines pipelining eligibility. Existing diagnostics and `KAPLUMBA_NO_PIPELINE` can disable it. Audit current chat routing before recommending GPU sampling work.
- `crates/kernels/src/encoder.rs:228` sets deferred rolling to 350. Larger batching is already implemented; remaining benefit needs a timeline.
- `spec/chat-16k-stall/implementation_notes.md:319` onward records multi-turn recovery to ~12.5–13.6 tok/s. Residency is an audit/conditional fix, not a guaranteed fresh improvement.
- `spec/decode-repetition-regression/tasks.md` records full-vocabulary restoration and remaining correctness/benchmark work. Prior reduced-vocabulary throughput cannot be used as a quality-preserving baseline.
- Apple primary guidance: https://developer.apple.com/videos/play/tech-talks/10580/ and https://developer.apple.com/documentation/xcode/finding-your-metal-apps-gpu-occupancy explain register/resource pressure and occupancy. They motivate profiling; they do not predict gains on our kernels.
- All measurements cited above are historical repository evidence, not experiments performed in this task. No runtime test coverage is claimed. Specification review checks scope, mappings, conditional gates and whitespace.
- User then requested implementation and full testing. Scope amended before code work: T0–T6 active; full model checks wait until `scripts/gpuq status` reports sufficient memory.
- At start of implementation (`ea2d6b4`), `scripts/gpuq status` reported 1.5 GiB top-unused, 1000 MiB swap, no GPU owner (a stale lock was identified). Do not load model at this state; AGENTS.md requires ~14 GiB available.
- Static inspection confirms scalar QKV extraction is already the selected body in both `linear_gemv_ishizuki_k3_fused2_sk2` and `fused3_sk2`; GPU sampling and pipelining exist in `generate.rs`; deferred dispatch rolling is already 350. Implementation must validate or close these paths with evidence, not duplicate them.

## T2b — indexed quad gate/up weight loading

- Changed only `linear_gemv_ishizuki_k3_fused2_2col` in `crates/kernels/src/linear_repacked.metal`: each 4-lane group loads the packed-word ring through the precomputed lane word and indexed `quad_shuffle`; EXL3 unpack, floating-point operations, and reduction sequence remain unchanged. Runtime selector was already the production MLP path; the build was not forced to another route.
- Added `crates/engine/tests/fused_mlp_quad_words.rs`. It invokes public `encode_gemv_fused2_mlp`, compares both raw FP32 projection outputs bitwise against a runtime-compiled reconstruction of the pre-change kernel, with distinct input vectors at K=16/256/592. A target-neighbor mutation failed at the raw-output assertion; after restoring it, the test passed. `cargo test -p kaplumba-engine --test fused_mlp_quad_words -- --nocapture` passed 1/1; `cargo test -p kaplumba-engine --test fused_bit_exact -- --nocapture` passed 4/4. `rustfmt --check` on the new test and `git diff --check` passed. The repository-wide cargo fmt check is known to fail on pre-existing formatting drift and was not used.
- A/B: saved pre-change release executable SHA-256 `df5da2f1d0d157caf1b6d0855a2db8d6c35ffcfbaf567d15b9b81a62b6b26fe9`; candidate executable SHA-256 is in `evidence/indexed-quad-runs/sha256.txt`. Ran A1/B1…A5/B5 with the frozen `--chat` fixture, seed 7, 1/64/0.95 sampler settings, and 256-token caps; `scripts/gpuq status` preceded each model run and all were launched through `scripts/gpuq try --`. All generated 768 tokens and 93 prefill tokens. Visible response text matched pairwise. Baseline rates 14.24, 14.37, 14.34, 14.21, 14.36; candidate 14.58, 14.59, 14.50, 14.49, 14.55 tok/s. Medians 14.34 vs 14.55 (+1.46%); paired gains +1.12–2.39%, all five candidate wins. See per-run output and time records under `evidence/indexed-quad-runs/`.
- Runs were explicitly authorized despite 1.0–1.7 GiB top-unused. All model page-lock summaries reported all eligible bytes locked; system swap went from 1773 MiB before to 1765 MiB after. Low headroom and the 858-token final context constrain the measurement; it does not prove long-context scaling or reach 22 tok/s. Do not claim token-ID traces: the evidence is identical rendered output plus bitwise projection parity.
- Release build command: `cargo build --release -p kaplumba-cli`. Do not run `dflash_golden`; unrelated suite remains excluded by user instruction.

## T4a/T4b — queue residency registration

- `git show 27b435d` confirms removal of `ResidencySet::attach_to_queue`; it also left `test_residency_set.rs` calling that API. Production `WeightArena::create_residency_set_with` requested residency but did not add the set to the queue.
- Restored method and production call; attachment failure now returns a `WeightError::Metal(ResidencySetUnavailable(...))` rather than silently claiming success. Test now exercises production arena builder with one 4096-byte allocation.
- Focused integration: clean 1/1 passed. Sabotage `return false` made test fail with the expected attachment error; restored implementation then passed clean 1/1.
- `cargo test -p kaplumba-engine --lib`: 148 passed, 2 ignored, after code change. `cargo test --workspace --no-run`: passed before production call; focused test recompiled code with production call afterward. Full workspace runtime and model A/B remain pending.
- Initial `cargo test --workspace` reached `attention_decode_flash_matches_split` and failed because the test still asserted 4096 after commit `4b6fd29` changed the measured default to 512. Source comment also still described 4096/oMLX. Updated comment and threshold test to 512 plus the 511/512 boundary. Focused target passes 3/3 including full-shape parity. Sabotage changed default to 4096 and failed with `left: 4096 right: 512`; reverted and reran clean. Full workspace suite needs rerun from start.
- GPU was idle but `scripts/gpuq status` showed only 1.5 GiB unused and 1000 MiB swap. Model timing deferred. No throughput or residency-speedup claim.
- Unrelated modified files in repetition-regression and prefill research were present at start. Stage only this spec folder.
