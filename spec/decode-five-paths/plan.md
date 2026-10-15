# Technical plan

## Architecture and data flow

Retain the existing flow: input/embedding → per-layer QKV → attention → gate/up/down → full-vocabulary head → sampler → next token. The five paths change weight extraction, scheduling, execution placement, memory residency, or command submission; they do not change model computation.

Pin a corrected baseline first. Build reference and candidate into controlled selectable routes where practical, avoiding checkout/rebuild races. Record the actual selected pipeline and shapes. Tests must exercise that selection, not a disconnected transcription. Profiling runs explain costs; unprofiled runs establish throughput.

## File/module touchpoints

| Path | Current role | Intended change if evidence supports it |
|---|---|---|
| `crates/kernels/src/linear_repacked.metal`, `linear.rs` | QKV extraction and pipeline selection | Validate existing scalar extraction; adjust selection only after acceptance |
| `crates/kernels/src/linear_repacked.metal`, `linear.metal` | Gate/up/down and fused finalization | Shorten temporary lifetimes or schedule independent loads/reconstruction while preserving accumulation order |
| `crates/engine/src/generate.rs`, `chat.rs`, `sampler.rs`, `model.rs` | Device sampling, pipelining, CPU fallback, token lifecycle | Remove demonstrated unintended fallback; preserve supported semantics and diagnostics |
| `crates/engine/src/weights.rs`, `metal.rs`, `gpu_cache.rs`, `kv_cache.rs` | Mapping, residency and memory ownership | Fix measured redundant residency/allocation or eviction causes |
| `crates/kernels/src/encoder.rs`, `crates/engine/src/model.rs` | Command-buffer rolling and dispatch | Reduce measured host/queue gaps while maintaining safe lifetimes |
| `crates/engine/tests/`, `crates/kernels` tests | Correctness and route coverage | Focused parity, mutation controls, lifecycle and regression checks |

No public API or checkpoint format changes. Experimental selectors are opt-in and documented; exact names and interfaces must be recorded before implementing each task. No persistent artifact beyond evidence is required.

## Workstream designs

1. **QKV:** Existing experimental scalar extraction has ~4.2–4.8% gains on affected synthetic shapes. First compare production library compilation and real checkpoint outputs; then end-to-end A/B. A small kernel win may disappear in total runtime.
2. **MLP:** T2b targets the experimentally validated indexed quad loader in active fused gate/up `linear_gemv_ishizuki_k3_fused2_2col`: each lane loads one packed word; `quad_shuffle` supplies the adjacent word. Preserve ring wrap, MCG decoding, accumulator and reduction order. Test real distinct gate/up inputs, K-tile wrap and tails, raw FP32 projections and activation outputs. Keep the reference unless exactness and production chat A/B both pass. Prior synthetic 4.688% kernel gain only qualifies it for testing; it is not an end-to-end forecast.
3. **Sampling:** Trace route eligibility for CLI and chat. Device sampling and pipelining already exist. If ordinary supported settings already use them, close this item as satisfied. Only extend eligibility after proving identical selection, RNG advancement and token lifecycle. Preserve correct CPU fallback for unsupported settings.
4. **Residency:** Separate first-touch costs from steady-state eviction. Audit actual duplicate buffers and live ownership across chat turns. Do not infer pressure from free-page counts or promise gains on an already resident model. Reproduce any proposed fix under controlled available-memory conditions. Initial audit found `ResidencySet::attach_to_queue` was removed by `27b435d` while `test_residency_set.rs` still calls it; restoring the API is a prerequisite to compiling the workspace and re-enables queue registration, but is not assumed to improve throughput.
5. **Submission:** Current source defines deferred sparse rolling as 100 dispatches per buffer (`encoder.rs::DEFERRED_SPARSE_DISPATCHES_PER_BUFFER`), overriding the general decode setting; the earlier 350 claim was stale. Profile before tuning further. GPU profiling forces synchronization and disables deferred sparse execution, so use separate uninstrumented chat baselines and bracket token timing/kernel attribution as described in `evidence/chat-profile.md`. Consider resource reuse or submission boundaries only if measurements show a gap attributable to them. Correctness gates include in-flight scratch reuse, callback re-entry, EOS, cancellation, and GPU errors.

## Sequencing and mapping

| Task | Dependency | Requirements |
|---|---|---|
| T0 baseline/fixtures | None | R1, R7–R9 |
| T1 QKV | T0 | R2, R7–R9 |
| T2a MLP attribution | T0 | R3, R8 |
| T2b one MLP candidate | T2a | R3, R7–R9 |
| T3a sampling audit | T0 | R4, R7 |
| T3b conditional sampling fix | T3a finding | R4, R7–R9 |
| T4a residency audit | T0 | R5, R9 |
| T4b restore residency queue attachment removed by `27b435d` | T4a finding | R5, R7–R9 |
| T4d inference-queue correction | T4b | R5, R7 |
| T4c residency impact measurement | T4d | R5, R8–R9 |
| T5a submission attribution | T0 | R6, R8 |
| T5b conditional submission fix | T5a finding | R6–R9 |
| T6 combined acceptance | All decisions | R1–R9 |

User authorized implementation and full testing on 2026-10-15. Implement one task at a time; split additional candidates into new checklist entries before coding. Every step is independently tested and committed with immediate notes/task updates. A model-dependent gate may be pending during low-memory periods; continue independent non-model checks and code work.

## Measurement and risks

### Residency audit correction — pending implementation

The previous T4b plan chose the wrong attachment site: `WeightArena::create_residency_set_with` attaches to `self.context.queue()`, while `TextModel::finish_construction` independently creates `forward_queue` with `device.new_command_queue()`. Chat submits through the latter. T4d is authorized and corrects this; standalone weight allocation requires its caller to name the queue.

Design registration as a separate owner of both the queue and set. Metal queues retain registered sets, so storing a strong queue reference inside the set would form a retain cycle. The registration guard unregisters in Drop before releasing either handle; submitted command-buffer lifetimes remain valid. Audit the existing `.ok()` calls in `finish_construction`: residency creation errors currently become `None`, so the earlier claim that an attachment error is reported to the user is not established. Keep unsupported residency as an optional fallback for compatibility, while emitting a clear diagnostic when creation fails.

Replace the allocation-count-only attachment test with a focused production-wiring test. It must distinguish loader and inference queues and observe which queue receives the actual attachment message; mutations omitting attachment or routing it to the loader queue must fail diagnostically. Test cleanup/repeated ownership and optional fallback behavior separately. The existing unconditional panic controlled by `KAPLUMBA_SABOTAGE_RESIDENCY_SET` is not evidence that the attachment is exercised. The prior `return false` mutation only demonstrated builder error handling, not successful queue registration.

Apple's [residency-set guidance](https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets) states that queue attachment applies to command buffers committed on that queue, and provides removal for disconnecting a set. `requestResidency` separately prepares allocations. These API semantics support the queue-wiring finding, not a performance forecast. Keep T4c and T6 pending until controlled chat A/B demonstrates the actual effect.

2026-10-15 user evidence changes the reporting baseline: ordinary interactive chat currently reports 14.29 tok/s across six turns. This is an observational reference, not a pinned A/B baseline. When performance testing resumes, reproduce the same chat entry point and checkpoint, freeze prompts and sampler seed/settings, and compare reference/candidate in alternating sessions with identical token budgets. Record per-turn throughput and session totals. A short-context observation cannot establish the 16k acceptance result. Exclude `dflash_golden` from this spec's validation; the user explicitly stopped that unrelated suite. The user later authorized T4d implementation/testing; full-model A/B remains blocked by low memory.

Use `scripts/gpuq status` before each model run, then `scripts/gpuq try -- <command>`. Exit 75 means work elsewhere and retry. Use an isolated `CARGO_TARGET_DIR` for a worktree; never run two model instances. Collect `/usr/bin/time -l` physical footprint and swap deltas. T0 records exact reproducible commands, binary/checkpoint hashes and hardware conditions.

Historical timings may include reduced vocabulary, different routes, memory pressure, or invalid probes. Do not reuse those as a new baseline. The recent full-vocabulary restoration is especially important. Device sampling, rolling and residency work may already be complete; do not invent a change to fill five slots. Reference fallback remains available for every rejected candidate.

Historical 16k traffic is ~14.239 GB/token. A full-read 22 tok/s path would require ~313 GB/s before overhead, above the stated 273 GB/s hardware peak. These five efficiency improvements do not establish a way around that budget. Re-audit actual traffic and achieved throughput; keep 22 as an explicit stretch rather than a forecast.
