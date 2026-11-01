# Technical plan

## Architecture and data flow

Run the frozen IQ3_S target and compatible DFlash in Splash. Prior completed target routes supply request-scoped early guesses while the draft executes. Once draft features and proposals actually exist, an optional trained model ranks cold layer/expert candidates for the target's scheduled verify rows. A bounded deadline-aware loader stages and publishes those weights. The real target router selects all computation; missed or invalid predictions take the exact existing demand path. Associate work with checkpoint, request, speculative prefix, cycle, target layer and buffer generation.

The first priority is IQ3_S loading and an asserted target-only reference. The historical IQ2_XS target-only oracle, screening traces and predictor checkpoint are not automatically valid for IQ3_S. IQ2_XS raw throughput, expert sizes, candidate-hit assumptions and 43 tok/s projection are not IQ3_S measurements.

On 2026-11-01 the user authorized parallel GPT Luna implementation agents with separate worktrees; consult `agy` on a dead end. The handover's T2 completion claim requires independent audit: `evidence/t2-exactness-proof.md` itself records raw-logit differences for Fixed3 and All at position 62, despite matching greedy argmax and output IDs on its one 128-token case. That observation alone neither proves a sampled-distribution difference nor full exactness. The specified sampled, rollback and asserted pre-state gates must be demonstrated before T2 is complete. The clean `ac9305b` production build initially failed due to omitted source dependencies; T1.6a now restores the clean production target and passes a full build in an isolated Splash worktree. The row-oracle instrumentation still depends on uncommitted overlay code and remains T1.6b. Do not stage unrelated user work or treat production-target buildability as proof that the oracle builds. Independent offline measurement and replay tooling may proceed without claiming correctness or throughput gates have passed.

`research-ideas.md` records twenty falsifiable ideas. Rank them by a measured IQ3_S critical path and reject weak candidates cheaply; do not assume each needs implementation.

## Touchpoints

- `~/Downloads/`: verified IQ3_S split shards; second shard may be a verified hard link or equivalent alias to the existing identical content. Keep large weights outside the repository.
- Splash `runtime/model/Runtime.cpp`, `RuntimeInstrumentation.hpp`, target loader and `dev/tests/engine/model_runtime_oracle_test.mm`: validate checkpoint/draft identity, establish IQ3_S target-only parity and capture causally available data. Respect existing dirty user work.
- Splash `runtime/model/ExpertPredictor.*`, `ExpertStore.*`, candidate tooling and selector/draft feature capture: train/evaluate and integrate only proven prediction or history changes. Existing one-block predictor is a baseline, not a multi-layer predictor.
- Splash `runtime/ops/MoE.*`, Metal kernels and expert loading: profile and improve the measured critical path, preserve exact expert outputs and cache-buffer ownership. Read repository references before any kernel work.
- `spec/splash-iq3-expert-prefetch-50tps/evidence/`: immutable identities, experiments, falsification results and benchmark receipts; no model weights in the repository.

## Sequence and dependencies

1. Verify both shard hashes and compatible loading/layout; complete T0 before model execution.
2. Establish guarded IQ3_S reference, timing, correctness and attribution (T1-T3) with `--kv-format int8 --state-format fp32`. On 2026-11-01 the user explicitly lifted the no-KV-quantization restriction for this spec; exactness is relative to the target-only INT8 path, and BF16 comparisons are diagnostic only. T1.5 BF16 warmups remain historical loadability evidence, not the target configuration. T1.6a and T1.6b establish clean production-target and oracle buildability from committed source. T3a reconciles token/cycle traces and T3b provides selected-device system-wide physical SSD read bytes (including background I/O). T3c captures streaming usage and event-arrival timing; T3c.1 brackets counter-read timing/lag; T3c.2 counts both reasoning and visible content channels; T3c.3 provides an otherwise identical no-counter observer control. No physical snapshot is atomic with an SSE event, and all counters remain system-wide/background-inclusive. T3d must interleave counter-instrumented and uninstrumented requests to measure observer overhead, use uninstrumented SSE timing for throughput, and retain instrumented reads as separately scoped diagnostics. T3c must use a fake local HTTP fixture and fail-first checks; T3d is the first serialized model-backed baseline and is diagnostic until T2 passes. Independently inspect the previous row-oracle pre-state and verify its asserted coverage. Record before/after sabotage failures for claims. Retain the prior deterministic sampler boundary cases; preregister fixed synthetic probability distributions, sample counts, seeds, statistical thresholds and multiple-comparison handling before sampling. State which results cover injected sampler values and which exercise real Runtime probability wiring.
T1.5b's `--warmup-eos-only` runs use the committed-source `model-runtime-oracle` harness; they establish guarded load/warmup memory behavior, not production chat performance. The first chat baseline uses the production `serve-native` path in T3d. Because two 5,500M BF16 warmups caused repeatable host-wide swap growth, T1.5c adds a controlled expert-memory ladder above the 5,340 MiB store floor (5,350M, 5,400M, 5,450M, 5,500M). This sizing diagnostic changes only cache capacity, not model or KV quality; it does not establish hit rate or throughput. Keep runs serialized, guard enabled, and report every setting and swap delta.
3. Collect causal target/DFlash training data, split by prompt/conversation and evaluate history and DFlash predictor offline under the same byte/cache budgets (T4-T5). Validate joining selector-hidden, route and decode records by request/cycle/lane/position before treating features and target labels as paired; keep unknown availability timestamps unknown and never infer causality from post-command serialization alone. Rank a deduplicated per-layer union over actually executed rows, and compare deadline-aware, confidence-gated cold candidates to no-predictor baselines. A replay may use future routes only for labels or explicitly marked hindsight upper bounds.
4. Implement one bounded, separately testable improvement at a time (T6), only after amending this plan and splitting the task. Use demand fallback and leases; measure GPU/reader completion and cancellation. Observe exact outputs before performance testing.
5. Interleave fresh IQ3_S baseline/treatment and optimize observed bottlenecks, including physical verification shape and acceptance where justified (T7). Continue until acceptance is met or report a concrete blocker without weakening the target.
6. Prove R8/R9 with the prescribed native end-to-end workload and document all receipts (T8).

## Risks and fallbacks

- The 28.8 GB ngram shard has the same published SHA-256 in IQ2_XS and IQ3_S, but the local copy must match before reuse; use a separate expected IQ3_S filename without modifying it. The 54.8 GB first shard is IQ3_S-specific.
- IQ3_S may have different expert sizes, compute kernels, draft acceptance and cache behavior. Inspect actual GGUF metadata and remeasure; don't extrapolate IQ2_XS numbers.
- Predictor accuracy may be too low, late, expensive, or increase cold physical traffic. Retain predictor-off exact demand fallback and benchmark history and DFlash ablations.
- Cache and staging cannot be reused while a reader or GPU consumer holds them. Explicitly test failure, short-circuit, cancellation, overlapping generations and request isolation.
- Lossless same-checkpoint correctness may require a common expert computation path across tile shapes; compare real target probabilities, not only greedy argmax.
- A perfect cache-ready rate does not prove low storage traffic or 50 tok/s; measure physical bytes, cycles and GPU cost independently.
- Predictor training and trace capture must not compete with benchmark model execution. Trace data can be large; account for available disk and keep sensitive/local model artifacts outside the repository. Check DFlash feature row identity and actual availability before assuming a causal feature exists.
- Possible independent experiments, never assumed wins: persistent versus transient expert-cache classes; adapt the speculative byte budget to prediction confidence and remaining I/O time; coalesce expert reads only when reduced overhead exceeds overread; compare CPU/shared-buffer reads with supported GPU-visible I/O where available. Instrument copies, real device traffic, latency tails, memory pressure and target exactness in each A/B.

## Requirement-to-task mapping

| Requirements | Tasks |
|---|---|
| R1 | T0, T1 |
| R2 | T1, T3, T7 |
| R3 | T2, T6, T8 |
| R4 | T4 |
| R5 | T5, T6 |
| R6 | T6 |
| R7 | T3, T7 |
| R8 | T7, T8 |
| R9 | T1-T8 |

Current child-task detail: T1.6a and T1.6b cover the committed production-build and oracle-compile closures, respectively. T3a covers trace/token accounting, T3b covers selected-device system-wide physical reads, T3c captures OpenAI-compatible chat usage/event timings, T3c.1 bounds counter-snapshot boundary uncertainty, T3c.2 includes hidden reasoning-channel output, T3c.3 is the no-counter control, and T3d runs a serialized baseline. T4a covers selector/route identity joins. Tooling tasks do not establish baseline speed or acceptance.

T2.4 is split into aligned oracle pre-state/committed-row assertions (T2.4a), actual DFlash proposal-probability wiring with exact synthetic distribution tests and direct q-subtraction sabotage (T2.4b), and model-backed IQ3_S processed-probability/sampled/rollback validation (T2.4c). T2.4a may compare raw logits only after proving the committed row's semantic pre-state; it must report per-component mismatch reasons without weakening that gate. The prefill KV drilldown confirmed that runtime lane page tables match supplied tables, and keys/scales match 100% across all positions and layers. Page 0 (positions 0–31) matched 100% on values, while Page 1 (positions 32–55) showed 288 value mismatches starting at position 32, layer 0. This isolates the divergence to physical Page 1 dirty decode residuals from the preceding serial run caused by missing `PageStorage` clearing in `runRowOracle`. Clearing page storage (`pages.clearPages`) between runs isolates the test without weakening comparison semantics. Later metadata/cell/tape mismatches are row-zero cycle-boundary observations: target-only and speculative commits intentionally advance draft metadata differently, and multirow retention changes GDN tape boundaries, but these differences do not by themselves prove target-logit divergence. Preserve fail-closed equality while diagnosing the causal paths. Sampled target probabilities belong to T2.4c. The model-backed tasks depend on clean oracle buildability and remain serialized with all other model loads.
