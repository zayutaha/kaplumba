# Implementation notes

2026-11-03: Splash checkout /private/tmp/splash-s2-integrated, branch experiment/s2-integrated. Target /Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf and matching 00002; draft /Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf. Header inspection using install.gguf.Metadata shows block 48, Q8_0 experts and projections, plus nextn.eh_proj, enorm, hnorm and hc_head tensors. Splash currently loads only 48 target blocks and assumes DFlash throughout draft state and runtime. No model run or speed claim yet.

2026-11-03: Started T1 in /private/tmp/splash-s2-integrated: added planQwen4MtpImage to plan the standalone block, stem and head using existing GGUF image builder. `make -j8 all` succeeds. A temporary C++ probe against the downloaded Q8 file with streaming enabled reports image bytes 102,498,304 and residentBytes 2,776,416,256. The first probe exposed that the standalone MTP metadata omits PLE fields; the planner now validates relevant MTP geometry independently. The image planner is not yet connected to loading or execution, and no full test or throughput claim is made. T1 remains open.

T1 continuation: added `loadQwen4MtpWeights` in Splash Qwen4Exp.cpp to allocate/read the planned attention, router/experts, stem and head; source ownership persists for image restore and expert streaming. The actual Q8 checkpoint loaded successfully in an isolated resident-weight probe using `build/splash.metallib`; no target model was loaded. `make -j8 all`, `build/engine-tests/gguf-file`, and `build/engine-tests/gguf-planner build/splash.metallib` passed. Existing tests do not cover the new path. The streamed loader, mismatch handling, source identity, execution and memory accounting remain unverified; T1 remains open. Reference for stem: `.worktrees/qwen38/crates/engine/src/qwen38/mtp.rs` normalizes all target streams then projects each stream with hidden half of the input matrix and adds projected token embedding; capture must retain pre-head streams.

T1 continuation: the standalone Q8 MTP expert-store probe with 3 GiB was rejected: minimum 4170 MiB because a one-block layout requires all its experts plus staging and tables. Resident image is 2,776,416,256 bytes and loaded in the prior probe; resident is currently the lower-memory path. Added MTP metadata checks for attention dimensions, RoPE, indexer, MoE dimensions and RMS epsilon; real checkpoint planner still succeeds, and a temporary probe changing attention head dimension is rejected with `MTP metadata mismatch: attention.head_count`. This does not establish test coverage of the loader. Read reference source `/private/tmp/kaplumba-llama-qwen4exp-mtp/src/models/qwen4exp.cpp:575`: MTP normalizes each target residual stream independently, concatenates the normalized token embedding to each, and applies eh_proj; it needs the four pre-head target residual streams, not DFlash's captured stream mean. The runtime therefore needs an additional full-stream capture and MTP-owned attention state before execution can work. No throughput run.

T2 partial: added `addQwen4MtpStem` and scratch bindings in Splash Qwen4Exp, using existing RMS, hyper-stream norm, row-copy and fp32 decode projection operators. A first live checkpoint GPU probe exposed that fp32 projection does not support prefill plans (`an fp32 destination takes a plain decode projection`); changed it to a decode plan and require padded buffers. Rebuilt with `make -j8 all`. With Metal shader validation, isolated probes on the real Q8 weights completed for zero inputs (all zero outputs) and nonzero inputs (each concatenated embedding/stream segment matches its normalized source and output is finite/nonzero). These are smoke probes, not a CPU-reference or mutation-qualified correctness proof; padded concatenation rows must be initialized by the caller. Full target stream capture, independent numerical check, attention/MoE state, and runtime integration remain open; no model decode or speed result.

T2 partial capture: added optional `mtpTargetStreams` buffers to target prefill/verify and copy all final Qwen4 fp32 residual streams before the final head mix. Added an fp32 bit-preserving row-copy operation and kernel alongside existing bf16 row copy. `make -j8 all` passed. A standalone Metal validation probe copied strided fp32 bit patterns including NaN encodings, checked destination guards and rejected an invalid region; passed. This probe verifies the copy in isolation, not that a live target correctly supplies all captures. Buffers remain unallocated and unused by Runtime until MTP integration; target decode and speed untested. Existing implementation of MTP stem requires padded rows initialized by caller, full-stream capture includes every row, and independent reference and rejection/rollback validation remain required.

T2 continuation: independently decoded 6 columns per stream of the actual Q8_0 eh_proj against the GPU stem probe's bf16 concat input. Maximum absolute error 1.90e-7 over 24 sampled values; this is a sampled projection check, not full stem coverage. Added `Qwen4ExpTarget::addMtpVerify` as a preliminary prediction block graph: copy stem streams, MTP hyper mix, QSA attention, MoE, final hyper mix and shared target logits, using caller-provided separate KV/index/auxiliary state. `make -j8 all` passes. This method has not run: state allocation, QSA pending/index ownership, prompt initialization, speculative rollback, scheduling, and numerical equivalence remain unverified; do not treat the graph as a working draft. MTP-specific allocation and lifecycle integration still needed before any live run.

T2/T3 partial: MTP verify now validates and accepts a separate one-attention-layer PageStorage rather than requiring the target's twelve layers; MTP pending index keys have an independent commit method using the retained row counts. Active spilled MTP KV is explicitly rejected pending implementation. Added helpers for the one-layer KV layout and one pending-index auxiliary cell (the latter preserves Qwen4Steps' PLE offset); a small geometry probe reports 35,328 bytes/page and 185,088 bytes/auxiliary cell in the default layout. `make -j8 all` passes. Existing `MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib` passes including QSA rejected-row rollback, but does not exercise new MTP methods. Runtime does not yet allocate or connect this state, and prefix-cache reuse must not claim MTP state is initialized until it has actually been built.

2026-11-03 test pass: corrected `QwenTarget::verifyStep` to size the attention plan from the supplied PageStorage layout when the MTP path requests a single layer, and carried that layout into verify-attention execution. `make -j8 all` passed. Ran `MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib` (pass), `build/engine-tests/gguf-file` (pass), and `make -j8 test-engine` (CPU suite passed; Metal suite failed in `runtime-resources` during synthetic decode warmup: system guard reported 0 MiB reclaimable against its 2 GiB reserve, with a 23,000 MiB recommended working set). Re-running `runtime-resources` alone with and without `MTL_SHADER_VALIDATION=1` reproduced the same allocation refusal. The remaining Metal tests were then run serially with shader validation: KV page tier, model loading, Qwen state, Q8 page storage/attention/prefill, GDN, DFlash batch control, draft attention/selector, target sampling, vision, Metal backend and handoff all passed. The long GGUF projection and MoE format oracles also passed, as did the 512-expert MoE variant. This validates existing paths and isolated MTP helpers, not `addMtpVerify` or a working end-to-end MTP decode. Real checkpoint probes: planner `planned bytes=102498304 resident=2776416256`; `loadQwen4MtpWeights` loaded the downloaded Q8 MTP head; stem/concat and FP32 row-copy probes passed; metadata mismatch was rejected; default MTP layout probe reported 35,328 bytes/page and 185,088 auxiliary bytes. Still no target+MTP runtime load, request-state integration, greedy identity run, or throughput measurement. T2/T3/T4/T5 remain open; measured rate is not established.

Standalone MTP-only load measured with `/usr/bin/time -l`: 2,951,988,958 bytes peak physical footprint (2.75 GiB), 108,724,224 bytes max RSS, zero swap; 1.09 s wall. This is not the combined target+MTP footprint and does not prove the 18 GiB combined limit.

Memory feasibility probe (metadata/image planning only; no GPU load): the IQ3_S target with both `streamExperts` and `streamTable` plans 3,960,553,472 loaded image bytes, plus 84,366,131,200 bytes of routed experts if every expert image were resident. The latter is not the runtime allocation when experts stream; it is the source's complete expert size. This makes the combined target+MTP footprint plausibly below the limit with bounded expert caches, but a live combined footprint measurement is still required.

Added `checkMtpStateGeometry` to `dev/tests/engine/model_execution_plan_test.cpp`; it checks the separate one-attention-layer layout under Int8 and BF16 KV formats, target-compatible head/index dimensions, page-byte ratio and QSA auxiliary offset. `make build/engine-tests/model-execution-plans` and the test binary pass. This closes only the pure layout helper; no MTP graph or runtime lifecycle coverage.

2026-11-03 continuation: the current Splash worktree builds cleanly with `make -j8 all`. `build/engine-tests/model-execution-plans` passes (three paired geometries); `MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib` passes all existing Qwen4 kernel checks. These do not call the new MTP prefill/verify graph. Runtime integration remains blocked at architecture level: `LoadedModel` currently owns only `target` plus a `DFlashDraftWeights draft`, and `Runtime::Impl` unconditionally constructs `DFlashDraft`; the state layout, decode arenas, `Runtime.cpp` prefill/verify/commit transaction, and config/descriptor paths all assume DFlash. MTP needs its own loaded-weight ownership and one-layer KV/auxiliary state wired through prompt prefill, proposal, target verification and rollback. No request path or target+MTP live model run has yet been changed; no throughput claim.

2026-11-04: `make -j8 test-engine` rebuilt and ran the native suite. CPU engine, planner/cache, protocol, GGUF, projection and MoE oracles passed; the default, 512-expert Qwen3.8-shaped and sigmoid GGUF MoE oracles passed, as did hybrid IQ3_S/Q2_0 and expert-store checks. Qwen4 kernel tests passed with shader validation, including existing QSA rollback. The suite exited 2 at `runtime-resources`: its synthetic `decode_warmup` was refused by the startup host-memory guard (0 MiB reclaimable, 2048 MiB protected; normal pressure; minimum requirement 1,658,151,952 bytes, calculated deficit 0). Re-running `MTL_SHADER_VALIDATION=1 build/engine-tests/runtime-resources build/splash.metallib` alone reproduced the same refusal. This is an environment/resource-guard test failure, not a reported MTP failure; the suite did not execute any MTP runtime path. No target model was loaded. Current environment reported 24 GiB physical memory; no benchmark or speed result.

2026-11-04 reference-driver audit: read `/private/tmp/kaplumba-llama-qwen4exp-mtp/common/speculative.cpp` `common_speculative_impl_draft_mtp` (constructor around 1367, `process()` around 1460, `draft()` around 1590, `accept()` around 1750) together with `src/models/qwen4exp.cpp:523-693`. The driver contract is now clear: the target exports wide `h_nextn` residual streams per row; the MTP context hook shifts those hidden rows one position right and seeds the first row from a per-request pending hidden; it runs the MTP block over target tokens to keep the MTP layer's own KV synchronized. Drafting then starts from the last accepted anchor token plus pending wide hidden, repeatedly executes the single MTP layer, samples its logits, and feeds each sampled token with that step's exported `h_nextn` back as the next input. Target verification later supplies per-row target `h_nextn`; accept selects the row at `min(accepted, rows-1)` as the next pending hidden. The earlier `addMtpVerify`/`addMtpPrefill` methods only encode individual MTP layer passes over precomputed stem streams; they do not implement this lifecycle, candidate loop, shifted target hook, or acceptance synchronization. Runtime must carry wide hidden state and the independent MTP attention KV per request, rebuild/rollback its KV at the committed prefix, and provide one MTP proposal batch before target verify. This is required before performance work; no native MTP runtime or speed claim yet.

2026-11-04 runtime-building-block change: extended the preliminary `Qwen4ExpTarget::addMtpVerify` graph to copy the MTP block's wide residual streams after the FFN combine, before the MTP head mix collapses them, into caller-owned `nextHiddenStreams`. This is the feedback hidden required by the reference MTP drafting loop. It validates output capacity against rows × stream width. `make -j8 all` passes; `make -j8 build/engine-tests/model-execution-plans build/engine-tests/qwen4-kernels`, the plan test, and the shader-validated Qwen4 kernel test all pass. They do not invoke `addMtpVerify`; no MTP graph execution, runtime integration, target+MTP model load, or speed measurement has occurred. Work remains uncommitted and no task is marked done.

2026-11-04 MTP admission accounting: added `RuntimeResourcesConfig::mtpModelPath`; the pre-load streamed-memory planner now validates/plans the standalone GGUF and includes its resident bytes before model allocation. The post-load model footprint, memory plan/status JSON, actual memory report and memory audit include the MTP category. First real-file comparison found a 2,048-byte underestimate: the image plan omits the resident expert slot table. `planQwen4MtpResidentBytes` now adds `residentExpertSlotsBytes(512)`. Against the downloaded Q8 MTP, the preflight plan and measured Metal allocation both equal 2,776,418,304 bytes. Isolated MTP-only load completed in 1.04 s; peak physical footprint 2,953,151,304 bytes, max RSS 109,772,800, swap 0. This remains MTP-only, not combined target+MTP. Added a planner test charging/reporter for MTP memory. `make -j8 all`, `build/engine-tests/engine-memory-plan`, full `make -j8 test-engine-cpu`, `build/engine-tests/model-execution-plans`, and shader-validated `build/engine-tests/qwen4-kernels build/splash.metallib` pass. The CPU suite first caught the status golden's new field; updated golden order/format and reran the suite successfully. No MTP proposals are connected to Runtime; no target assembly is currently installed (only raw IQ3_S shards and the downloaded MTP), so decode correctness and 25 tok/s remain untested. T1 remains open pending persistent GGUF validation/loading tests and request runtime connection.

2026-11-04 continuation: resumed the complete `make -j8 test-engine-metal` suite. The slow `gguf-moe-sigmoid` oracle completed and passed; expert-store, shader-validated Qwen4 kernels (including existing QSA rollback), paged-attention plan, attention variants, and linear plan all passed. The suite again exited at `runtime-resources` before later Metal tests: its synthetic `decode_warmup` hit the startup guard with 0 MiB reclaimable vs 2048 MiB protected, normal pressure, and a 0-byte computed deficit (minimum required 1,658,151,952 B; hard budget 23,043,506,176 B). This is the known environment/resource-guard test incompatibility, not an MTP execution result. The test process exited; no model was loaded. `git diff --check` passed. MTP integration is still absent from `Runtime.cpp`; `ModelFactory` currently loads MTP in addition to DFlash when `mtpModelPath` is set, so this option must not be treated as functional and weight ownership must become mutually selected before a valid target+MTP run.

2026-11-04 full Metal continuation after `runtime-resources` refused startup: manually ran the remaining `test-engine-metal` commands serially with `MTL_SHADER_VALIDATION=1`. KV page tier, model loading, Qwen state storage, Q8 paged KV, Q8 page storage, Q8 flash attention (including sparse histories through 131072 tokens), Q8 chunked prefill, GDN prefill/decode, DFlash batch control, draft attention/selector, target sampling, vision/vision attention, Metal backend and handoff all passed. Combined `make test-engine-metal` remains red solely at the reproducible `runtime-resources` startup guard described above; the full ordered command set was covered by that run plus the manual continuation. This still does not test MTP because no Runtime MTP proposal path exists.

T1.1 complete — commit `8c4c3b6` (`test(spec/splash-qfn-mtp-25tps): cover T1.1 GGUF refusals`). Added fixture-backed MTP image-planner cases for wrong appended block count, prediction-layer count other than one, missing prediction-block/QSA/input tensors, bad hyper norm shape, and unsupported Q8_1 MTP input projection. `make -j8 build/engine-tests/gguf-planner && build/engine-tests/gguf-planner` passed. Negative control: temporarily bypassed the `nextn_predict_layers == 1` guard in `GgufImage.cpp`, rebuilt, and confirmed the new test failed specifically at “MTP planner rejects more than one prediction layer”; restored the guard, rebuilt, and reran the planner suite successfully. `git diff --check` passed. These cases prove the planner refusals only; they do not prove successful full MTP image planning/loading or tokenizer equality. T1.2 onward remains open.
# 2026-11-04 — T1 validation continuation

- Commit `0b729c1` records the GGUF tokenizer identity validation and MTP stem test (T1.2/T2.1). The new Metal stem test uses the real 5120-wide, four-stream shape and sparse BF16 projection weights, then checks normalized embedding and each per-stream normalized output against independent CPU RMS math. `MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib` passed. Negative control changed the stream destination offset to the embedding offset; the test failed for all four streams with a diagnosable expected/got message. Restored code passed. The test verifies one selected feature per stream, not every hidden coordinate.

- `make -j8 all` passed in `/private/tmp/splash-s2-integrated`.
- `make -j8 test-engine-cpu` passed in full after GGUF tokenizer fingerprinting changes.
- Re-ran `make -j8 all` and the complete `make -j8 test-engine-cpu` after commits `0b729c1` and `fbbf058`; both passed. Shader-validated `qwen4-kernels` passed including the new MTP stem test.
- Re-ran focused tests with `MTL_SHADER_VALIDATION=1`: `gguf-file`, `gguf-planner`, `model-execution-plans`, `engine-memory-plan`, and `weight-source` all passed. The planner's negative control bypassing tokenizer comparison failed at the tokenizer mismatch case; restored implementation passes.
- The full `make -j8 test-engine-metal` target previously stopped at `runtime-resources`: its synthetic `decode_warmup` fixture was rejected by the host startup-memory guard (0 MiB reclaimable with 2048 MiB protected). All later Metal test commands were run individually and passed with shader validation enabled. This remains a suite harness failure; no model GPU process was started in this continuation.
- Actual downloaded target IQ3_S and standalone MTP Q8_0 tokenizer fingerprints match after normalizing equivalent omitted tokenizer defaults (`add_bos/eos=false`; NFC derived from `qwen35`). MTP-only load allocated 2,776,418,304 bytes and matched the offline estimate including expert slot metadata. This did not load target weights and is not a combined footprint or decode benchmark.
- Runtime remains DFlash-only: `Runtime::Impl` owns a `DFlashDraft`, and `encodeDraftBatchGraph`, prompt prefill/rebuild, commit and `QwenState` all assume DFlash rings/windows. `ModelFactory` currently loads MTP in addition to DFlash. Therefore native MTP request execution is not working yet, and no claim about 25 tok/s is supported. T2/T3/T4 runtime integration is outstanding.
- Memory-plan negative control: temporarily removed `mtpWeightsBytes` from `ModelMemoryProfile::fixedRuntimeBytes`; `build/engine-tests/engine-memory-plan` failed with `MTP weights were not charged as fixed resident memory`. Restored it, rebuilt and passed. T1 task commits are `8c4c3b6` (planner refusals), `0b729c1` (tokenizer/loader identity and stem test), and `fbbf058` (MTP memory admission/reporting).
- T2.2 capture: added `Qwen4ExpTarget::addMtpTargetStreamsCapture` and routed final target stream exports in prefill and verify through it. The shader-validated test copies adversarial rows from a nonzero source row/column with padded strides into a nonzero destination row/column, verifies fp32 values and all untouched sentinels. Temporarily changed the production helper to `RowCopy::add` (BF16); the test failed at `MTP target capture: fp32 residual rows honor padded strides and offsets`. Restored `addF32`; `qwen4-kernels` and `model-execution-plans` pass, and `make -j8 all` passes. Commit `7fc2189` includes the fp32 row-copy Metal kernel and the target-side one-layer KV layout plumbing required by MTP. This validates capture transfer and layout selection, not the full target forward graph.
# T3.1a in progress (2026-11-04)

Added MTP state-layout extension: one independent MTP QSA pending-key auxiliary
region plus the carried four-stream fp32 hidden row are appended to each target
state cell. `LoadedModel::stateLayout` includes the extension when MTP weights
are loaded; startup preflight adds the same bytes from the target descriptor
before sizing cached-state slots and lane memory. `QwenStateStorage` exposes
current/next views into each parity cell, so existing whole-cell RAM/disk
snapshot restore preserves these payloads. Geometry and storage tests pass.
Independent MTP KV pages remain separate T3.1b work. No target+MTP model run or
throughput result is implied. Negative control: deliberately mapped the hidden
view to the auxiliary offset; `qwen-state-storage` failed with “MTP views have
wrong sizes or overlap”. Restored the offset; `model-execution-plans` and
shader-validated `qwen-state-storage` pass. Code commit `922ac63`.

T3.1b in progress: added `QwenMtpKvState`, a request-owned page list using the
existing `KvPool` and an independent one-layer indexed `PageStorage`. It grows
pages by token capacity, keeps allocated capacity when accepted tokens roll
back, emits its own KV and index tables, rejects capacity beyond its store,
and releases all references on lane teardown. Focused test passes. This is not
yet wired to `RuntimeResources`/`Runtime`, so it does not yet affect model
execution or memory planning. The rollback negative control and commit remain.

T3.1b committed as `996bad7`. `qwen-state-storage` passes with shader
validation. It verifies 33 tokens allocate two 32-token pages, rollback from
33 to 32 retains both pages, growth to 65 adds one page, over-capacity and
uint64 overflow refuse without changing ownership, KV and index tables name
all pages, wrong/released request IDs are rejected, and lane reuse succeeds.
Negative control set committed tokens to allocated capacity; test failed with
“MTP rejection rollback freed capacity or kept the wrong boundary”. Restored
the accepted token count and reran successfully. This storage utility remains
unwired to RuntimeResources/Runtime; no end-to-end MTP or speed result.

T3.1c in progress: `RuntimeResources` now creates an independent one-layer
indexed MTP `PageStorage` and `KvPool` when standalone MTP weights are loaded,
with page IDs for all lanes up to maximum context. It shares the runtime's
`MemoryGovernor` allocation admission and passes `QwenMtpKvState` via
`RuntimeContext`; extents allocate on demand. `make -j8 all` and
`model-execution-plans` pass. The broad runtime-resources suite stops earlier
at its existing synthetic startup guard (0 MiB reclaimable vs 2048 MiB host
reserve), before its resource tests run. No test has yet exercised this path
with a loaded target+MTP pair; request activation and cache restrictions remain
T3.1d.

T3.1c committed as `056ce30`. Runtime construction validates that loaded MTP
weights have the corresponding page manager. Build and plan tests pass. MTP
extent allocation remains demand-driven through the shared governor; this
resource path has not been exercised with a full target+MTP load yet.

T3.1d in progress: Runtime activation now allocates prompt-capacity MTP pages;
suspend/end releases them, and memory reclaim releases empty MTP extents. Engine
prefix lookups and shared-prefill reuse are disabled for MTP mode. Runtime also
refuses target-only state restore/snapshot/disk persistence while MTP state is
present. MTP KV allocation is included in the actual KV memory report. Added an
engine test with two identical requests: with prefix reuse disabled both start
at token 0 and compute the full prompt. Negative control omitted the config
flag on initial request state and the test failed with “disabled prefix reuse
restored target-only cached history”; restored behavior passes. `make -j8 all`,
the engine suite, shader-validated Qwen state storage suite, and model execution
plan test pass. The runtime-resources suite remains blocked by its known startup
host-memory fixture before reaching MTP setup. Commit pending.

T3.1d committed as `e004628`. Engine test suite passes after restore. Runtime
resource and bootstrap test binaries compile; `runtime-resources` execution
was attempted earlier and hit the same host startup-memory guard before its
fixtures reached this code. Runtime prefix restore/snapshot is disabled for MTP
mode until MTP KV can be persisted. MTP proposal prefill/decode is still not
wired, so the current model runtime has not yet produced MTP proposals.


2026-11-04: T3.1e now allocates separate per-lane MTP page and index tables only when the loaded model includes MTP, exposes the table views through `LaneTables`, and emits the request's MTP page mappings after prompt-capacity allocation. `make -j8 all build/engine-tests/model-execution-plans && build/engine-tests/model-execution-plans` passes. Negative control removed the MTP index-table allocation; the focused test failed with `MTP runtime lacks separate per-lane KV and index tables`, then passed after restoration. Splash commit `a208164`. Important limit: this step only binds page mappings at initial activation. It does not yet grow capacity as generation advances, synchronize MTP prefill KV, run MTP proposals, or commit/rollback accepted MTP length. Those are T3.1f/T3.2/T3.3.

2026-11-04: T3.1f now reserves MTP KV capacity for the fixed physical decode tile before graph submission (`logicalPosition + kDecodeRows`), refreshes MTP page/index tables after growth, and throws a named allocation refusal before any command is submitted. Overflow is rejected. `make -j8 all build/engine-tests/model-execution-plans build/engine-tests/qwen-state-storage`, `model-execution-plans`, and `MTL_SHADER_VALIDATION=1 build/engine-tests/qwen-state-storage build/splash.metallib` pass. The storage suite already covers incremental growth, capacity refusal, and overflow. Splash commit `f570f19`. This does not advance the accepted MTP boundary: no MTP decode graph writes are wired yet, so doing so now would falsely commit unwritten KV.

2026-11-04 broad validation: `make -j8 test-engine` built and ran the broad native/Metal suite through `attention-variants` and `linear-plan`. GGUF MoE default, 512-expert, and sigmoid-router oracles passed; hybrid IQ3_S/Q2_0, expert-store, Qwen4 kernels (including MTP stem/capture), paged-attention-plan, attention-variants, and linear-plan passed. The target stopped at `runtime-resources`: its synthetic `decode_warmup` fixture reported 0 MiB reclaimable against 2048 MiB protected, despite normal system pressure and a 0 MiB calculated deficit. Make exited 2 before later test recipes ran. This reproduces the documented fixture/host-memory-guard failure; it is not an MTP assertion. No model process was loaded.

2026-11-04: T3.2a adds `PrefillTensor::MtpTargetStreams`, sized as `kPrefillRows * capturedHiddenSize * sizeof(float)` only when MTP is loaded, marks it as chunk-owned for multi-chunk prefills, and binds it to the existing target residual-stream capture hook. `make -j8 all build/engine-tests/model-execution-plans && build/engine-tests/model-execution-plans` passes. Negative control removed the allocation; the test failed with `MTP prefill lacks per-chunk fp32 target-stream capture`; restored code passes. Splash commit `cfcd515`. This captures the target side only; no MTP prefill is run yet.

2026-11-04: T3.2b budgets the MTP stem's normalized embedding, normalized target streams, and concatenation tensors for one eight-token tile, plus the actual MTP input projection's decode scratch in the prefill arena. Target-only geometry allocates none. The full prompt's FP32 stream capture remains chunked per prefill group; stem scratch is shared across chunks. `make -j8 all build/engine-tests/model-execution-plans && build/engine-tests/model-execution-plans` passes. Negative control removed the concat tensor and failed with `MTP prefill lacks bounded stem tensors or projection scratch`; restored code passes. Splash commit `426e80f`. No MTP stem has been executed by Runtime yet; that's T3.2c.

2026-11-04 follow-up sizing audit: `addQwen4MtpStem` also writes `rows * 4` FP32 output rows and needs token-embedding rows separate from target final-hidden buffers. Added `MtpStemOutputStreams` sized by `decodeStorageRows(8 * 4, inputProjection)` and `MtpStemEmbedding` sized for eight hidden rows. The model execution plan test now checks both are present only in MTP geometry. `make -j8 all build/engine-tests/model-execution-plans && build/engine-tests/model-execution-plans` passes. Deliberately removing output allocation failed with `MTP prefill lacks bounded stem tensors or projection scratch`; restored allocation passes. Splash commit `c68200c`. No target+MTP prompt prefill has run yet.
# 2026-11-04 — real-load feasibility probe

## Later audit: MTP decode scratch lifetime

The instrumented runtime oracle retains the entire shared prefill arena after
prefill (`Runtime.cpp`, `SPLASH_RUNTIME_INSTRUMENTATION` guard), so its measured
peak includes that allocation throughout decode. MTP draft decode currently
borrows MTP stem, linear, and auxiliary buffers from that arena. Production
can release the arena after prefill and then dereference it in
`encodeMtpDraftBatchGraph`; this lifetime must be fixed before claiming that
the production MTP path works. Move only the bounded scratch MTP decode needs
to a decode-lifetime owner, release the remaining prefill arena after its
last consumer, account for both lifetimes, and measure physical footprint and
expert-cache capacity before and after. No saving or speedup has yet been
measured for this change.

- Built a temporary model root at `/tmp/qfn-mtp-prefill-check` from the official
  Qwen3.8 config, the already-downloaded non-abliterated IQ3_S target shards,
  and the local DFlash config/checkpoint. This was only a load feasibility
  probe; it did not modify the model files or repository.
- `model-runtime-oracle ... --mtp-model ... --mtp-prefill-only --expert-memory
  220M` exited before loading any weights: **34,610 MiB needed** versus
  **16,144 MiB available** after the oracle's 2,048 MiB reserve. Peak footprint
  was 56 MiB, so this was the startup admission estimate, not a partially
  loaded model or GPU run.
- Confirmed the direct cause in `runtime/model/ModelFactory.cpp`: MTP weights
  are loaded conditionally, but `loadDFlashDraftWeights(...)` still runs
  unconditionally afterward. The `LoadedModel::stateLayout()` and runtime
  arenas also still include DFlash state/scratch. `--mtp-model` therefore
  currently charges and loads both draft systems; T4.1 must remove that before
  another full load attempt.
- Earlier argument attempts failed before model setup (`220.2MB` is not a
  valid oracle size spelling; `220M` is). The corrected command reached the
  startup memory admission check. No target/MTP tokenizer compatibility or
  prompt-prefill result was obtained from this probe.
- The probe used a temporary assembled root. The desired abliterated target
  shard download remains a separate transfer; do not treat this old target
  probe as the final paired-model result.

## 2026-11-04 continuation — MTP prompt-state execution

- MTP-only model selection now skips loading DFlash weights and excludes their
  resident estimate. The real-load oracle advances through initialization with
  `--expert-memory 6G --ple-memory 24M`; the old combined estimate was not a
  valid feasibility measurement because it charged both draft mechanisms.
- Added the missing QSA block-record preparation to `addMtpPrefill`. Before
  this, `addPrefillQsa` indexed an empty `step.blocks` vector and crashed during
  prompt graph construction (SIGSEGV in `MetalBuffer` copy). A dedicated
  `preparePrefillBlocks` path writes only the QSA block records, avoiding
  unnecessary target PLE row hashing/table staging in MTP's KV-only prompt pass.
- The live `model-runtime-oracle --mtp-prefill-only` run now passes prompt
  lengths 1, 9, and 2050, including a multi-chunk boundary. It verifies target
  and MTP committed lengths agree after each prompt and that the target returns
  a first token. Runtime: 256.95 s; `/usr/bin/time -l` peak physical footprint:
  17,268,477,936 B (about 16.1 GiB), under the 18 GiB limit. System swap was
  already heavily used during the run, so this does not establish a comfortable
  memory margin. Command:

  ```sh
  /usr/bin/time -l build/engine-tests/model-runtime-oracle build/splash.metallib /tmp/qfn-mtp-prefill-check \
    --mtp-model "$HOME/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf" \
    --mtp-prefill-only --expert-memory 6G --ple-memory 24M
  ```

- The oracle initially used `maxNewTokens=1`, which correctly caused the runtime
  to emit the anchor as the final budgeted output rather than return
  `firstToken`; raised the test budget to 4 and made its failure include the
  runtime error string.
- This validates prompt MTP KV/index synchronization only. `Runtime::decodeAsync`
  still rejects regular MTP decode because iterative MTP proposals and target
  verification have not been wired. No decode throughput result exists; 25 tok/s
  remains unproven. T3.2c/d remain open for explicit first-row/chunk/failure
  coverage, and T3.3 is the next implementation task.

### Decode design constraint confirmed from the reference

- Read the present Qwen4 MTP module in
  `reference/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:3200-3280`.
  `Qwen4ExpMTPModule.__call__` fuses one token embedding with the prior wide
  hidden, advances its QSA cache for those input rows, and returns the next wide
  hidden. Its host `mtp_forward` wrapper is at lines 3398-3425. This confirms
  the proposal chain is recurrent: step i's token and wide hidden feed step
  i+1.
- Splash's existing `Qwen4ExpTarget::addMtpVerify` is wired through the common
  fixed eight-row verify machinery (`QwenTarget::verifyStep` and
  `Qwen4ExpTarget.cpp`'s `kVerifyRows`). Calling it once per proposed token
  would advance MTP KV/index by eight rows each time and is incorrect. The next
  graph task is a one-row MTP forward with one-row KV/index advancement, then
  sequential unrolling into the existing eight-row target verify. Keep proposal
  probabilities for sampled exact acceptance.
- Updated `plan.md` and `tasks.md` to make this row-count/cache invariant
  explicit and split T2.4 (one-row MTP forward) from T2.5 (proposal chain).
  This is a design clarification within the existing exact-MTP requirement;
  no scope or acceptance criterion changed.

### One-row MTP graph entry point (not runtime-integrated)

- Added `Qwen4ExpTarget::addMtpDraftStep`. It validates one token row per lane,
  builds the MTP QSA records for exactly those rows, then uses the flexible
  prefill attention path for MTP QSA selection, attention/KV store, MoE routing
  and expert load, hyper-connection output, shared vocabulary projection, and
  four-stream next-hidden capture. This is one proposal step, not an unrolled
  draft chain.
- `make -j8 all build/engine-tests/model-runtime-oracle
  build/engine-tests/qwen4-kernels` passed. Shader-validated
  `build/engine-tests/qwen4-kernels build/splash.metallib` passed, including
  QSA project/pool/select/commit cases and existing MTP stem checks. The new
  entry point is only compile-checked: no caller constructs its scratch/state
  buffers yet, and no one-row MTP proposal has run against the checkpoint.
- Runtime integration still needs compact decode bindings for the MTP stem,
  one-row projection and MoE scratch, per-step QSA key history, ping-pong
  auxiliary/hidden state, and proposal probability retention. `decodeAsync`
  continues to reject regular MTP decode. Do not mark T2.4/T2.5 or T3.3 done.

## 2026-11-04 continuation — decode integration constraints

- `addMtpDraftStep` builds its `PrefillStep` from `steps_.prefillScratch(0)`;
  repeated one-row calls reuse that scratch. The QSA key written for a proposal
  must be copied to bounded per-proposal history before the next call. The
  current `addMtpStateCommit` reads QSA keys from `verifyScratch`, while the
  one-row MTP keys are produced in prefill scratch; accepted-prefix commit
  needs to consume the saved MTP key history instead.
- The exact sampled correction path (`Sampling::addAcceptance`) takes proposal
  candidates and probabilities from DFlash's `DraftSelector`. `Sampling::addInitial`
  can select from MTP logits but does not export the candidate/probability table
  required by rejection sampling. Sampled MTP needs a shared sampler output or
  an MTP-specific probability export before it can preserve the existing
  exactness guarantee. Greedy argmax alone is not a sufficient implementation.
- The one-row forward can reuse bounded prefill-arena stem and linear scratch,
  avoiding a second copy of those large buffers in the decode arena. It still
  needs persistent proposal logits/tokens, QSA key history and ping-pong hidden
  and auxiliary buffers, with graph ordering that makes scratch reuse safe.
- Extended `Qwen4ExpTarget::addMtpDraftStep` to copy each lane's QSA key from
  its reused prefill scratch into caller-owned history. History is lane-major,
  with eight rows per lane, matching `block_indexer_commit`'s
  `lane * laneRows` address calculation. Added a matching commit overload that
  consumes that history and commits only `retainedCounts`. The runtime does
  not call either API yet, so this is an integration primitive, not a completed
  decode path.
- `make -j8 all build/engine-tests/model-runtime-oracle
  build/engine-tests/qwen4-kernels` passed after the key-history API change.
  `MTL_SHADER_VALIDATION=1 build/engine-tests/qwen4-kernels build/splash.metallib`
  also passed. This suite exercises the underlying QSA commit kernel but does
  not invoke `addMtpDraftStep` or its history copy; direct MTP runtime coverage
  is still needed.

## 2026-11-04 continuation — live MTP decode and depth sweep

- Integrated `decodeAsync` for standalone greedy MTP in Splash: unroll one-row
  MTP draft forwards in one graph, save QSA key history, target-verify the
  proposed prefix, commit accepted target/MTP state, and carry the accepted
  target's fp32 four-stream hidden state into the next MTP cycle. Sampled or
  constrained MTP remains rejected because exact proposal probabilities are
  not yet exported.
- Live oracle command (one model process at a time):
  `/usr/bin/time -l build/engine-tests/model-runtime-oracle build/splash.metallib /tmp/qfn-mtp-prefill-check --mtp-model "$HOME/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf" --mtp-decode-only --expert-memory 6G --ple-memory 24M`.
  The temporary target root links the older non-abliterated IQ3_S pair, while
  MTP is from the abliterated download; treat this as runtime integration and
  greedy-equivalence evidence, not the final matched-checkpoint speed result.
- With 1 draft proposal, exact greedy passed at 11.857 tok/s (13 drafted, 12
  accepted; 16.81 GB peak footprint). Three proposals passed at 13.795 tok/s;
  four passed at 14.675 tok/s (24 drafted, 21 accepted; 17.27 GB peak). Five
  proposals regressed to 11.916 tok/s (30 drafted, 18 accepted; 17.27 GB peak).
  Kept four proposals as the current best. Three repeated four-proposal runs
  passed exact greedy at 14.632, 14.595 and 14.860 tok/s (peak footprint
  16.65–17.27 GB, zero swap). This is stable but still far below 25 tok/s.
- `--mtp-profile-dispatches` on the four-proposal path measured cumulative GPU
  pipeline time of 43.2 ms `moe_expert_gguf_m8_gate_up_mixed`, 32.1 ms
  `moe_expert_load`, 31.7 ms `moe_expert_gguf_m8_a`, 27.8 ms
  `gguf_decode_sg_fused_l1`, and 24.5 ms `moe_expert_gguf_m8_gate_up` for one
  profiled cycle. Expert repack and routed MoE kernels are the next profiling
  targets; proposal-depth tuning alone did not approach the goal.
- Interleaved expert-cache A/B at four proposals (same mixed checkpoint pair):
  6 GiB gave 14.860 and 14.607 tok/s at 17.27 GB peak; 7 GiB gave 15.309 and
  15.675 tok/s at 18.35 GB peak. A 7.5 GiB run reached 15.943 tok/s at
  18.88 GB peak. All runs passed the exact greedy oracle without swap. The
  cache increase adds only about 1 tok/s and consumes most of the remaining
  memory headroom; it is not a path to 25 tok/s by itself.
- One-lane staging at 7 GiB, four proposals, exact greedy: default four-stage
  runs were 15.700 and 15.568 tok/s; `SPLASH_EXPERT_STAGING_LANES=1` runs were
  16.789 and 16.706 tok/s with no peak-footprint change (18.34 GB). A 7.5 GiB
  cache with one staging lane gave 16.791 tok/s at 18.92 GB, no better than
  7 GiB. `SPLASH_EXPERT_EXECUTION=overlap` with 7 GiB/one staging lane gave
  17.088 and 16.974 tok/s; `serial` gave 16.072. Overlap is a small, repeatable
  gain, not the missing 8 tok/s.
- Added invocation count, total/mean/maximum GPU time, and streamed-expert
  counters to `--mtp-profile-dispatches`. The isolated MTP decode window
  reported 6,196 routed expert accesses: 4,621 resident hits, 33–152
  source-ready hits, 1,575 misses, and 2.40–2.45 GB demand reads. Resident hit
  rate is 74.6%; adding read-ahead-ready hits gives 75.1–77.0% ready without a
  new demand read. Source-ready variation reflects asynchronous read-ahead.
  Per-pool resident rates were 72.6%, 76.8%, 72.9%, 81.1%, and 76.9% for the
  five streamed pools.
- Captured a bounded route trace at 7 GiB and replayed its exact prefill plus
  MTP decode expert access order through per-pool LRU stack distances. A greedy
  allocation of the same 7,295,631,360 arena bytes produced a table
  `551,320,681,320,491,512,512` and predicted 4,608 hits / 6,196 (74.37%),
  slightly below the current table's 4,621 / 6,196 (74.59%). This workload does
  not support per-pool reallocation as a meaningful speed lever.
- `SPLASH_MOE_TILE=register` was rejected before decode because the model has
  Q2_0 (`q20`) expert weights with K=640, which is not divisible by the
  register tile's 256-input coefficient unit. No speed or output claim comes
  from that failed probe. The Q8 MTP GGUF also cannot be requantized by the
  installed `llama-quantize`: it does not recognize architecture `qwen4exp`.
- Current code state is not a completed feature: sampled/constrained decoding,
  matched abliterated target shards, full edge-case tests, ordinary Splash CLI
  end-to-end run, and the 25 tok/s requirement remain open. Do not claim the
  spec complete or mark T2/T3/T4/T5 tasks done from the greedy oracle alone.

## 2026-11-04 continued profiling — reduced-fanout MTP draft

- The full MTP head takes five `gguf_decode_sg_q6k_l1_a_f32` calls per profiled
  verify cycle, 22.0–22.5 ms total. Expert work is larger: mixed gate/up 48–50
  ms, routed down 30–31 ms, gate/up 28–30 ms, expert loads 27–29 ms per
  profiled cycle. Prefix-vocabulary proposals at 32,768 and 131,072 IDs each
  accepted 0/96 and regressed to 3.83/3.59 tok/s. Prefix-hidden proposals at
  1,024 and 2,048 of the 2,560 head inputs also accepted 0/96 at 2.81/4.02
  tok/s. A mistaken 3,072 setting was greater than the target's 2,560 hidden
  width, took the full-head fallback, and measured 16.89 tok/s. All partial
  head edits and the temporary GGUF decode ABI changes were reverted.
- MTP draft-only fanout can be lowered by constructing the MTP `MoePlan` with
  fewer `expertsPerToken`; target verify continues to use its full top-10 and
  remains the exact greedy authority. With four proposals, fanouts 1, 2, 3, 4,
  5, 6, 7, and full 10 measured 9.71, 14.53, 17.65, 18.46–18.82, 18.21,
  18.85, 17.07, and 16.76–16.88 tok/s. Exact greedy passed in each short run.
  Fanout 4 + five proposal depth measured 20.26 tok/s with 20/20 drafted
  proposals accepted (24 output tokens) and 18.40 GB peak physical footprint;
  fanout 4 + six depth regressed to 18.44 tok/s with 20/24 accepted.
- Important generalization failure: a same-process oracle completed decode
  checks at prompt lengths 1, 9, and 2,050. Fanout-4/depth-5 measured 2.805
  tok/s (9/75 accepted), 19.0984 tok/s (20/20), and 6.79775 tok/s (21/25),
  respectively. Exact greedy held at each length. Peak physical footprint was
  18.427 GB, with no swap. The 20.26 tok/s short screen is prompt-specific;
  the result is not consistent and remains below 25 tok/s. All live measurements
  use the mixed pair documented above (non-abliterated IQ3_S target + abliterated
  Q8 MTP), not matched shards.
- The requested workload policy is temperature=0.7, top_p=0.80, top_k=20,
  min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0. MTP proposal
  generation currently throws for sampled requests. The shared sampler already
  reserves independent proposal uniforms and DFlash acceptance consumes per
  proposal candidate IDs/probabilities, but standalone MTP exports neither.
  Correct sampled MTP therefore needs the policy-transformed proposal
  distribution plus rejection correction before its performance can be
  evaluated at the requested settings. Current throughput figures are
  greedy-only and do not represent that workload.

## 2026-11-04 T5.4a sampled MTP dispatch profile

- `decode-profile` now accepts `--mtp-model GGUF` and `--mtp-sampled`. MTP is
  restricted to `--decode-only --max-width 1 --cycles 1`; sampled mode uses
  temperature 0.7, top-p 0.80, top-k 20, min-p 0, presence penalty 1.5,
  repetition penalty 1.0 and seed 42. The target descriptor and the MTP GGUF
  header/image plan are validated before Metal initialization and before target
  weights load. Request-owned MTP KV pages are allocated under the profiler's
  MemoryGovernor. `ProcessFootprintGuard` remains active at its 18 GiB limit.
- Instrumented `Runtime` exposes a parallel per-dispatch stage vector for MTP
  draft, target verify and MTP commit. It is empty for non-MTP runs and does
  not change pipeline names or command order. The profile checks that labels
  and dispatch timings have equal lengths. `decode-profile` now depends on
  `host-step.metallib`; without it the first run warned that host steps could
  delay subsequent GPU work.
- Fail-first option tests initially failed to compile because both the option
  handler and validation helper were absent. The missing-file refusal test
  failed as expected after temporarily disabling its regular-file check.
  Stage-range sabotage made `prefill-profile-options` fail with
  “MTP dispatch stages did not follow encoded graph ranges”; restored code
  passes. The focused test passed twice after restoration. Invalid sampled
  option combinations fail before Metal setup, and an empty MTP file against
  the current target root fails with “GGUF header is truncated” before model
  weights load.
- Profile command (direct single process; no `gpuq`):

  ```sh
  SPLASH_FORCE_LOAD=1 /usr/bin/time -l /private/tmp/splash-mtp-sampled-profile-build/engine-tests/decode-profile \
    /private/tmp/splash-mtp-sampled-profile-build/splash.metallib /private/tmp/qfn-mtp-prefill-check \
    --decode-only --prompt-tokens 77 --cycles 1 --max-width 1 --expert-memory 6G \
    --ple-memory 24M --memory-limit 18G \
    --mtp-model /Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf \
    --mtp-sampled --dispatch-list /private/tmp/splash-mtp-sampled-profile/mtp-sampled-dispatches.txt
  ```

- Successful one-cycle profile on Apple M4 Pro: fused cycle 604.00 ms GPU / 606.95
  ms wall; 1,587 attributed dispatches sum to 68.02 ms. Stage attribution:
  MTP draft 141 dispatches / 6.944 ms; target verify 1,438 / 60.562 ms; MTP
  commit 8 / 0.518 ms. The large 604.00 ms fused versus 68.02 ms attributed
  difference means these numbers are diagnostic per-dispatch attribution, not
  a decomposition that sums to cycle time. Peak physical footprint was
  16,647,311,560 bytes (about 15.50 GiB); max RSS was 1,317,634,048 bytes and
  swap was zero. Profile process exited successfully.
- This run proves the sampled MTP decode path executes and gives stage counts
  and dispatch timings. It does not record token IDs or compare sampled output
  distributions against target-only sampling, so it is not an exactness test.
  Dispatch list is retained at
  `spec/splash-qfn-mtp-25tps/evidence/mtp-sampled-profile-20261104/dispatches.txt`.
