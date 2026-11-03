# Tasks

## T1: MTP GGUF loading and accounting

- [x] T1.1 `runtime/model/GgufImage.cpp/.hpp`, `dev/tests/engine/gguf_planner_test.mm`: fixture-backed metadata, missing-tensor, shape and unsupported-format refusals for the MTP image plan; planner suite passed. Commit `8c4c3b6`.
- [x] T1.2 `runtime/model/Qwen4Exp.cpp/.hpp`, engine tests: validate MTP weights, target/tokenizer compatibility and file identity; GGUF fixture tests, `WeightSource` mutation test, actual downloaded target/MTP tokenizer match, and MTP-only weight load passed. Commit `0b729c1`.
- [x] T1.3 `runtime/engine/RuntimeResources.*`, `MemoryPlan.*`, engine tests: exact preflight and post-load MTP memory accounting including expert-slot metadata; memory plan and CPU suites passed. The downloaded MTP-only allocation was exactly 2,776,418,304 bytes. Commit `fbbf058`.
- [x] T1.4 Updated this checklist and handover notes; T1 commits: `8c4c3b6`, `0b729c1`, `fbbf058`; documentation commit `128fb2e0`.

## T2: MTP compute graph

- [x] T2.1 `Qwen4Exp.cpp`, engine tests: verify embedding/hidden normalization, concatenation, input projection and stream ordering against independent CPU reference math. Shader-validated Qwen4 kernel suite passed; negative control changed the stream concat destination to the embedding half and the test failed for all four streams. Restored implementation passes. Commit `0b729c1`.
- [x] T2.2 `QwenTarget.*`, `Qwen4ExpTarget.*`, engine tests: final wide residual streams are exported through a shared fp32 capture helper from prefill and verify paths. Shader-validated test covers nonzero row/column offsets, padded source/destination strides, untouched boundaries; BF16-kernel negative control fails. Added independent one-layer KV-layout handling required by MTP graph helpers. Commit `7fc2189`. Full target-model execution remains part of T5.
- [ ] T2.3 `Qwen4ExpTarget.*`, `Qwen4Steps.*`, engine tests: verify MTP QSA attention, MoE, hyper mix and shared vocabulary head against an independent reference for one-step inputs.
- [ ] T2.4 MTP decode graph and sampling operator: implement iterative MTP proposals and confirm token/probability outputs for greedy and sampled policies.
- [ ] T2.5 Update checklist/notes and commit each completed T2 subtask separately.

## T3: MTP request state and transactions

- [x] T3.1a `StateLayout.hpp`, `Qwen4Exp.hpp`, `ModelFactory.hpp`, `RuntimeResources.mm`, `QwenState.*`, engine tests: include per-lane MTP QSA auxiliary and pending wide hidden in memory accounting and existing state snapshot/restore. Geometry and state-storage tests passed; wrong-offset negative control failed as expected. Commit `922ac63`.
- [x] T3.1b `QwenMtpKvState.*`, engine tests: implement request-owned one-layer MTP KV page growth, accepted-length rollback, table emission, refusal and lane release on the shared `KvPool`. Shader-validated storage test passed; capacity-as-commit negative control failed at the rollback assertion. Commit `996bad7`.
- [x] T3.1c `RuntimeResources.*`, `RuntimeContext`: allocate the independent MTP page pool and request manager under the shared memory governor; expose it to model runtime only when MTP is loaded. `make -j8 all` and `model-execution-plans` passed; broad resource suite hit its known startup guard before MTP setup. Commit `056ce30`.
- [x] T3.1d `Runtime.*`, `Engine.*`, `Bootstrap.*`, engine tests: activate/grow/release MTP pages with request lanes and disable target prefix reuse and state snapshots until MTP history can be restored. Engine suite passes; negative control that omitted cache disable failed at the new assertion. `make -j8 all` and engine/resource/bootstrap test builds pass. Commit `e004628`.
- [x] T3.1e `Runtime.*`, `RuntimeArenas.*`, model execution plan tests: allocate per-lane MTP GPU page/index tables only in MTP mode and bind request-owned page tables on activation. Negative control omitted the index table and failed with “MTP runtime lacks separate per-lane KV and index tables”; restored build and test pass. Splash commit `a208164`.
- [x] T3.1f `Runtime.*`: grow MTP page capacity before decode graph writes and refresh the lane page/index tables; propagate allocation refusal without submitting a graph. Accepted-length advancement stays with T3.3, where MTP KV writes and target acceptance can be committed atomically. Build, model execution plans, and shader-validated state-storage tests pass; storage tests cover growth/refusal. Splash commit `f570f19`.
- [x] T3.2a `RuntimeArenas.*`, `Runtime.cpp`, model execution plan tests: allocate MTP target-stream capture rows only in MTP mode and bind the per-chunk views. Focused test passes; negative control omitted the allocation and failed with “MTP prefill lacks per-chunk fp32 target-stream capture”. Splash commit `cfcd515`.
- [x] T3.2b `RuntimeArenas.*`, `Runtime.cpp`, `Qwen4Exp.*`: size bounded per-eight-row MTP stem scratch and include its projection plan in runtime memory sizing; test that MTP geometry receives sufficient scratch and target-only geometry allocates none. The follow-up sizing audit added bounded token-embedding and FP32 projection-output buffers, which the stem helper also requires. Focused plan suite passes; negative controls removing concat and stem output failed with “MTP prefill lacks bounded stem tensors or projection scratch”. Splash commits `426e80f`, `c68200c`.
- [ ] T3.2c `Runtime.cpp`, `RuntimeArenas.*`, `Qwen4ExpTarget.*`: shift each prompt row's captured target streams by one token, source the prior wide hidden across chunk joins, and build bounded MTP stems. Test first-row seed, one-row and eight-row tiles, and chunk joins.
- [ ] T3.2d `Runtime.cpp`, `QwenMtpKvState.*`, `Qwen4ExpTarget.*`: write only MTP attention K/V and QSA pending/index state for prompt rows (skip discarded MoE/head logits); route multi-chunk auxiliary state through two bounded scratch cells without mutating current parity; commit MTP KV length only after successful target-prefill completion. Test partial, chunked and image-containing prompts, plus failure/no-commit.
- [ ] T3.3 `Runtime.cpp`: wire proposal generation and target verification, then commit exact accepted target/MTP state; test full acceptance, early rejection, EOS and boundaries.
- [ ] T3.4 State cache/persistence/rollback paths: cover restore, snapshots, lane reuse, command failure and cancellation; explicitly reject unsupported MTP spill/configuration.
- [ ] T3.5 Update checklist/notes and commit each completed T3 subtask separately.

## T4: Select MTP or DFlash

- [ ] T4.1 `ModelFactory.*`, `RuntimeArenas.*`, `Runtime.cpp`: load/allocate only the selected draft mechanism; assert MTP mode has no DFlash weight or state allocation.
- [ ] T4.2 `NativeArguments.*`, `RuntimeResources.*`, `main.mm`: validate `--mtp-model`, target compatibility, path, model mode and budget refusal before large allocation.
- [ ] T4.3 Run native argument, CPU, model loading, runtime-resource and MTP runtime tests; update checklist/notes and commit.

## T5: End-to-end correctness and speed

- [ ] T5.1 Assemble the downloaded IQ3_S target and Q8 MTP under a temporary model root without modifying weights; verify tokenizer identity and load.
- [ ] T5.2 Compare target-only and MTP greedy outputs across multiple prompts and boundaries; test sampled distribution-exact acceptance, rejection and state restore.
- [ ] T5.3 Measure combined phys_footprint, decode rate and acceptance over interleaved repeated runs and representative prompts; retain raw evidence and verify the 18 GiB limit.
- [ ] T5.4 Profile the limiting MTP/target stages and optimize one measured bottleneck at a time until repeated runs sustain at least 25 tok/s; update notes and commit each change.
