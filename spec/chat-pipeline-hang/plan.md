# Technical plan

## Architecture and data flow

`crates/cli/src/chat.rs` reads a user turn and streams chunks from `ChatSession::turn`. Prefill produces the first token. The engine then allocates an encoder for the next decode step while the previous one runs. Sparse embedding steps hold rolled command buffers unsubmitted until the previous token is known and its raw row has been staged. On EOS, the prepared lookahead is discarded and its host-side cache advance is retracted.

The leading hypothesis is accumulation of autoreleased, unsubmitted command objects when EOS lookahead is discarded. `MetalEncoder` retains owned handles, but dropping those retains does not itself drain the Objective-C autorelease ownership. The code already documents a similar allocation hang after dropping unsubmitted buffers. Absence of an explicit chat pool scope is a lead, not proof. A wait stall, row-staging block, or execution fault must remain distinguishable.

## Investigation and candidate design

1. Reproduce the EOS lifecycle without a model: encode one valid submitted step, prepare a deferred multi-buffer lookahead, wait for the valid step, discard the lookahead without submission, repeat. Give the discarded kernel a sentinel side effect so accidental submission is detected. Do not retain diagnostic clones across cycles and thereby manufacture the leak.
2. Run the probe in an isolated child process with a fixed wall-clock deadline. Parent-side timeout records the last lifecycle marker and captures a blocked stack when possible. This deadline protects the test runner; it is not a claim that Metal GPU work can be canceled safely.
3. Compare no explicit pool against deliberately scoped autorelease pools. Determine the earliest safe scope that releases abandoned command objects without invalidating retained buffers, encoders, queues, pipeline objects, or device resources.
4. Preferred candidate, conditional on evidence: put command-buffer/compute-encoder creation inside a local autorelease scope in `MetalEncoder::pair`, obtaining owned retained handles before leaving that scope. Existing callers then receive the same ownership contract; abandoned handles can be released when their Rust owners drop. Verify all temporary resources needed during construction survive correctly. This affects prefill callers too, so require prefill numerical/lifecycle/performance regression checks without changing prefill algorithms.
5. Alternative if allocation-local scoping is unsafe or insufficient: scope a complete chat decode iteration/turn, drop abandoned work before draining, and retain all in-flight handles needed afterward. A turn-only pool is insufficient if a long turn itself exhausts allocation capacity. Select the smallest proven scope; do not stack redundant pools blindly.
6. If the old code still does not reproduce the suspected lifetime leak, stop treating it as the fix. Use a live blocked stack plus phase markers to choose the next experiment. Increasing queue limits is useful only for diagnostic scaling, never acceptance.
7. Audit checked retirement separately. A checked wait should inspect every affected committed buffer, propagate a structured error, and prevent stale host-token reads. Preserve queue ordering and avoid waiting on an uncommitted buffer. Do not add hot-loop polling, global waits, detached timeout threads, or automatic retries that reuse uncertain GPU state.

## File/module touchpoints

| Path | Current behavior | Intended work if implementing |
|---|---|---|
| `crates/kernels/src/encoder.rs` | Creates retained handles from autoreleased objects; deferred/drop paths may discard unsubmitted buffers; `wait` does not validate completion status | Prove and fix lifetime ownership; add real queue regression tests; separately audit checked waits |
| `crates/engine/src/chat.rs` | First token from prefill, speculative encoding, EOS discard/retract, staged row submission | Add narrow opt-in phase markers if needed; preserve ordering; integrate checked errors only where justified |
| `crates/engine/src/model.rs` | Sparse row pending state, host token read, layer cache retraction | Audit cleanup/slot/cursor invariants; change only proven defects |
| `crates/engine/src/generate.rs` | Shares encoder and pipelined primitives | Update callers if a checked API changes; verify one-shot decode parity |
| `crates/engine/tests/multi_turn_chat.rs` | Model tests mostly exercise 3–5 turns; compares rendered replies and counts | Add bounded >6-turn reproductions, sampled controls, complete token/state evidence; do not rely on its line-based reply parser for multiline or hidden-token parity |
| New focused integration tests in engine/kernels | No repeated abandoned-lookahead capacity gate established here | Child-process deadline, real queue fixture, fail-first mutation, lifecycle/error cases |
| `spec/chat-pipeline-hang/` | This specification | Record reproduction, chosen design, commands, mutation failures, exactness and A/B evidence |

## Interfaces and storage

No model format, cache format, kernel signature, or persistent storage change. Reuse existing Objective-C ownership/pool support in dependencies; inspect the actual pinned API before implementing. If `MetalEncoder::wait` becomes fallible, inventory every caller, including tests/examples, and propagate errors explicitly. Do not silently swallow errors to preserve the old signature. Diagnostics are opt-in and disabled during performance measurements.

## Sequencing, risks, and fallbacks

- T1 pins evidence and fixture settings. T2 must fail on the old lifecycle before a lifetime fix is accepted. T3 changes one ownership/lifetime mechanism. T4 is conditional on the status/error audit. T5 proves state/token correctness; T6 measures production performance.
- Premature autorelease draining can invalidate borrowed objects; retain before draining and test submitted handles across scopes. Excessive draining can add overhead; choose granularity from measurements.
- Discarded work must remain unsubmitted. Committing it to avoid queue exhaustion would mutate caches/RNG and may consume unstaged input.
- An actual GPU fault is distinct from resource exhaustion. Report it and fail the turn safely; do not promise a Rust timeout can recover a stuck device.
- The fallback for investigation is the existing explicit `KAPLUMBA_NO_PIPELINE=1` control. It is not the final default fix.

## Requirement mapping

| Requirement | Tasks |
|---|---|
| R1 stall attribution | T1, T2 |
| R2 bounded lifetime | T2, T3 |
| R3 ordering | T2, T3, T5 |
| R4 execution errors | T1, T4, T5 |
| R5 all exits | T3, T4, T5 |
| R6 exactness | T3, T5 |
| R7 sensitive regression | T2, T3, T5 |
| R8 performance | T6 |
