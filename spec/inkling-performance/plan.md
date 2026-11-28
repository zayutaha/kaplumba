# Technical plan

## Architecture and data flow

The existing local web chat owns conversation history and renders streamed responses. The selected Inkling inference runtime must sit behind a local Rust-managed boundary so the browser does not depend on model-specific APIs. At startup, select one inference backend and one model process. The backend must preserve the target and drafter bytes, the configured sampler, exact KV, cancellation, and token accounting. The project remains single-user and does not batch unrelated requests.

T1's source audit found that the current Rust/Metal model loader supports Gemma 4 Safetensors/EXL3, not Inkling's `inkling2_loop` GGUF. The first integration candidate is MIT-licensed official llama.cpp at merged commit `55d482814bb3b985daa7bfa175c6d628fc27beac` (or a later pinned official master revision): this is the merge of PR #33073 adding DFlash2 support for Inkling 2 Mini. **Official v1.1.0 does not contain that PR** and is only a pre-feature baseline. Supervise the C++ server as a single child from the Rust server worker and translate its stream into the existing chat protocol. This avoids adding Python to product code and avoids rewriting Inkling's recurrent MoE architecture before compatibility is proven. The user's existing local llama.cpp checkout at `786da859` predates the DFlash2 fix at `55d4828`; do not change or benchmark that checkout as the release candidate. Before implementation, T0 must pin the local files and validate direct llama.cpp HTTP request/metrics paths. Then prove that the supplied target and drafter load byte-for-byte and meet all quality, decode, prefill, memory, and Studio checks. Splash is a secondary native candidate with promising expert streaming but no Inkling support confirmed in its source. oMLX remains a reference only; its results are not accepted as a replacement checkpoint or product dependency.

For exact expert offload, map the target's expert layout and test CPU-memory and internal-SSD streaming independently. Transfers must preserve the original weight bytes. For context, keep exact KV, stream attention with online softmax, and bound explicit scratch independently of sequence length. Do not turn on KV quantization or approximate a probability distribution.

The Rust server owns cancellation and browser protocol translation. It forwards sampled token deltas, usage, TTFT, and decode rates. The browser continues to use its existing first-turn, stop, and follow-up controls. The final server launch must serialize model loading with the project's existing single-model ownership rule.

## File and runtime touchpoints

- `crates/engine/src/weights.rs`: existing exact weight loading and residency policies; the current route is a Rust-supervised C++ child, not an Inkling loader port.
- `crates/engine/src/model.rs`: current Rust/Metal model architecture and decode path. Confirm whether Inkling can be added without approximation before selecting this route.
- `crates/engine/src/chat.rs`: prompt rendering, prefill/decode timing, and sampling invariants.
- `crates/server/src/worker.rs`, `api.rs`, and `store.rs`: single-owner executor, cancellation, stream events, and persisted turn metrics.
- `crates/web-ui/src/`: existing browser chat transport and rendered transcript. Keep protocol changes additive and preserve stop/follow-up behavior.
- `scripts/` and `spec/inkling-performance/`: launch and benchmark harnesses, acceptance evidence, and task notes. No model weights are stored here.
- Read-only runtime references: `~/.kaplumba/splash-runtime/server-src-9513de3/DEVELOPMENT.md` (exact expert streaming and context plan); `reference/omlx`; the current llama.cpp Inkling build under `~/.kaplumba/dev/llama.cpp-inkling`; official llama.cpp [v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0), merged [Inkling DFlash2 commit 55d4828](https://github.com/ggml-org/llama.cpp/commit/55d482814bb3b985daa7bfa175c6d628fc27beac), and [PR #33073](https://github.com/ggml-org/llama.cpp/pull/33073); LocalLLaMA reports as unverified leads. Do not edit `reference/` or the user's dirty runtime worktree.

## Interfaces, formats, and memory

- Target: `~/Downloads/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`.
- Drafter: `~/Downloads/dspark-Inkling-2-Mini-Q8_0.gguf`.
- Existing UI-to-server stream remains local and single-user; expose only the model settings needed by the selected backend.
- Sampling baseline: temperature `0.7`, top-p `0.95`, top-k `20`, 256 output tokens; seeds `1234`, `31415`, `27182`.
- Prefill inputs: exactly 1,024, 2,048, 8,192, and 16,384 prompt tokens, three independent repeats after model load.
- Memory: operating-system `phys_footprint` measured with `/usr/bin/time -l` on the full model process tree. Report weight residency, expert cache/staging, context/KV, and peak footprint when available; never substitute `ru_maxrss`.
- Context attention: online softmax with O(L) working memory; explicit fixed-size scratch. KV contents stay exact.

## Sequence and dependencies

1. T0: pin the model files, adapt the benchmark harness to the verified llama.cpp server API, and capture current behavior and quality checks. Do not invent private `/generate` or `/prefill` routes.
2. T1: audit supported runtime/model paths and choose the integration boundary. Complete; official llama.cpp `55d4828` is the first candidate, not yet proven compatible or fast. Release v1.1.0 is not a DFlash2-capable candidate.
3. T2: add the smallest local Rust-supervised llama.cpp process path that loads the pinned Inkling model and streams through the existing server/UI. Keep the current backend as a fallback. The Rust parent must acquire the existing engine GPU lock once before spawning the child; the child must not attempt to acquire the same lock.
4. T3: implement exact expert offload for CPU memory and SSD as independently measured candidates; reject settings that miss the speed gates.
5. T4: reduce context-related memory with exact KV and bounded online attention; test 1K through 16K.
6. T5: tune sampled verification, expert residency/read-ahead, and prefill only as separate measured changes. Add a new task before each additional hypothesis.
7. T6: run UI integration and complete all acceptance measurements. Update final notes and report any remaining gap honestly.

Each code task depends on a passing T0 baseline, the chosen T1 design, a completed separate worktree, and the preceding task's commit. Only one model process may load at a time. Parallel workers may inspect code or develop disjoint non-GPU changes, but model benchmarks are serialized.

The local llama.cpp server exposes `POST /tokenize`, `POST /apply-template`, `POST /completion`, and optional `GET /metrics`. T0 must validate those exact routes against the checked-in local API documentation. Use `cache_prompt: false` for fresh-prefix prefill, `n_predict: 0` for prompt-only work, and response timing fields for prompt/decode rates. The harness only connects to an already-running coordinator-managed server; it never launches a model. Any later Rust adapter must be benchmarked separately from this direct-runtime baseline.

## Risks and fallbacks

- The current Kaplumba Rust engine may not support Inkling's MoE architecture or its GGUF tensor layout. If so, document the failing loader path and route through a local existing inference process without adding Python to product code.
- CPU/SSD expert traffic can lower decode speed. Sweep memory limits one at a time, measure read-ahead and stalls, and reject any setting that breaks either speed gate.
- Prefix reuse makes warm follow-up TTFT different from a cold full-prefill rate. Measure all prefill lengths with a fresh prefix, and test prefix reuse separately in multi-turn UI acceptance.
- Sampled speculative decoding must reproduce the exact target distribution. Gate every draft/verification optimization on distribution tests and an exercised rejection path.
- Memory metrics can mislead: Metal pages do not appear in `ru_maxrss`. Use OS physical footprint and record the full command/process tree.
- External source repositories may be absent, stale, or differently licensed. Verify each path and license before reading or porting; no AGPL code is copied without an approved license decision.
- If a 60 tok/s or 1,000 prompt tok/s target is not met, add the next measured optimization as a new task and commit; do not lower thresholds or trade answer quality for a result.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 pinned files | T0 |
| R2 sampled decode baseline and threshold | T0, T5, T6 |
| R3 prefill lengths and threshold | T0, T4, T5, T6 |
| R4 exact CPU and SSD expert offload | T3, T5, T6 |
| R5 exact-KV context memory | T4, T6 |
| R6 existing Studio web flow | T2, T6 |
| R7 small tested commits and ongoing notes | Every task |
| R8 full end-to-end and serialization | T6 |
