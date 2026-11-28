# Technical plan

## Architecture and data flow

The existing local web chat owns conversation history and renders streamed responses. Splash sits behind a Rust HTTP/SSE adapter in the Kaplumba server so the browser continues to use its current API and controls. Select Splash only when `--splash-url` is explicit; the local engine remains the default. Keep target bytes exact, KV BF16/exact, and use probabilistic speculative verification to preserve the target sampling distribution. Kaplumba does not start or ship the external Splash runtime. The project remains single-user and does not batch unrelated requests.

T1's source audit found that the current Rust/Metal model loader supports Gemma 4 Safetensors/EXL3, not Inkling's `inkling2_loop` GGUF. The user directed us to use Splash. The integration candidate is the existing Rust Studio server with a Rust HTTP streaming adapter to a separately running Splash service. Kaplumba owns chat history, authorization, persistence, cancellation, and the browser stream; Splash owns Inkling inference and sampling. Kaplumba will not ship or add Python code and will not start the external Splash service itself. For testing, use the packaged Splash 1.7.3 Inkling family, the pinned target GGUF, and the original DFlash2 draft reconstructed byte-for-byte from its GGUF (SHA recorded in diagnostics); probabilistic verification preserves the target sampling distribution. The target remains exact and KV BF16. This is a different original compatible drafter than the pinned user DSpark file; the latter remains recorded as an alternative. The llama.cpp experiment is rejected and no longer the integration path.

For exact expert offload, map the target's expert layout and test CPU-memory and internal-SSD streaming independently. Transfers must preserve the original weight bytes. For context, keep exact KV, stream attention with online softmax, and bound explicit scratch independently of sequence length. Do not turn on KV quantization or approximate a probability distribution.

The Rust server owns cancellation and browser protocol translation. It forwards sampled token deltas, usage, TTFT, and decode rates. The browser continues to use its existing first-turn, stop, and follow-up controls. The final server launch must serialize model loading with the project's existing single-model ownership rule.

## File and runtime touchpoints

- `crates/engine/src/weights.rs`, `model.rs`: unchanged local inference backend; it does not load Inkling.
- `crates/engine/src/chat.rs`: prompt rendering, prefill/decode timing, and sampling invariants.
- `crates/server/src/worker.rs`, `api.rs`, and `store.rs`: single-owner executor, cancellation, stream events, and persisted turn metrics.
- `crates/web-ui/src/`: existing browser chat transport and rendered transcript. Keep protocol changes additive and preserve stop/follow-up behavior.
- `scripts/` and `spec/inkling-performance/`: launch and benchmark harnesses, acceptance evidence, and task notes. No model weights are stored here.
- Read-only runtime references: `~/.kaplumba/splash-runtime/server-src-9513de3/DEVELOPMENT.md`; packaged Inkling runtime and evidence under `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/`; downloaded Kaplumba snapshot `~/Downloads/kaplumba-main.zip` (tree commit `81107b5`); llama.cpp source comparison in `research/t1c-fork.md`. Do not edit `reference/` or the user's dirty runtime worktree.

## Interfaces, formats, and memory

- Target: `~/Downloads/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (exact pinned bytes).
- DSpark drafter alternative: `~/Downloads/dspark-Inkling-2-Mini-Q8_0.gguf` (exact pinned bytes).
- Splash DFlash2 drafter: reconstruct from its pinned original GGUF/Safetensors source in the local diagnostic cache; verify exact SHA-256 before launch. Never store model weights in the repository.
- Existing UI-to-server stream remains local and single-user; `--splash-url` selects the external backend and exposes only required sampling controls.
- Sampling baseline: temperature `0.7`, top-p `0.95`, top-k `20`, 256 output tokens; seeds `1234`, `31415`, `27182`.
- Prefill inputs: exactly 1,024, 2,048, 8,192, and 16,384 prompt tokens, three independent repeats after model load.
- Memory: operating-system `phys_footprint` measured with `/usr/bin/time -l` on the full model process tree. Report weight residency, expert cache/staging, context/KV, and peak footprint when available; never substitute `ru_maxrss`.
- Context attention: online softmax with O(L) working memory; explicit fixed-size scratch. KV contents stay exact.

## Sequence and dependencies

1. T0: pin the model files and preserve the completed direct-runtime measurements as a rejected candidate record.
2. T1: audit supported runtime/model paths and choose the integration boundary. Complete; the user selected Splash after llama.cpp missed the speed gates by a wide margin.
3. T2-A: add an explicit `--splash-url` backend to the existing Rust Studio server. Translate history/settings to Splash's OpenAI streaming API, discover its model ID/readiness/context, persist exact tokenizer IDs and timing, forward deltas, propagate stop/cancel, and reject model swaps while external. Keep the local engine path as the default. Do not add Python runtime or source to Kaplumba.
4. T2-B: rebuild and embed the existing Rust/WASM Studio from `crates/web-ui` into root `dist/`; correct stale Vite build paths and verify a release web-feature binary.
5. T3-A: audit the installed Splash CLI and live memory plan for exact expert-memory controls; record supported RAM/SSD/off modes and restart procedure before trials.
6. T3-B: sweep supported Splash expert-memory settings one model process at a time, recording sampled decode, prompt processing, visible answer content, and OS physical footprint. Keep only exact-weight/KV modes that meet the gates.
7. T3: retain a launch configuration only if Splash exposes a supported exact-weight mode that meets the gates. The runtime source is external; do not fork or patch it under this task.
8. T4: reduce context-related memory with exact KV and bounded online attention; test 1K through 16K.
9. T5: tune sampled verification, expert residency/read-ahead, and prefill only as separate measured changes. Add a new task before each additional hypothesis.
10. T6: run UI integration and complete all acceptance measurements. Update final notes and report any remaining gap honestly.

Each code task depends on a passing T0 baseline, the chosen T1 design, a completed separate worktree, and the preceding task's commit. Only one model process may load at a time. Parallel workers may inspect code or develop disjoint non-GPU changes, but model benchmarks are serialized.

The Rust adapter sends full visible chat history, system prompt, seed, sampler settings, and output limit to Splash's OpenAI-compatible streaming endpoint. It discovers the model ID through `/v1/models`, requires `/status.ready`, and takes the context cap from Splash's reported maximum. It requests reasoning effort `none`, matching the accepted benchmark path and avoiding hidden reasoning consuming Studio's output budget. It parses SSE and forwards each content delta immediately. Use Splash's tokenizer endpoint to persist token IDs. On cancel or dropped Studio stream, close the active response and verify Splash stops generation. Prefer Splash's own measured stream rate when it reports one; otherwise calculate from the visible token stream. Cover health, malformed SSE, HTTP error, zero-token, EOS, cancel, and client-disconnect cases with a mock server before the real Studio test.

## Risks and fallbacks

- The current Kaplumba Rust engine may not support Inkling's MoE architecture or its GGUF tensor layout. If so, document the failing loader path and route through a local existing inference process without adding Python to product code.
- CPU/SSD expert traffic can lower decode speed. Sweep memory limits one at a time, measure read-ahead and stalls, and reject any setting that breaks either speed gate.
- Prefix reuse makes warm follow-up TTFT different from a cold full-prefill rate. Measure all prefill lengths with a fresh prefix, and test prefix reuse separately in multi-turn UI acceptance.
- Sampled speculative decoding must reproduce the exact target distribution. Gate every draft/verification optimization on distribution tests and an exercised rejection path.
- Memory metrics can mislead: Metal pages do not appear in `ru_maxrss`. Use OS physical footprint and record the full command/process tree.
- External source repositories may be absent, stale, or differently licensed. Verify each path and license before reading or porting; no AGPL code is copied without an approved license decision.
- The clean llama.cpp DSpark run did not pass; retain its results as rejected evidence. If Splash still misses a target, add the next measured optimization as a new task; do not lower thresholds or trade answer quality for a result.

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 pinned files | T0 |
| R2 sampled decode baseline and threshold | T0, T5, T6 |
| R3 prefill lengths and threshold | T0, T4, T5, T6 |
| R4 exact CPU and SSD expert offload | T3, T5, T6 |
| R5 exact-KV context memory | T4, T6 |
| R6 existing Studio web flow | T2-A, T2-B, T6 |
| R7 small tested commits and ongoing notes | Every task |
| R8 full end-to-end and serialization | T6 |
