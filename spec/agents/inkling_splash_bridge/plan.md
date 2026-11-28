# Plan

## Architecture and data flow

`kaplumba --serve --model <pinned-target.gguf> --splash-url http://127.0.0.1:<port>` creates a Splash executor instead of loading the local Rust engine. Studio continues to connect to Kaplumba's existing WebSocket. The executor sends the stored transcript and sampler settings to Splash `/v1/chat/completions` with `stream: true`; SSE content becomes `WorkerEvent::Delta`, and final tokenization/usage becomes the existing checkpoint/stat events. The executor closes the response on cancel. The external Splash service owns all model state and is started separately by the coordinator.

## File touchpoints

- `crates/server/src/splash_executor.rs`: endpoint adapter, status, transcript/sampler mapping, SSE parsing, tokenization, chunk decoding, and mock-server tests.
- `crates/server/src/lib.rs`: export the new executor module.
- `crates/server/src/api.rs`: reject model load/swap and unload operations while the configured backend is external Splash.
- `crates/server/build.rs` and `scripts/build-web`: package the existing Rust/WASM Studio output from repository-root `dist/`; the old paths point to a removed React/Vite tree and currently prevent building the UI.
- `crates/server/Cargo.toml` and `Cargo.lock`: no new HTTP dependency is required; use a small synchronous HTTP/1.1 client on the existing model-owner thread.
- `crates/cli/src/args.rs`: parse and validate `--splash-url` (only with `--serve`).
- `crates/cli/src/main.rs`: pass Splash URL into serve dispatch without changing normal/local backend behavior.
- `crates/cli/src/serve.rs`: construct remote Splash model status/worker when configured; retain existing engine load otherwise.
- `spec/agents/inkling_splash_bridge/tasks.md`, `implementation_notes.md`: update statuses and record tests; parent task/status changes are done later by coordinator.

## Interfaces

- Splash API base URL is explicit and local; append `/v1/chat/completions`, `/tokenize`, `/status`, and `/v1/models` without double slashes. Discover the exact completion model ID from `/v1/models`; do not guess it from the GGUF filename or `/status` display label.
- Input messages are converted from the current `ChatRecord`; omit the pending empty assistant placeholder and include the system prompt only when non-empty.
- Send `temperature`, `top_p`, `top_k`, `min_p`, repetition penalty, `seed`, `max_tokens`, and `reasoning_effort: "none"`; request usage in the final stream event. Studio does not have a separate hidden-reasoning channel, and the accepted 256-token benchmark uses no reasoning.
- Report TTFT at the first rendered content delta. Prefer Splash's `metrics.request_latency.stream_tokens_per_second` for decode throughput; fall back to usage-token count over the first-to-last rendered-delta window. Exclude tokenizer work after the stream.
- Stream chunks must be parsed independent of TCP read boundaries. `[DONE]` is required for successful completion. HTTP errors, SSE `error`, malformed JSON, or EOF without `[DONE]` fail the worker.
- Tokenizer response must supply integer `tokens`; use returned IDs for user content and completed assistant text.
- Require `/status` to report `ready: true` and take the context limit from its `maximum_context_tokens` field before exposing the backend as ready.
- Cancellation is observed while reading events and closes the response before returning `WorkerError::Cancelled`.

## Sequencing

1. Implement and test request/SSE/tokenizer helpers in the new server module.
2. Implement `EngineExecutor` and status reporting.
3. Add CLI option and branch server startup; keep local engine path unchanged.
4. Fix the Studio asset build path and build the existing UI.
5. Add local mock HTTP tests for stream events/settings/history/usage/error/cancellation and model swap rejection; sabotage the SSE guard before handoff.
6. Coordinator reviews and commits; coordinator alone loads Splash and runs actual Studio/browser acceptance.

## Risks and fallbacks

- Splash may not support a particular sampler extension or final usage field. The adapter must fail visibly and report the unsupported field; do not silently remove sampler options.
- Disconnect propagation depends on Splash cancelling after the client closes its response. Test with a mock first; coordinator confirms actual stop in the browser.
- Splash tokenization may operate only on plain content, not the chat template. Persist actual IDs returned by the tokenizer, while allowing Splash itself to enforce its full context limit.
- Avoid holding a response body after cancellation and avoid any extra queue on the token hot path.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| R1 explicit backend and local default | T1 |
| R2 history/settings and streaming | T1 |
| R3 usage, token IDs, errors, cancellation | T1 |
| R4 offline branch coverage and sabotage | T1 |
| R5 Studio compatibility | T1 code; coordinator T2 browser acceptance |
