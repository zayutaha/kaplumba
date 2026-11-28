# Implementation notes

## Handover

- Implemented explicit `--splash-url`, a Splash executor, tokenization calls, OpenAI-compatible completion payload, incremental SSE framing, and CLI dispatch. The local path remains selected when the option is absent.
- Splash mode treats `--model` as a single pinned GGUF file, fingerprints its bytes, uses the remote tokenizer, and does not call the local Gemma model loader. It performs a `/status` handshake before serving so startup errors are visible and initial model status is ready only after the endpoint responds.
- HTTP transport is a small synchronous HTTP/1.1 implementation over `TcpStream`; it supports plain `http://`, fixed-length request/response bodies, connection-close responses, and chunked completion streams. TLS is not implemented.
- `EngineExecutor::validate` fills exact user token IDs before durable admission; `execute` tokenizes generated assistant text before emitting final IDs. A missing/non-integer tokenizer `tokens` array fails the worker.
- The task-owned file list excludes `crates/server/src/api.rs` and `worker.rs`. Consequently the existing local model-swap API handler remains as-is and has not been specialized for Splash. Coordinator review must decide whether to add an API capability gate in a separately scoped change.
- Completion transport and SSE tests are not yet the full requested mock matrix: tokenizer/status mock coverage, parser boundary/multiple-event coverage, and chunk decoding are present, but cancellation/disconnect and full request/settings/history wire assertions remain unverified.

## Commands and results

- `cargo fmt --all` — passed.
- `CARGO_TARGET_DIR=/tmp/target-inkling-splash-bridge cargo check --offline -p kaplumba-server` — passed.
- `CARGO_TARGET_DIR=/tmp/target-inkling-splash-bridge cargo test --offline -p kaplumba-server splash_executor -- --nocapture` — passed after restoring sabotage; includes tokenizer mock, SSE parser, and chunk decoder tests.
- `CARGO_TARGET_DIR=/tmp/target-inkling-splash-bridge cargo test --offline -p kaplumba-cli args::tests -- --nocapture` — 10 passed.
- `CARGO_TARGET_DIR=/tmp/target-inkling-splash-bridge cargo fmt --all -- --check` — passed.
- SSE guard sabotage: changed blank-line event guard to always false. `cargo test --offline -p kaplumba-server sse_parser_handles_boundaries_and_multiple_deltas -- --nocapture` failed as expected (`left: 0`, `right: 3`); restored guard and reran the focused suite successfully.
- `CARGO_TARGET_DIR=/tmp/target-inkling-splash-bridge cargo test --offline -p kaplumba-cli --features web --no-run` — blocked by `crates/server/build.rs`, which requires `web/chat-ui/dist`; no browser/build tool was run.
- At worker handoff, no model, Splash service, network-dependent test, or browser was started; the changes were left uncommitted and unstaged.

## Coordinator review additions — 2026-11-28

- Splash returns the API model ID from `GET /v1/models` (`local/inkling-2-mini`); its `/status` model field is not a reliable completion ID. Passing the GGUF display filename to `/v1/chat/completions` produced HTTP 404/model_not_found. The executor now discovers the first ID and validates `/status.ready` plus `maximum_context_tokens`.
- A real Studio browser pass on the packaged Splash 1.7.3 runtime rendered `Paris`, then `France`, and Stop showed `Stopped`; Splash status counters recorded one cancelled request. Transcript persisted and reloaded through the existing chat route.
- Splash's default reasoning effort consumed all 4096 output tokens on a follow-up and returned no visible content. The executor now uses `reasoning_effort: "none"`, matching the Splash sampled benchmark harness; this allows the same Studio to display plain chat answers. The benchmark effort is explicitly fixed in both the agent and parent specs.
- The first metrics implementation derived tok/s from post-stream tokenizer time and yielded absurd rates (e.g. 17,603 tok/s). It now prefers Splash's `metrics.request_latency.stream_tokens_per_second` and falls back to first/last visible delta timing. Unit coverage asserts the service-reported rate is forwarded.
- Splash reported `maximum_context_tokens: 16384`; the API had initially advertised 32768. `/status` now supplies the exposed context limit.
- Offline checks after review additions: `cargo test --offline -p kaplumba-server --lib` (48 passed), `cargo test --offline -p kaplumba-cli args::tests` (10 passed), `cargo fmt --all -- --check`, and `git diff --check`.
- The old web build script targeted a removed `web/chat-ui` Vite app. The actual UI is Rust/WASM in `crates/web-ui`, with Trunk output configured for repository-root `dist/`; build-path changes are tracked as T1-B separately.
- Smoke rates were variable (e.g. 59.8 and 68.1 tok/s for short outputs; 93.6–117 tok/s on longer generated runs). These are observations, not the 3-seed × 3-prompt acceptance matrix. The 60 tok/s gate and 1000 prompt tok/s gate are not yet demonstrated.
- T1-A committed as `ee833d9b` (`spec/agents/inkling-splash-bridge: T1-A Studio adapter`).
- Trunk path correction: `trunk 0.22.2` requires rustc 1.96.1, while this machine has rustc 1.95.0-nightly. Installed `trunk 0.22.0-beta.1`, which builds the wasm target here. `scripts/build-web` sets `NO_COLOR=true` because this environment has `NO_COLOR=1` and Trunk otherwise parses `1` as an invalid boolean.
- T1-B commands passed: `scripts/build-web`; `CARGO_TARGET_DIR=/tmp/target-inkling-root cargo build --offline --release -p kaplumba-cli --features web`. The built Studio was then exercised by the coordinator's browser test.
- T1-B committed as `fbc9b86d` (`spec/agents/inkling-splash-bridge: T1-B build Studio UI`).
