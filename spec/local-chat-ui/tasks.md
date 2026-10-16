# Local chat UI — ordered tasks

Status: implementation in progress. T1–T11, T12a, T12b1–T12b3, and T13 are complete; T12b4 awaits safe GPU capacity.
Do not treat the specification commit as implementation acceptance.

Execute one task at a time. Each task includes production changes and its tests;
split further before editing if a task becomes too large to verify independently.
After each completion, immediately update this checklist and notes and commit
with `spec/local-chat-ui: T<n> ...`. Record the commit via a following bookkeeping
commit (or a unique Git reference) rather than claiming a commit contains its
own hash. Never mark a task complete before checks pass. For coverage claims,
first sabotage the actual branch, observe a diagnosable failure, restore, rerun,
and record evidence. All model runs obey AGENTS.md §10.

- [x] **T1 — Shared protocol and validation.** Files: new
  `crates/chat-protocol/{Cargo.toml,src/lib.rs}`, workspace manifest/lockfile.
  Define settings/defaults, decimal seeds, revisions, run states/errors, API DTOs,
  model capabilities. Test native + wasm compilation and every bound: NaN,
  infinity, zero, extrema, invalid integers, u64 round-trip, runtime top-k limit,
  missing/unknown schema fields. Native tests 6/6 pass; native and Wasm checks
  pass. Deliberately removed runtime top-k ceiling validation; targeted test
  failed (`Ok(())` vs `Err(TopK { limit: 64 })`), then restored and reran.
  Commit: `0051ec6`.
- [x] **T2 — Atomic chat store.** Files: new server crate manifest and
  `crates/server/src/{lib.rs,store.rs}`, protocol persistence records.
  Implement schema, unique IDs, process lock, CRUD, revisions, checkpoints,
  quarantine and recovery. Test Unicode titles, rename/delete/restart, concurrent
  revisions, malformed/unsupported files, orphan temps, rename failure cleanup,
  crash recovery and no resurrection. Native server tests 6/6 pass. Removed the
  rename revision guard temporarily; stale rename test failed, then restored and
  reran. Commit: `3c5cb55`.
- [x] **T3 — Explicit engine turn outcomes and cancellation.** Files:
  `crates/engine/src/chat.rs`, `crates/engine/tests/web_chat_session.rs`.
  Add cancellation checks and structured finalization/IDs/stats for all decode
  branches, per-turn settings snapshots, invalid-KV signaling. GPU tests pass
  on `Gxma-repacked`, covering before/after-prefill stop, mid-decode in both
  paths, callback failure in both paths, immediate EOS and one-token length.
  Model-free engine tests: 149 passed, 2 ignored; multi-turn chat tests: 8
  passed, 4 model tests ignored. Sabotaged callback output-error retention; the
  GPU test failed at `None` vs `Some("closed socket")`, then passed after
  restoration. Commit: `13e0045`.
- [x] **T4 — System prompt and exact-prefix restoration.** Files:
  `crates/engine/src/{chat.rs,tokenizer.rs}`, session tests and template fixtures.
  Add checkpoint-verified system role, chunked prefix replay, template closure,
  penalty-membership extraction, exact admission accounting. Test empty/system
  templates, no-system identity, generated-ID replay, stopped turns,
  switch/edit/regenerate prefixes, incompatible token prefix, exact context fit
  and +1/overflow boundaries. Assert suffix-only prefill after normal turns.
  Store fingerprint comparison remains in T7's server admission path. Tokenizer
  fixtures: 4/4 pass; engine library: 150 passed, 2 ignored; GPU session tests:
  2/2 pass. Negative controls proved the replay branch (skipped replay failed
  at context position 0 vs 24) and checked arithmetic (saturating arithmetic
  failed at usize overflow); restored and reran both. Commit: `79ee776`.
- [x] **T5 — Advanced sampling reference semantics.** Files:
  `crates/engine/src/sampler.rs`, `crates/engine/tests/web_sampling.rs`.
  Implement neutral policy defaults plus CPU min-p/penalty reference and
  validation without changing current callers. Test positive/negative/zero/tied
  logits, repeated-token deduplication, system/template exclusions, generated
  prefix, min-p equality/endpoints, top-p crossing, greedy penalty and fixed
  seed behavior. 7/7 sampler reference tests, 150 engine library tests (+2
  ignored), 4 tokenizer/render fixture tests, and 2/2 forced GPU chat-session
  tests pass. Negative controls for repetition penalty, min-p equality, and
  top-p crossing each produced the expected assertion failure before restoration.
  Implementation commit: `d56afd8`; status bookkeeping follows.
- [x] **T6 — Production GPU sampling policy.** Files:
  `crates/kernels/src/elements.metal`, dispatch bindings as needed,
  `crates/engine/src/{sampler.rs,model.rs,chat.rs}`, sampling tests.
  Read/cite kernel references first. Apply penalty before rank, min-p before
  nucleus, fixed membership buffers and neutral fast path. Test real GPU entry
  points against T5, top-k geometry boundaries, RNG progression and softcap
  ordering. GPU device-sampler suite 7/7 and GPU chat-session suite 2/2 pass;
  engine library 150 passed/2 ignored; sampler references 7/7. Positive penalty,
  min-p, top-p equality and softcap ablation negative controls failed as expected
  and passed after restoration. Interleaved 16-draw medians: neutral 6.064 ms
  (6.049–6.642), advanced 6.131 ms (6.065–6.251). Fixed scratch delta at
  vocab 262,144: 80 KiB. Full physical-footprint measurement is T12; the local
  `/usr/bin/time -l` child result was invalid (see notes). Implementation commit:
  `9d13807`; status bookkeeping follows.
- [x] **T7a — Engine-owner worker.** Files: `crates/server/src/{worker.rs,lib.rs}`,
  server dependencies/tests. Construct and retain `TextModel`, tokenizer and
  `ChatSession` on one dedicated thread; expose status and bounded commands,
  cancellation, turn outcomes and fake-engine seams without moving Metal objects
  into async handlers. Test model startup/failure, busy admission, stop/drain,
  chat switch/replay ownership, channel closure and one active run. Worker tests
  6/6 and full server tests 12/12 pass. Sabotaged the active-run admission gate;
  duplicate-run test failed, restored and passed. Sabotaged slow-client overflow
  handling; test failed (`Ok(258)` vs `Err(SlowConsumer)`), restored and passed.
  Commit: `31c912b`; status bookkeeping follows.
- [x] **T7b — Loopback HTTP API and session checks.** Files:
  `crates/server/src/api.rs`, `crates/server/src/lib.rs`, server tests. Add
  status and chat list/create/read/rename/settings/delete handlers with expected
  revisions, loopback-only binding, Host/Origin checks and same-origin session
  token. Test CRUD, malformed/oversized requests, stale revisions, foreign
  origins/hosts, two tabs and storage errors. API tests 5/5; full server suite
  17/17 passes. Sabotaged Host validation (foreign-host test failed 200 vs 403),
  session-cookie validation (missing-cookie test failed 201 vs 401), and locked
  system prompt validation (update returned 200 vs 409); restored and reran all
  server tests. Commit: `f50c8b3`; status bookkeeping follows.
- [x] **T7c1 — Authenticated WebSocket transport.** Files:
  `crates/chat-protocol/src/lib.rs`, `crates/server/src/{api.rs,worker.rs}` and
  WebSocket tests. Add start/cancel/heartbeat command DTOs and accepted/delta/
  stats/terminal events. Authenticate upgrade with the T7b Host/Origin/session
  rules; order events, apply 256 KiB/16 ms output limits, cancel on close or
  heartbeat timeout. Test command validation, no queue/one active run, sequence
  ordering, stop, disconnect, slow socket and exactly one terminal event using a
  deterministic fake executor. Protocol 8/8 and server 20/20 pass; formatter
  checks pass. Negative controls for sequence enforcement, cancel, heartbeat
  timeout and duplicate terminal all failed as intended, then were restored.
  Commit: `7f7e7be`.
- [x] **T7c2 — Durable run admission and recovery.** Files:
  `crates/server/src/{api.rs,worker.rs,store.rs}`, protocol and tests. Validate
  chat revision/request identity, commit pending user/assistant turn before
  starting generation, reject duplicate IDs with changed payload, checkpoint
  coalesced partials at 500 ms, save terminal revision before sending terminal,
  and retain interrupted/failed partials. Test two tabs, duplicate/stale runs,
  context-bound settings/model rejection rollback, disk failure, crash checkpoint
  recovery and no old-branch loss with deterministic fake engine. Foundation
  commit: `682066e`. Exact assembled-history tokenizer preflight now runs on the
  model-owner thread before the first durable write, and validated pending user
  token IDs are saved with the turn. The fake-executor admission test verifies
  rejection leaves the chat unchanged; production tokenizer execution is
  covered by the later single-model acceptance run. Protocol 8/8 and server
  28/28 pass; scoped formatter and whitespace checks pass. Bypassing the
  validation hook made the context rejection test receive a run event and fail;
  restored and reran. Commit: `e3e6287`.
- [x] **T7d — CLI serve launch and model check.** Files:
  `crates/cli/src/{args.rs,main.rs}`, CLI manifest, server integration tests.
  Parse `--serve`/`--port`; branch before stdin reading/model loading, reject
  conflicts, start service, preserve normal modes and propagate exit 75. Test
  parser/mode matrix and no-web feature compilation pass: CLI tests 23/23 with
  default features and 23/23 with `--no-default-features`. The service checks
  model readiness in `/api/v1/status` and propagates the engine's GPU-busy
  result to the CLI's exit-75 path. Real model conversation remains part of
  acceptance; current `gpuq status` reports only 1.8 GiB top-unused and 1220
  MiB swap, so no model was loaded. Commit: `19172b0`.
- [x] **T8 — Yew build and initial dark shell.** Files:
  `crates/web-ui/{Cargo.toml,index.html,Trunk.toml,src/main.rs,src/app.rs,styles/**}`,
  workspace configuration. Add Yew CSR, no engine dependencies in Wasm, a wide
  saved-chat sidebar, compact title bar, centered empty composer, on-demand
  sampling panel/mobile drawers, and model/status/error placeholders. Compile
  Wasm and test drawer focus/keyboard/viewport layout at 1920/768/360 px,
  dark-only palette, offline assets, no Node/JS framework. Browser checks passed:
  no horizontal overflow at all three widths, `color-scheme: dark`, no foreign
  asset requests, settings dialog receives focus, Tab is trapped and Escape
  closes. Sabotaged the Tab guard; browser assertion failed (`trapped: false`),
  restored it and reran successfully. `cargo fmt`, Wasm check, native UI tests,
  Trunk release build, and `git diff --check` pass. Commit: `6a39a7f`.
- [x] **T9 — Safe transcript rendering.** Files:
  `crates/web-ui/src/{markdown.rs,components/transcript.rs}`, frontend dependencies,
  browser/Rust fixtures. Add Rust Markdown/highlighter, message/code copy,
  cached finished messages, incremental output and scroll intent. Test malformed
  fences, Unicode, HTML/scripts/unsafe links, unknown languages, clipboard
  failure state, bottom-follow versus manual scroll. Rust UI tests pass (15/15),
  with Wasm check and Trunk release build. Safe-link negative control inverted
  the URL allowlist; the link scheme test failed at HTTPS acceptance, then
  passed after restoration. Browser test confirmed clipboard denial shows
  “Clipboard unavailable” and code copy renders all source including trailing
  punctuation/newline. A browser check found the syntax highlighter dropped the
  final plain-text segment; deleting the tail flush made the new source-preserve
  test fail (`left` ended after the string, `right` included `); }\n`); restored
  and reran. Initial commit: `eff0777`; follow-up correction: `f1a22d9`.
- [x] **T10a — Browser chat and live transport foundation.** Files:
  `crates/web-ui/src/{transport.rs,state.rs,components/{composer,settings,transcript}.rs,app.rs}`,
  `crates/server/examples/mock_web.rs`.
  Establish session cookie; load model status and chats; create/select a chat;
  wire IME-safe multiline composer, seven sampling controls, settings save/reset,
  WebSocket start/delta/terminal, stop and metrics. Native UI tests 15/15, Wasm
  check, Trunk release build, example check, and browser fake-engine flow passed.
  Browser verified Unicode send, streamed Markdown/code, durable completion and
  stop, settings persistence/reset/in-generation edit, invalid seed, clipboard
  denial state, and 360 px drawer behavior. Commit: `09fedf0`.
- [x] **T10b — Transport and sampling boundary hardening.** Files:
  `crates/web-ui/src/{transport.rs,state.rs,components/settings.rs,components/transcript.rs,app.rs}`.
  Harden sequence rejection, duplicate-send guard, decimal seed handling, model
  readiness, context/transport errors, settings edits during generation, and
  stop/disconnect recovery. Test every numeric bound, per-chat defaults/saves,
  socket loss, late events, unavailable metrics and context errors. Shared
  numeric-bound tests cover NaN/ranges/device top-k/context/decimal-u64; composer
  tests cover 64 KiB exact/over-limit UTF-8 bytes; browser confirmed context error
  preserves the draft. Negative controls: IME submit predicate failed on normal
  Enter after inversion; sequence test failed on an overlapping range; message
  boundary test failed at exactly 64 KiB; sampling test failed when shared
  validation was bypassed. Restored each control. Browser context error preserves
  the draft; Chrome network emulation did not reliably terminate the in-flight
  socket, so disconnect recovery still needs deterministic browser verification
  in T12. Implementation commit: `8005113`.
- [x] **T11a — Saved-chat actions and safe navigation.** Files:
  `crates/web-ui/src/{transport.rs,state.rs,components/sidebar.rs,app.rs}`,
  `crates/server/examples/mock_web.rs` (slower deterministic stream for the
  cancel-before-navigation browser check).
  Connect new/select/rename/delete and stale-revision refresh. Cancel and await
  active generation before switching, creating or deleting; confirm deletion;
  preserve current view on mutation failures. Browser fake-engine verified
  rename, delete, select, cancel-save-switch and cancel-save-delete. Server tests
  passed 28/28; UI tests 17/17, Wasm check and Trunk release build passed.
  Commit: `fdc14bb`.
- [x] **T11b — Edit, regenerate, and recovery actions.** Files:
  `crates/web-ui/src/{state.rs,components/transcript.rs,app.rs}` and server only
  if current protocol action semantics require correction. Add user-message
  edit-and-resend and assistant regenerate controls, tail-removal confirmation,
  interrupted-turn recovery, model fingerprint mismatch handling, and retained
  history on admission failures. Test older-turn edit/regenerate, locked system
  prompt, rejection preserving draft/history, interrupted and restart recovery.
  Browser verified branch replacement/regeneration, confirmation, context
  rejection preserving draft/history and stopped-turn recovery. UI tests 19/19,
  Wasm check and Trunk release build pass; server tests 28/28. Commit: `f76b2a5`.
- [x] **T12a — Resident KV continuity.** Files:
  `crates/engine/src/chat.rs`, `crates/server/src/worker.rs`, engine/server tests,
  `spec/local-chat-ui/{plan.md,tasks.md,implementation_notes.md}`. Keep one
  executor-owned transcript/cache identity across requests. Reuse the existing
  KV cache only for a same-chat Send with an unchanged exact prefix and valid
  cache; reset and replay exact stored IDs on chat switch, edit, regenerate,
  invalid cache, or interrupted turn. Test reuse versus rebuild through a
  deterministic seam and prove normal second turns do not call cache reset or
  prefix replay. Deterministic reset/reuse seams passed with negative controls;
  real GPU continuation remains part of T12b and obeys `gpuq`. Commit: `bf9a52a`.
- [x] **T12b1 — Embed and serve web assets.** Files:
  `crates/cli/Cargo.toml`, `crates/server/{Cargo.toml,build.rs,src/assets.rs,src/api.rs}`.
  Add feature-gated generated asset mapping, same-origin SPA/static routes and
  MIME handling; missing/empty `dist/` gives an actionable build failure. Plain
  CLI and server builds without embedded-assets must remain independent of Trunk
  and `dist/`. Test release web build, plain CLI build, unknown asset, MIME, and
  missing-assets failure with an observed negative control. Commit: `ba02bed`.
- [x] **T12b2 — Reproducible build and launch docs.** Files:
  `scripts/{build-web,check-web}`, `crates/web-ui/README.md`.
  Add repeatable Trunk build and model-free checks, document prerequisites and
  `kaplumba --serve` launch. Verify a clean release package contains the built
  UI and serves offline. Build/check workflow passed. Commit: `fa52cf4`.
- [x] **T12b3 — Browser evidence.** Files:
  `crates/server/examples/webdriver_smoke.rs`, `scripts/browser-smoke`,
  `spec/local-chat-ui/implementation_notes.md`, evidence/checklists. Exercise
  the fake-engine app at desktop/tablet/mobile,
  capture screenshots and test socket loss. Negative control removed the
  disconnect busy-state reset and failed on the visible Stop control; restored
  and passed. Commit: `75f6fd1`.
- [ ] **T12b4 — Real-model and performance acceptance.** Files:
  acceptance checklist and `spec/local-chat-ui/implementation_notes.md`. Check
  `gpuq status` first and proceed only with at least 14 GiB unused. Verify
  incremental second-turn KV continuation and record interleaved TTFT/tg/s/pp/s/
  phys_footprint numbers. If memory remains below the gate, record the measured
  state and leave this task pending until a safe run is possible. After browser
  process cleanup, status was 1.5 GiB top-unused and 1100 MiB swap. Commit: pending.

- [x] **T13 — Align the existing chat page to Unsloth Studio.** Files:
  `crates/web-ui/src/app.rs`, `crates/web-ui/styles/app.css`, and this spec
  folder. Replace the Claude-like serif welcome, wide custom sidebar, and
  invented workspace footer with the
  inspected Unsloth Studio chat structure and restrained dark visual language.
  Keep Kaplumba identity, current Rust/Yew API wiring, and the explicitly
  scoped chat/sampling features. Do not copy source, CSS, logos, or images.
  Confirmed the model identity and sampling entry point remain in the top bar;
  `TRUNK_BIN=/tmp/kaplumba-toolchain/bin/trunk scripts/build-web`,
  `cargo build --release -p kaplumba-cli --features web`, and `git diff --check`
  passed. Browser comparison was not rerun. Implementation commit:
  `b8272c2`; checklist/notes commit: pending.

## Draft bookkeeping

- [x] **D0 — Draft specification only.** Files: the four Markdown documents in
  this folder. Confirmed scope and Yew amendment, reviewed source touchpoints,
  requirement mapping and pending implementation status; staged whitespace check
  passed. Commit: `ba3da03`. No application tests were run for documentation.

Implementation tasks T1–T11, T12a–T12b3, and T13 are complete. T12b4 remains open
until a safe real-model run can demonstrate incremental continuation and
performance acceptance. D0 records the original draft only.
