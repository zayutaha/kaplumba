# Local chat UI — handover notes

## 2026-10-15 — Draft scope and evidence

User requested cloning Unsloth Studio into `/tmp`, inspecting the main chat page,
and drafting a stripped-down chat specification only. Interview completed through
question cards; user explicitly authorized drafting. During drafting user added:
“Could you write it in rust too? Like yew? (like ammend the spec)”. Specification
and plan therefore require Yew/Rust frontend, Rust server, Wasm/Trunk packaging,
CSS and generated browser glue; no React/TypeScript/Node application stack.

Confirmed: local browser, original implementation with Kaplumba branding, saved
sidebar with new/rename/delete, startup-selected model, all seven sampling
controls, CLI defaults per chat/next response, neutral min-p 0/penalty 1,
system prompt locked after first message, copy/stop/regenerate/edit-and-resend,
Markdown/highlighting/mobile/dark only, context/TTFT/tg/s status, reject overflow,
stop/save on refresh/disconnect/switch, server files in `~/.kaplumba/chats`, manual
deletion. Penalty membership is distinct content tokens across retained user/
assistant history. User authorized selection/documentation of technical details.

### Upstream inspected

Clone: `/tmp/kaplumba-unsloth-studio`, upstream
`https://github.com/unslothai/unsloth.git`, shallow HEAD
`59ab069b54118cb6971ce79ad3dddce0029a83a4`. Clone is ephemeral; re-clone if absent.
No upstream code/assets were copied into this repository. Relevant source under
that clone (line numbers at pinned HEAD):

- `studio/frontend/src/features/chat/chat-page.tsx:4720`: model selector/header;
  `:4843`: context usage; `:5029`: right settings panel. Retain structure/status;
  replace model management with static startup model identity.
- `studio/frontend/src/features/chat/thread-sidebar.tsx:104`: saved-thread
  component and rename/delete handling. Exclude comparison/export/organization.
- `studio/frontend/src/components/assistant-ui/thread.tsx:2051`: transcript;
  `:2634`: scroll-to-bottom; `:2716`: welcome; `:2851`: composer;
  `:8262`: assistant rendering; `:9116`: user rendering.
- `studio/frontend/src/features/chat/chat-settings-sheet.tsx:1479`: system
  prompt section; `:1542`: Sampling section; `:1549`: temperature; `:1560`:
  top-p; `:1572`: top-k; `:1610`: min-p; `:1625`: repetition penalty.
  Upstream top-k 0 means off; Kaplumba must reject zero instead.
- `studio/frontend/src/index.css:448`: dark palette, elevated sidebar/cards,
  muted text, rounded controls. Original implementation should reproduce the
  overall hierarchy, not copy styles/assets.
- `studio/LICENSE.AGPL-3.0:1` and chat source SPDX headers: Studio is marked
  AGPL-3.0-only. User chose original implementation from the visual reference.

Inspection was source-based. Unsloth was not installed/launched; no runtime
screenshots or pixel equivalence are claimed. No model was loaded for drafting.
Primary project URL: https://github.com/unslothai/unsloth/tree/59ab069b54118cb6971ce79ad3dddce0029a83a4/studio

### Current Kaplumba facts that constrain implementation

- Root workspace contains engine/kernels/CLI, with no frontend/server currently.
  `crates/cli/src/main.rs` owns initial load and chooses interactive chat before
  reading stdin. Server mode must branch before both that heuristic and load.
- `crates/cli/src/args.rs:22`: temperature 1, top-k 64, top-p .95; max output
  4096. `crates/engine/src/generate.rs:35`: context 32768. Old chat spec's 8192
  values are stale and must not be reused.
- `crates/engine/src/chat.rs:200`: ChatSession borrows model/tokenizer, owns
  sampler/config/history. `:348`: blocking `turn` callback only yields text.
  No structured stop/replay or per-turn settings API exists yet.
- `crates/engine/src/chat.rs:716`: completed turns are recorded only at the end;
  callback error is converted into a tokenizer error near file end. This is
  insufficient for promised partial-save behavior; T3 must repair it explicitly.
- `crates/engine/src/sampler.rs:446`: CPU sampler currently applies temperature,
  top-k/top-p but no min-p or repetition penalty. Public struct literals are
  widespread; use a neutral extension wrapper where feasible.
- `crates/engine/src/sampler.rs:285`: global device ceiling 1024; actual limit
  uses vocabulary-dependent staging geometry. Advertise the computed limit.
- `crates/kernels/src/elements.metal:846`, `:942`: production top-k/draw kernels.
  Penalty must precede candidate ranking. Tests calling a CPU-only entry point
  do not prove these GPU branches execute.
- `crates/engine/src/tokenizer.rs:95`: existing prompt template has no system
  role; `:127`: content encoder. Empty-system rendering must remain identical;
  non-empty-system behavior needs checkpoint-template fixtures.
- No upstream kernel implementation was adopted. Before T6, read actual
  available references and log citations and positive/negative A/B measurements
  per AGENTS.md §7. Do not assume ephemeral references still exist.

### T1 — protocol types (2026-10-15)

Added target-neutral serde DTOs and settings validation in
`crates/chat-protocol`. Seed stays decimal text on the wire and is parsed to
`u64` only after checking every byte is an ASCII digit. Numeric validation
rejects NaN/infinities before range comparisons. Model-specific top-k and
context limits are passed to validation at runtime. Chat schema version is
strict; unknown fields are rejected. Added stable title validation counting
Unicode scalar values.

Commands and results:

```sh
cargo test -p kaplumba-chat-protocol                # 6 passed
cargo check -p kaplumba-chat-protocol               # passed
rustup target add wasm32-unknown-unknown            # installed
cargo check -p kaplumba-chat-protocol --target wasm32-unknown-unknown # passed
cargo fmt --manifest-path crates/chat-protocol/Cargo.toml -- --check # passed
```

Negative control: temporarily changed top-k validation from
`top_k == 0 || top_k > top_k_limit` to `top_k == 0`. The focused test failed
with `Ok(())` where `Err(TopK { limit: 64 })` was expected. Restored validation;
all six tests and the Wasm check passed again. Initial first run also caught a
bad test fixture (`2.0 + f32::EPSILON` rounds to 2.0); changed to 2.0001.
Workspace-wide `cargo fmt --all --check` reports extensive pre-existing format
deltas across unrelated files, so checked formatting only for the new crate.
Commit: `0051ec6`.

### T2 — atomic chat store (2026-10-15)

Added `kaplumba-server` as a native crate and `ChatStore` with per-directory
nonblocking `flock`, UUID filenames, schema/title checks, strict JSON decoding,
list ordering, optimistic revision checks, rename/delete, atomic temp + file
sync + rename + directory sync, restart temp cleanup, malformed/unsupported
quarantine, and Running/Pending → Interrupted recovery. `append_message` derives
the default title from the first nonblank message (whitespace collapsed, 60
Unicode scalars); manual names remain marked as user-set. A failed rename keeps
the old destination and removes the temporary file.

Validation: `cargo test -p kaplumba-server` — 6 passed; `cargo fmt -p
kaplumba-server -- --check`, protocol format check and `git diff --check` passed.
Sabotage: removed the stale revision check in `rename`; focused CRUD test failed
at the stale rename assertion, then restored and all 6 tests passed.

Known T2 boundary: filesystem sync/rename failure is tested by making the target
path a directory, but fsync/disk-full failures are not fault-injected. Store
recovery is called while the process lock is held. ChatRecord content is not
limited by a custom size cap yet; server admission must bound request sizes.
Commit: `3c5cb55`.

### T3 — explicit turn outcomes and cooperative cancellation

Added `ChatSession::turn_controlled`, preserving `turn` as a compatibility
wrapper. Outcomes carry visible partial reply, exact assistant token IDs, status,
TTFT/decode statistics and KV validity. Cancellation is checked before and
after prefill and between decode submissions. Submitted pipeline work is drained
before finalization. Stop after prefill records a partial turn, resets cache and
marks it invalid; subsequent calls return `KvCacheInvalid` until T4 implements
exact prefix restoration. A stop before prefill leaves the engine transcript
untouched. `ChatMessage` stores assistant token IDs for replay.

Added ignored GPU integration tests for prefill cancellation and cancellation
in both pipelined and barrier decode. The test checks partial token retention,
cache invalidation, and refusal to continue on stale KV. Both are intentionally
ignored by ordinary test runs and load the configured checkpoint. The first
forced run used a stale default path (`.../Gxma/Gxma`) and failed before loading;
the actual local checkpoint is `~/.kaplumba/models/Gxma-repacked`. After the user
explicitly instructed “just force load it”, both tests passed via
`scripts/gpuq try -- env KAPLUMBA_TEST_MODEL=/Users/zayaantaha/.kaplumba/models/Gxma-repacked cargo test -p kaplumba-engine --release --test web_chat_session -- --ignored --test-threads=1`
(2 passed, 0 failed; 6.08 s). This verifies prefill cancellation and stop/drain
on both pipeline and barrier paths. Before the run, `gpuq status` reported 1.4
GiB top-unused and 1741 MiB swap; after it, 0.5 GiB top-unused and the same swap.
`cargo check -p kaplumba-engine`,
`cargo test -p kaplumba-engine --lib` (148 passed, 2 ignored), and existing
`cargo test -p kaplumba-engine --test multi_turn_chat` (8 passed, 4 model tests
ignored) passed. `web_chat_session --no-run` compiled.

The first cancellation implementation reset the cache but reported it valid;
review caught that a generated token may not yet have been fed into the KV state.
Outcome now reports invalid and the session refuses continuation, leaving replay
to T4. The loaded model confirms the cancellation/drain branch.

### T3 — completion update

Added `ChatSession::set_sampling_config`: validates the update before mutation,
preserves the sampler RNG stream, and switches greedy mode from the new
temperature. Each controlled turn includes the configuration in `TurnOutcome`;
the synchronous `&mut self` turn means this snapshot cannot change mid-turn.
Legacy `turn` keeps returning a callback error, while `turn_controlled` returns
the retained partial response, token IDs, output error, and invalid-KV status.
Callback failure resets the model cache before return, so callers must restore
the stored prefix before another turn.

GPU cancellation integration now checks stop before and immediately after
prefill, settings snapshots, stream callback failures in pipeline and barrier
paths, immediate EOS, and one-token length completion. Run command:

```sh
scripts/gpuq try -- env KAPLUMBA_TEST_MODEL=/Users/zayaantaha/.kaplumba/models/Gxma-repacked cargo test -p kaplumba-engine --release --test web_chat_session -- --ignored --test-threads=1
```

Result: 2 passed in 7.12 s (later focused callback-path rerun: 1 passed in
4.45 s). Negative control set the pipeline callback outcome's `output_error` to
`None`; the focused GPU test failed with `None` vs `Some("closed socket")` at
`web_chat_session.rs:126`. Restored the field and reran: passed. Sampler
reconfiguration negative control reset RNG state to zero; its unit test failed
with `left: 0`, `right: 73`; restored and reran: passed. `cargo test -p
kaplumba-engine --lib`: 149 passed, 2 ignored. `cargo test -p kaplumba-engine
--test multi_turn_chat`: 8 passed, 4 ignored. No model process remains running.

### T4 — system prompt and exact-prefix restoration

`GemmaTokenizer` retains added special-token IDs so content membership can
exclude control/media tokens without repeatedly cloning tokenizer metadata.
`render_first_turn_with_system` emits the checkpoint's leading system role and
delegates empty prompts to the original `encode_prompt` path. Chat messages now
retain each user delta's exact token IDs and content-only token IDs; assistant
IDs remain the exact generated sequence. The system prompt is trimmed, can be
changed before the first recorded turn, and is locked afterward. Full reset
clears the transcript and unlocks the retained system prompt.

`restore_prefix` prechecks exact context length, resets KV, then feeds retained
message token IDs in 128-token chunks. A failed replay resets KV and leaves the
cache invalid. `turn_controlled` runs this replay once automatically before
continuing after stop/callback failure or chat replacement. Normal continuation
still prefills only the next-turn suffix. Transcript replacement validates
role pairs, rendered user token IDs, content token IDs, vocabulary bounds and
context fit before replacing the active chat. Store-level model/tokenizer
fingerprint comparison remains required in T7 before calling this API.
`truncate_after_turn` supports edit/regenerate by retaining the prefix and
reissuing the selected user text. Session timing totals are recomputed from the
kept in-memory turn stats; importing saved timing totals is a server concern.
T4 implementation commit: `79ee776`.

Validation: `cargo test -p kaplumba-engine --lib` — 150 passed, 2 ignored;
`chat_render` with `KAPLUMBA_TEST_MODEL=~/.kaplumba/models/Gxma-repacked` — 4/4;
`web_chat_session` via `scripts/gpuq try --` — 2/2, including system lock,
partial-token replay, chat replacement, edit/regenerate, immediate EOS, one-token
length and suffix-only follow-up prefill. Negative control skipped replay; GPU
test failed at expected position 24 vs 0. Restored and reran the focused test —
passed. Context arithmetic negative control changed checked addition to
saturating; `context_limit_boundary` failed at `usize::MAX + 1`, then passed
after restoration. No model process remains running.

### Draft technical choices and limits

Selected port 3000/loopback, Yew CSR/Trunk, Axum/Tokio, shared Rust serde types,
optional CLI web feature, original CSS/system fonts, WebSocket-owned generation,
atomic JSON per chat with process lock and revisions, 500 ms checkpoints,
16 ms text batching/256 KiB output budget, ten-second dead-connection detection.
These are specified design choices, not measured implementations. Browser
application code stays Rust; Trunk/wasm-bindgen generated JS glue is allowed.

Plain CLI builds must avoid web build prerequisites. Wasm crate must never
depend on native Metal/server crates. Highlighter compatibility is an early
implementation risk; choose a Rust-only solution and record actual pinned
versions. Official references checked:
https://yew.rs/docs/getting-started/introduction and
https://docs.rs/pulldown-cmark/latest/pulldown_cmark/ .

On stop, invalidate uncertain KV state and rebuild once instead of inventing
cache rollback. Replay stored generated IDs, not re-encoded visible text.
Only active-chat normal continuation uses suffix-only prefill. OS physical
footprint must be measured via `/usr/bin/time -l`; engine resident-pages metrics
are not the GPU memory footprint. Cancellation cannot interrupt already
submitted GPU work; all checks and documentation must say so.

### Commands performed / validation status

```sh
git clone --depth 1 https://github.com/unslothai/unsloth.git /tmp/kaplumba-unsloth-studio
git -C /tmp/kaplumba-unsloth-studio rev-parse HEAD
git status --short
```

Read upstream source with `rg` and `sed`; T1–T5 have also been implemented and
tested as detailed above. T6–T12 remain pending.

Unrelated work was already dirty during inspection, including
`crates/kernels/src/linear_repacked.metal`,
`crates/engine/tests/fused_mlp_quad_words.rs`, and files under
`spec/prefill-12k-20k-exact-research/`. Preserve it and stage only this spec folder.

Documentation commits: `ba3da03` — initial draft; `6676f2d` — D0 bookkeeping.
T1 implementation commit: `0051ec6`; T2 implementation commit: `3c5cb55`;
T3 implementation commit: `13e0045`.

### T5 — advanced sampler reference semantics

Added `AdvancedSamplerConfig` (`min_p`, `repetition_penalty`) separately from
`SamplerConfig`, preserving existing struct literals and neutral call paths.
Added CPU penalty/min-p/nucleus reference functions, with ordering defined as
penalty → existing top-k ordering → min-p → top-p. Greedy sampling applies the
penalty before argmax and does not advance RNG state. Chat turns snapshot the
advanced settings and construct penalty membership from visible user/generated
content only; tokenizer special/media IDs are excluded. Non-neutral settings
currently force the barrier/CPU decode fallback pending T6 GPU implementation.

Validation: `web_sampling` 7/7; engine library 150 passed/2 ignored;
`chat_render` 4/4 with `KAPLUMBA_TEST_MODEL`; `tokenizer_sampler` 2 passed/3
ignored; forced `web_chat_session --ignored` 2/2. The `gpuq status` readings
before forced runs were 0.5 and 0.8 GiB top-unused with 1693 MiB swap; no second
model process ran. Sabotage evidence: penalty `/=`→`*=`, min-p `>=`→`>`, and
nucleus `>=`→`>` each caused their targeted regression to fail with a value
mismatch; source restored and focused tests passed. An initial nucleus test did
not fail for the equality sabotage, so its threshold was corrected to an exact
0.5 cumulative boundary before the failure was recorded.

### T6 — production GPU sampling policy

Advanced policy now runs on the existing device sampler path. The Metal top-k
stage applies sign-aware repetition penalty before candidate ranking; packed
candidates now preserve a sortable f32 key and token ID. The draw stage applies
min-p against the maximum-relative softmax weight before top-p and inverse-CDF.
Per-turn membership and excluded-token bitmaps are fixed-size scratch buffers;
generated tokens update membership in the draw kernel. Neutral settings keep the
existing behavior, and greedy settings continue to use the existing argmax path.

Reference review before kernel edits: `reference/omlx/omlx/utils/sampling.py:25-75`
contains top-p/min-p reference formulas; its production ordering at `:196-203`
uses a different filter order, so no implementation was copied. Our spec and T5
reference define min-p before top-p. No upstream kernel code was adopted.

Device validation already run on Gxma-repacked:

- `scripts/gpuq try -- env KAPLUMBA_TEST_MODEL=... cargo test -p kaplumba-engine --test device_sampler -- --ignored --test-threads=1` — 7 passed, including exact ranked top-k after positive/negative penalty, min-p filtering, top-p equality boundary, RNG, and softcap ablation controls.
- `scripts/gpuq try -- env KAPLUMBA_TEST_MODEL=... cargo test -p kaplumba-engine --test web_chat_session -- --ignored --test-threads=1` — 2 passed; advanced configuration is used on the second generated token in the device path.
- Current model-free checks: `cargo test -p kaplumba-engine --lib` — 150 passed, 2 ignored; `cargo test -p kaplumba-engine --test web_sampling` — 7 passed.
- GPU negative controls: positive penalty changed from divide to multiply, and the ranked candidate assertion failed (`[0,1,2,3]` vs `[1,2,0,3]`); min-p disabled, the repeated draw assertion failed; top-p `>=` changed to `>`, the exact equality-boundary assertion failed. Restored each control and reran its focused test successfully. A separate softcap dispatch test now compares the same sample path with `KAPLUMBA_ABLATE=head_softcap` on/off and observes exactly one dispatch difference.
- Interleaved 7-round device timing, 16 draws per call: neutral median 6.064 ms (6.049–6.642), advanced median 6.131 ms (6.065–6.251). Ranges overlap; this run does not resolve a small cost difference.

Scratch increase is fixed and independent of context length: candidate storage adds
16 KiB (`4096 * 4` bytes) after changing u32 to u64, plus two bitmaps of
`ceil(vocab/32) * 4` bytes each. At vocab 262,144, that is 80 KiB total.

Physical-footprint measurement remains for T12. Attempted the existing
`resident_memory_proof` test under `gpuq`; it failed because the test loads the
model in its own process, keeps the process-level GPU lock, then launches a CLI
child that correctly exits 75 as busy. A direct CLI run under `gpuq` succeeded,
but this macOS `/usr/bin/time -l` reported child `maximum resident set size`
12,584,615,936 bytes and `peak memory footprint` 688,662,104 bytes, which is the
wrapper process footprint and cannot be used as the child physical-footprint
measurement. Do not claim a process footprint from this result. No second model
process ran concurrently. `scripts/gpuq status` afterward should be checked
before any subsequent model run.

T6 implementation commit: `9d13807`; status bookkeeping follows. `gpuq status`
after the final CLI process: no holder, queue empty, 1.2 GiB top-unused; no
model process remains running.

### T7a — engine-owner worker

Added `EngineWorker`: its `Send` factory is invoked inside a named owner thread,
while `EngineExecutor` deliberately has no `Send` bound, so a Metal-backed
executor can be created and retained there. Requests enter a one-slot sync
channel; a second run returns `Busy`. T7c1 refined the stream channel to 16
events so its 8 KiB-per-delta cap fits the 256 KiB end-to-end output budget.
Full/disconnected receivers set cancellation and return an explicit
slow-consumer/cancel error. Dropping a run requests cancellation. Startup status
is `loading`, then ready capabilities or retained failure. `KaplumbaModelOwner`
loads `TextModel` and `GemmaTokenizer` from one path and is intended to be
constructed by the worker factory; real loading remains for T7d's serialized
GPU check. No model was loaded during T7a.

Validation: `cargo test -p kaplumba-server -- --test-threads=1` — 12 passed;
server format check passed. Worker-specific tests cover owner-thread identity,
startup/loading/failure, one-run admission, cancellation, dropped-run cancel,
and bounded slow consumers. Sabotaged the atomic admission gate; duplicate-run
test failed at the `Busy` assertion. Sabotaged the full-channel branch to drop
events silently; slow-consumer test failed (`Ok(258)` vs `Err(SlowConsumer)`).
Restored both and reran the complete server suite successfully.

A shutdown detail surfaced under sabotage: joining from `Drop` could block
behind a full request queue while the active executor awaited a release. `Drop`
now signals cancellation and detaches without blocking; explicit `shutdown()` is
the join point. This avoids blocking during unwinding/handler teardown. Commit:
`31c912b`.

### T7b — loopback HTTP API and session checks

Added Axum `/api/v1` status/session/chat routes. Host is restricted to
`127.0.0.1:<configured-port>` or `localhost:<configured-port>`; supplied Origin
must exactly match the HTTP origin. Initial GET `/session` permits a missing
Origin because some browsers omit it on same-origin GET, but still checks Host.
It issues a process-random HttpOnly, SameSite=Strict cookie scoped to `/api/v1`.
Every mutation requires both same-origin Origin and the exact cookie; no CORS
layer is enabled. JSON bodies are capped at 64 KiB; malformed/oversized JSON and
store/model failures use the shared error envelope.

Routes cover model status, list/create/get, patch title/settings/system prompt,
and revision-checked deletion. Settings use model top-k/context limits. The
system prompt cannot change after its persisted lock bit is set. Separate model
and tokenizer fingerprints are recorded when creating a chat; model identity is
provided by API state. HTTP does not yet admit generation (T7c).

Pinned current dependencies after checking their primary Rust docs: Axum
0.8.9 ([router/state/serve docs](https://docs.rs/axum/0.8.9/axum/)), Tokio
1.53.3 ([crate docs](https://docs.rs/tokio/1.53.3/tokio/)), Tower 0.5.3
([crate docs](https://docs.rs/tower/0.5.3/tower/)). Axum `Router` takes shared
state and is served with a Tokio listener; the router uses no CORS middleware.

Validation: `cargo test -p kaplumba-server -- --test-threads=1` — 17 passed;
`cargo fmt --manifest-path crates/server/Cargo.toml -- --check` and scoped
`git diff --check` passed. Tests cover cookie flags/missing/wrong cookie,
foreign Host/Origin, missing mutation Origin, session GET without Origin,
settings/revision/system-lock outcomes, list/create/delete/get, malformed JSON,
and the 64 KiB limit. Negative controls disabled Host validation (foreign-host
assertion got 200 vs 403), session-cookie validation (missing-cookie assertion
got 201 vs 401), and system-prompt lock validation (update got 200 vs 409);
restored each and reran all 17 server tests. Commit: `f50c8b3`.

### T7c1 — authenticated WebSocket transport

Added shared `RunRequest`, `RunAction`, `StreamCommand`, `StreamEvent`,
`WorkerEvent` and `RunSummary` DTOs with action payload and size validation.
The loopback WebSocket upgrade uses the same Host/Origin/session authorization
as mutations. It accepts exactly one initial start command, admits at most one
run through the worker, and thereafter permits only matching cancellation or
heartbeat messages. Worker deltas must have contiguous sequence numbers and
are coalesced for at most 16 ms, capped at 8 KiB each. The worker and socket
queues each hold 16 bounded events; heartbeat timeout is 10 seconds. Disconnect,
protocol gap, slow consumer, cancellation and worker errors converge on a
terminal outcome.

Added real local WebSocket tests using a deterministic fake executor for
ordered/coalesced output, single-run busy rejection, cancellation, sequence
gaps, heartbeat expiry and exactly one terminal event. `cargo fmt --manifest-path
crates/server/Cargo.toml -- --check`, the protocol formatter check,
`cargo test -p kaplumba-chat-protocol` (8 passed), and
`cargo test -p kaplumba-server -- --test-threads=1` (20 passed) all pass.
Negative controls were restored after observing: disabling the sequence guard
made the gap test fail; making cancel a no-op made cancellation complete instead
of stop; doubling the heartbeat threshold made the ten-second expiry assertion
fail; sending the terminal frame twice made the exactly-one-terminal assertion
fail. No model was loaded. Commit: `7f7e7be`.

### T7c2 — durable run admission and recovery

The WebSocket handler now serializes request admission under the store mutex:
it validates chat revision, model/tokenizer fingerprints, sampling bounds and
target branch; writes the pending user/assistant pair and turn atomically; then
submits to the single worker. A failed worker submission restores the previous
chat snapshot. Request IDs persist the canonical serialized request; retries
return the stored run/status, while changed payload reuse is a conflict. A
retry while still running reports `run_in_progress` so the browser reloads the
durable chat state instead of receiving a false terminal event.

Edit-and-resend and regenerate truncate only the selected branch after all
validation succeeds. Generated default titles follow the first user message;
user-set titles remain. Active chats cannot be deleted. Output is coalesced in
memory and atomically checkpointed on a 500 ms timer; terminal status, error,
metrics and final partial text are persisted before the terminal event is sent.
HTTP setting/title edits during generation are merged because each checkpoint
reloads the latest record. Disconnect drains the bounded worker event stream,
cancels execution and writes the terminal state. Startup recovery already
marks pending/running turns interrupted and retains the last durable partial.

The API can validate `max_new_tokens <= context_limit` and checkpoint/model
identity before admission. Exact assembled-history token capacity still needs
the owner-thread tokenizer and must be wired into the pre-admission check with
the CLI model adapter (T7d); the check cannot run in this API layer without
crossing the non-Send model ownership boundary. No claim is made that this
exact-token check is complete yet.

Validation: protocol 8/8, server 27/27, formatter checks and `git diff --check`
pass. Cases cover stale revision, model/tokenizer mismatch, context-bound
sampling, request ID retry/conflict, edits/regeneration, partial checkpoint,
cancel/disconnect, terminal persistence, restart recovery, storage write
failure and worker-loading rollback. Negative controls were restored after
observing: disabling request-payload equality made the changed-payload retry
test fail parsing the unexpected terminal event; disabling the 500 ms checkpoint
made the in-progress checkpoint assertion time out; disabling model identity
validation made the mismatch test receive a stream event instead of the error
envelope; disabling disconnect drain left the saved turn running until the
test timed out. No model was loaded. Foundation commit: `682066e`. Exact
assembled-history token-capacity preflight was still open at the foundation
commit. It is now implemented in `crates/server/src/worker.rs`.

`EngineWorker::validate` serializes preflight on the same thread as the model,
and `KaplumbaChatExecutor::validate` renders the actual first/next-turn template,
adds saved prefix token counts and reserved output, checks the runtime context
limit, then stores exact pending user IDs before API admission checkpoints the
chat. The API test with a rejecting executor confirms validation failure does
not mutate durable chat; bypassing the validation call made that test fail with
an unexpected stream event. This test covers the ordering seam, not the
production tokenizer's exact boundary; production execution will be exercised
by the single-model acceptance run. Final exact user/assistant IDs are also
checkpointed after generation and before terminal state. The internal token
checkpoint event is consumed by the server and never serialized to the browser.

Validation on 2026-10-16: `cargo test -p kaplumba-chat-protocol` — 8 passed;
`cargo test -p kaplumba-server -- --test-threads=1` — 28 passed;
`cargo test -p kaplumba-cli` — 23 passed. Scoped formatter checks passed for
the protocol, server, and CLI packages. A workspace-wide `cargo fmt --all
-- --check` reports extensive pre-existing formatting drift across engine/kernel
files unrelated to this task. No model was loaded.

### T7d — CLI serve launch

`kaplumba --serve [--port PORT]` now branches before prompt stdin reads and the
legacy one-shot model load. `--port` requires `--serve`; port zero and conflicting
generation/chat/benchmark options are rejected. The `web` feature is default and
enables optional Axum server/Tokio deps; `--no-default-features` keeps legacy
CLI builds available and reports a direct error if `--serve` is requested.
The server binds `127.0.0.1`, prints its URL, opens `~/.kaplumba/chats`, and
loads model/tokenizer inside the dedicated worker. The worker status drives the
loading/ready/busy/failed API DTO, and a GPU-lock busy error reaches existing
exit code 75.

Validation: `cargo test -p kaplumba-cli` — 23 passed;
`cargo test -p kaplumba-cli --no-default-features` — 23 passed;
protocol 8/8 and server 28/28 passed in this sequence. GPU queue check on
2026-10-16 reported 1.8 GiB top-unused, 1220 MiB swap, and no holder. No model
was loaded under that memory pressure. The real server/model conversation is
still required for acceptance after assets are packaged and GPU memory is
available.

### T8 — Yew shell and Claude-inspired layout (2026-10-16)

Added `crates/web-ui` with Yew 0.23 CSR and Trunk 0.21.14; native workspace
default members remain unchanged. The shell uses Kaplumba identity and original
CSS/icons, a 344 px desktop sidebar, compact header, centered serif welcome and
composer, warm dark palette, and an on-demand settings panel. At <=767 px the
sidebar/settings become mutually exclusive drawers. `meta color-scheme=dark`
and dark CSS variables are the only theme; system fonts and inline SVG keep the
page offline. Composer, chat data, settings controls and API wiring remain T9–11.

Browser verification on Chrome 153.0.8010.47 / ChromeDriver 153.0.8010.36:
1920x1080, 768x900 and 360x780 produced no horizontal overflow; computed
color-scheme is dark; Resource Timing contained no foreign origins. Opened the
settings drawer, confirmed focus on Close settings, Tab remained inside, and
Escape closed it. Negative control changed the Tab guard to its inverse; the
browser check returned `trapped:false` and exit 1. Restored the guard; rerun
passed. Screenshots were captured under `/tmp/kaplumba-{desktop,tablet,mobile}.png`
for the visual check; they are ephemeral and are not acceptance artifacts.

Commands/results:

```sh
cargo fmt --manifest-path crates/web-ui/Cargo.toml -- --check # passed
cargo check -p kaplumba-web-ui --target wasm32-unknown-unknown # passed
cargo test -p kaplumba-web-ui # passed (0 native tests; app is wasm cfg)
env -u NO_COLOR /tmp/kaplumba-toolchain/bin/trunk build --release # passed
```

The `NO_COLOR=1` inherited environment is rejected by Trunk 0.21.14, so remove
it when invoking Trunk. `data-wasm-opt=0` prevents Trunk trying to fetch
`wasm-opt` from GitHub; Rust release optimization is still enabled. The normal
Trunk asset output is ignored at `/dist`. `git diff --check` passed. No model
was loaded.

### T9 — Safe transcript renderer (2026-10-16)

Added `pulldown-cmark 0.13.4` (docs checked at
https://docs.rs/pulldown-cmark/0.13.4/) with a Rust event-to-Yew-node renderer.
Raw HTML events become Yew text nodes; Markdown links retain only `http`,
`https`, or `mailto` destinations, and open in a new tab with `noopener
noreferrer`. Images are represented as text spans, never fetched. Code blocks
support a small Rust tokenizer highlighter for Rust, shell, JSON, JavaScript /
TypeScript, Python, HTML, CSS, SQL and C/C++; unknown languages render escaped
plain text. Copy buttons copy source text and show an explicit clipboard failure
status. Completed message content is memoized by source string. Transcript
scrolling follows new output only within 120 px of the bottom; a jump-to-latest
control appears after manual scroll-away.

Validation:

```sh
cargo test -p kaplumba-web-ui # 9 passed
cargo check -p kaplumba-web-ui --target wasm32-unknown-unknown # passed
cd crates/web-ui && env -u NO_COLOR /tmp/kaplumba-toolchain/bin/trunk build --release # passed
cargo fmt --manifest-path crates/web-ui/Cargo.toml -- --check # passed
```

The fixtures cover common Markdown, malformed fences, Unicode, script text,
unsafe link parsing and preserved labels, supported language aliases / fallback,
token coloring categories, and the scroll threshold. Negative control changed
the URL allowlist to accept only misspelled schemes; `link_schemes_are_allowlisted_case_insensitively`
failed (`None` versus expected HTTPS destination), then passed after restoration.
`git diff --check` passed. After T10 wired the renderer, Chrome 155 / matching
ChromeDriver verified that clipboard permission denial produces
`Clipboard unavailable` and a successful render preserves the complete Rust
code block source including the closing `); }` and newline.

Follow-up bug found during browser rendering: the highlighter flushed a segment
only when token class changed, so a final unstyled tail after a string was
omitted. The browser showed `fn main() { println!("Kaplumba"` instead of the
full code. Added `highlighted_segments` tail flush; source reconstruction test
now asserts exact equality. Negative control removed that flush; the test failed
with the left side ending after the quote while the expected source included
`); }\n`. Restored and the focused test passed. Full suite: 15 passed. Wasm
check and Trunk release build passed after the fix.

### T10a — Browser chat and live transport foundation (2026-10-16)

Connected the Yew app to the existing local session/status/chat API and WebSocket
protocol. The app establishes the HttpOnly same-origin session, polls loading
status, lists/selects/creates saved chats, controls a multiline IME-aware
composer, persists settings, starts a run, applies ordered deltas, saves terminal
state, sends stop/pagehide cancellation, and displays TTFT/decode metrics. Seven
sampling controls use shared protocol validation; seed remains decimal text and
system prompt disables after the first message. The new
`crates/server/examples/mock_web.rs` is a loopback fake-engine harness for
browser checks. It reads `dist/`, uses a temporary ChatStore, emits deterministic
Unicode-safe stream chunks and metrics, and never loads a real model.

Browser smoke run used Chrome for Testing 155.0.8059.39 and matching
ChromeDriver 155.0.8059.39 at `http://127.0.0.1:3300` (fake engine). Verified:

- Session/bootstrap and existing chat list loaded; New created a saved chat.
- Unicode composer send completed through authenticated WebSocket; database
  held user and full assistant text, and the title followed the first message.
- Stop during a delayed fake stream returned terminal `stopped` and left the
  partial assistant content durable.
- Top-p changed to 0.91 and persisted; seed `1e3` disabled Save with the u64
  decimal error; Reset persisted defaults. Changing top-p to 0.75 during a run
  persisted 0.75 while the response completed.
- Clipboard write permission denied produced visible `Clipboard unavailable`.
- 360x780 viewport had no page overflow; settings/chat drawers were modal,
  settings focused Close, chat drawer Tab wrapped, Escape closed it.
- Full fenced Rust code rendered including its final `); }` and newline after
  the T9 highlighter tail fix.

Commands/results:

```sh
cargo fmt --manifest-path crates/web-ui/Cargo.toml -- --check # passed
cargo fmt --manifest-path crates/server/Cargo.toml -- --check # passed
cargo test -p kaplumba-web-ui # 15 passed
cargo check -p kaplumba-web-ui --target wasm32-unknown-unknown # passed
cargo check -p kaplumba-server --example mock_web # passed
cd crates/web-ui && env -u NO_COLOR /tmp/kaplumba-toolchain/bin/trunk build --release # passed
cargo run -p kaplumba-server --example mock_web # browser harness, no model
```

The installed Chrome auto-updated from 153 to 155 during testing and killed
ChromeDriver 153 sessions. The pinned Chrome-for-Testing / driver 155 pair under
`/tmp/kaplumba-webdriver` stayed stable. The fake harness directory is created
under `tempfile::tempdir()` and removed on process exit. `gpuq status` at the
time showed 2.7 GiB unused and 1164 MiB swap; no real model was loaded.

### T10b — Validation and stream boundary hardening (2026-10-16)

Aligned the browser composer with the protocol's existing 64 KiB UTF-8 byte
limit. The send guard disables over-limit requests and the composer reports the
limit inline while preserving its draft. Sampling panel validation now uses a
single UI boundary wrapper over shared protocol validation. Added tests for exact
and over-limit ASCII/UTF-8 byte lengths, all sampling bounds including NaN,
runtime top-k/context ceilings, decimal seed rejection, sequence gaps/overlap,
and Enter/Shift-Enter/IME behavior.

Negative controls were run and restored: inverting the IME keycode check made
the Enter test fail; accepting overlapping sequence ranges made the duplicate
range assertion fail (`Some(2)` vs `None`); treating the 64 KiB boundary as too
long made the exact-limit assertion fail; bypassing `SamplingSettings::validate`
made the NaN case fail (`Ok` vs expected error). Focused tests passed after each
restoration. The browser fake-engine context-rejection case displayed the server
message `prompt plus generation exceeds the context limit` and retained the
draft. The existing T10a browser checks cover settings edits during generation,
stop, metrics and decimal seed UI. A network-offline attempt did not force a
reproducible WebSocket close in Chrome 155 before the short fake response
completed; socket-loss runtime verification remains in T12.

Commands/results for T10b:

```sh
cargo fmt --manifest-path crates/web-ui/Cargo.toml # passed
cargo fmt --manifest-path crates/server/Cargo.toml # passed
cargo test -p kaplumba-web-ui # 17 passed
cargo check -p kaplumba-web-ui --target wasm32-unknown-unknown # passed
cargo check -p kaplumba-server --example mock_web # passed
cd crates/web-ui && env -u NO_COLOR /tmp/kaplumba-toolchain/bin/trunk build --release # passed
```

The first Trunk invocation from the workspace root failed because Trunk could
not locate the crate root; rerunning from `crates/web-ui` passed. Server/example
build emitted pre-existing engine/kernel warnings. Browser fake server remains
model-free. No GPU model was loaded.

### T11a — Saved-chat actions and safe navigation (2026-10-16)

Added sidebar row actions, revision-aware title rename/delete requests, and
confirmed deletion. New/select/delete now route through one navigation action;
while generation is active, the requested action is retained, cancellation is
sent (or deferred until Accepted supplies the run ID), and the action runs only
after the app clears `busy` at terminal/disconnect handling. Delete refreshes
the latest record/revision before mutation and selects the next saved chat after
success. Failed rename/delete refresh the affected record while leaving the
selected view and draft in place. The top-bar title button now opens the rename
prompt instead of being inert. `mock_web` treats `[[slow]]` as a deliberately
slow deterministic response for navigation tests.

Chrome 155 fake-engine checks passed: rename changed the title and retained
selection; confirmed delete removed the row and selected the next chat; while a
slow fake response was active, selecting another chat produced a durable
`stopped` turn before opening the requested chat; deleting the active chat also
persisted `stopped` before removal. Server suite 28/28 passed, including CRUD
revision conflicts, deletion semantics, edit/regenerate branch handling,
disconnect cancellation and recovery. UI suite remains 17/17; Wasm check, Trunk
release build and server example check passed. Engine/kernel warnings from the
server dependency build are pre-existing.

### T11b — Edit, regenerate, and recovery actions (2026-10-16)

Transcript messages now carry their stable message ID, associated turn status,
and whether later turns will be removed by a branch edit. User messages expose
Edit; assistant messages expose Regenerate. Editing loads the source into the
composer and keeps an edit target until the server accepts the request; the
composer labels the pending resend. Older branch changes require an explicit
confirmation. Regenerate can run with an empty draft. Failed admission keeps the
draft, pending edit target, and previous saved branch. Stopped, interrupted and
failed assistant turns show their state and retain the regenerate action,
including empty partial responses. Chats with a different model fingerprint
remain readable but cannot be continued or have sampling settings changed.

Chrome 155 fake-engine checks exercised two turns, edited the first user message
and confirmed that the later turn disappeared, regenerated the first answer
after creating a later turn and confirmed the later branch disappeared, and
attempted an edit with the fake context-overflow input. That rejection retained
the original user/assistant pair and left `[[context-error]]` in the composer
with the server error visible. Reloading a chat containing stopped turns showed
the `Stopped` labels and regenerate actions. The fingerprint helper's negative
control (always true) made the old-fingerprint test fail; restored and reran.
`cargo test -p kaplumba-web-ui` passed 19/19; Wasm check, Trunk release build,
formatter and scoped diff checks passed. Server's 28/28 suite covers
edit/regenerate branch transforms and model mismatch before durable mutation.

### T12a — Resident KV continuity (2026-10-16)

The production executor had been constructing `ChatSession::new` for every
request. That reset GPU caches, and the following `replace_transcript` reset
again before replaying the whole history. Added `ChatSession::from_cached_prefix`
for a validated, already-resident prefix and `from_transcript` for one-reset
rebuilds. The worker reuses state only for a normal Send when chat ID, system
prompt, exact prior `ChatMessage` values, cache-valid flag, and live GPU cache
position all match. Every other action replays. It invalidates its metadata
before executing and marks it valid again only after a completed turn, valid
engine outcome, and successful final events; stop, error, or output failure
therefore forces a replay next time.

Deterministic seam tests cover cache-reset suppression/rebuild and the full reuse
predicate. Negative controls were run and restored: forcing the predicate true
made the edit/rebuild assertion fail; inverting the reset seam made the cache
continuation assertion fail. `cargo test -p kaplumba-engine --lib` passed
151 tests with 2 ignored; `cargo test -p kaplumba-server` passed 29 tests;
`cargo check -p kaplumba-server --lib` passed. These tests prove the branch
selection and reset seam, but do not load a model or prove a real GPU continuation.
`gpuq status` must permit a real-model second-turn check before T12b can claim
the GPU acceptance criteria.

Commands:

```sh
cargo test -p kaplumba-engine --lib
cargo test -p kaplumba-server
cargo check -p kaplumba-server --lib
```

### T12b1 — Embed and serve web assets (2026-10-16)

Added `kaplumba-server/embedded-assets`; its build script generates a sorted
path/MIME/byte table from `dist/` and fails with a `scripts/build-web` hint when
`index.html` is missing. The CLI `web` feature enables embedded assets, and CLI
default features are now empty so ordinary builds do not require Trunk, Wasm, or
`dist/`. The API router's feature-gated fallback serves `/` and exact embedded
paths with MIME and `nosniff` headers; unknown paths return 404. No filesystem
path is derived from the request URI.

Validation: embedded-map and handler tests passed (3/3), including router-level
root serving and unknown asset. `cargo test -p kaplumba-server --lib` passed
29/29 without the asset feature. Both `cargo check -p kaplumba-cli
--no-default-features` and `cargo check -p kaplumba-cli --features web` passed;
`cargo build --release -p kaplumba-cli --features web` passed after
`trunk build --release`. Missing-assets negative control moved `dist/` away,
cleaned server artifacts, and reran the feature build; it failed with the
expected actionable message naming `scripts/build-web`. Restored `dist/` and
rebuilt. The Trunk build was model-free. Existing engine/kernel compiler
warnings remain unchanged.

Commands:

```sh
cd crates/web-ui && env -u NO_COLOR /tmp/kaplumba-toolchain/bin/trunk build --release
cargo test -p kaplumba-server --features embedded-assets assets::tests
cargo test -p kaplumba-server --lib
cargo check -p kaplumba-cli --no-default-features
cargo check -p kaplumba-cli --features web
cargo build --release -p kaplumba-cli --features web
```

### T12b2 — Reproducible build and launch docs (2026-10-16)

Added executable `scripts/build-web` and `scripts/check-web`. The former checks
for the Wasm target, locates Trunk from `TRUNK_BIN`, `PATH`, or
`~/.cargo/bin/trunk`, and builds release assets. The latter builds assets, runs
protocol/UI/server checks (including the embedded router), checks the Wasm and
plain CLI targets, and builds the web-enabled release CLI. Added
`crates/web-ui/README.md` with prerequisites, offline packaging behavior,
`gpuq`-gated launch, and storage path.

`TRUNK_BIN=/tmp/kaplumba-toolchain/bin/trunk scripts/check-web` passed: protocol
8/8, web UI 19/19, server 29/29, embedded asset checks 3/3, Wasm check, plain
CLI check, and web release build. A first invocation without `TRUNK_BIN` failed
clearly because Trunk 0.21.14 is installed only in `/tmp/kaplumba-toolchain` on
this machine; setting the documented override passed. No model was loaded.

```sh
TRUNK_BIN=/tmp/kaplumba-toolchain/bin/trunk scripts/check-web
```

### T12b3 — Browser evidence (2026-10-16)

Added `webdriver_smoke.rs`, a Rust WebDriver client that starts/stops the
provided ChromeDriver, uses Chromium CDP for exact 1440×1000, 768×1024, and
360×800 viewports, exercises sampling controls and a complete preview response,
and saves PNG evidence. `scripts/browser-smoke` builds Trunk assets, runs the
fake `mock_web` server, launches the harness, and cleans up the server. The
socket-loss case starts the fake server's `[[socket-loss]]` two-second response,
then sends SIGTERM only to the PID passed by the orchestration script; Chromium
shows the stream-close/fetch error and leaves the stop control. `check-web` now
also compiles both browser examples.

Browser smoke passed in Chrome for Testing 155.0.8059.39 with matching
ChromeDriver 155. The screenshots are:

- `evidence/browser/desktop.png` — 1440×1000
- `evidence/browser/tablet.png` — 768×1024
- `evidence/browser/mobile.png` — 360×800
- `evidence/browser/sampling.png` — sampling drawer
- `evidence/browser/conversation.png` — completed preview response
- `evidence/browser/socket-loss.png` — visible connection error after forced loss

Negative control: removed `busy.set(false)` from the actual WebSocket disconnect
handler in `crates/web-ui/src/app.rs`, rebuilt, and reran `scripts/browser-smoke`.
It failed as expected with `timed out waiting for browser condition`; the body
still contained the Stop control after the forced socket close. Restored the line
and reran; browser smoke passed. No WebDriver, mock server, or model process
remained listening after the passing run.

`gpuq status` reported 0.8 GiB top-unused and 1100 MiB swap before cleanup, then
1.5 GiB top-unused and 1100 MiB swap after the headless browser processes were
stopped. Both readings are below the 14 GiB model-load gate. No model load, real
second-turn KV continuation, or performance measurement was attempted. Those
acceptance criteria remain open under T12b4.

### T13 — Reference correction (2026-10-16)

The implementation used a Claude-inspired shell even though the original
request was to inspect and adapt Unsloth Studio's main chat page. User clarified
the intended source after seeing the built UI. Updated R2 and the visual plan
to require Unsloth Studio's chat structure and visual language, while retaining
the previously agreed scope (dark-only, basic local chat, saved chats, sampling
controls, no model download or unrelated Studio tools). Inspected upstream at
`/tmp/unsloth-studio`, commit
`ec411c3f74495cabbe9236be9e1b6ad32d4960ba`; its Studio UI is AGPL-3.0-only.
Only layout and interaction patterns are a reference. No upstream code, CSS,
brand assets, or images are to be copied. T13 source correction and
implementation are recorded below; visual browser comparison is still pending.

T13 implementation: changed the existing Yew shell to use the compact sidebar,
New Chat and Recents labels, model identity/status in the header and sidebar,
and sans-serif welcome typography. Removed the invented workspace profile
footer and Claude-style star. Sampling remains available from the header. Built
Trunk release assets and the web-enabled release CLI successfully; `git
diff --check` passed. Existing unrelated untracked prefill research files were
left untouched. Implementation commit: `b8272c2ac08ff9812cb45425925f0f6cb68af705`.
No browser recheck was run for this visual-only change.

```sh
TRUNK_BIN=/tmp/kaplumba-toolchain/bin/trunk \
CHROMEDRIVER_BIN=/tmp/kaplumba-webdriver/chromedriver-mac-arm64/chromedriver \
CHROME_BIN='/tmp/kaplumba-webdriver/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing' \
scripts/browser-smoke
```
