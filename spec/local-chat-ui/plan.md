# Local chat UI — implementation plan

Status: implementation in progress. T1–T11, T12a, and T12b1–T12b3 are complete;
T12b4 is pending safe GPU capacity and real-model measurements.
Frontend amendment: Rust/Yew, WebAssembly, Trunk; Rust server and shared types.

## Architecture and data flow

```text
Yew components + CSS (browser, wasm32)
  ├─ HTTP JSON: status, history, revisions, settings, cancel
  └─ one WebSocket: start run, accepted, deltas, final/error
                │ same-origin localhost
Rust HTTP server (Axum/Tokio)
  ├─ asset service + versioned API + active-client lease
  ├─ store: atomic versioned JSON, serialized writes per chat
  └─ single engine owner thread
       ├─ TextModel + tokenizer loaded on that thread
       ├─ one active ChatSession / KV state
       └─ bounded text-event channel → persistence/event batching
```

Do not move Metal objects into async handlers or assume `TextModel: Send`.
Create/retain/drop model and tokenizer on the dedicated owner thread, using
existing load/lock APIs. Keep `ChatSession`'s borrows local to its owner loop;
do not introduce self-referential structs or unsafe lifetime extensions.
Receive control messages between turns and use an atomic cancel flag during
execution. The server atomically admits one run; return busy to competing
requests instead of adding a queue.

Run admission: validate request/revision/settings → ask the owner-thread
tokenizer to validate the exact assembled transcript and output budget →
durably commit pending turn/branch → mark lease/run active → replay if necessary
→ incremental prefill/decode → final durable save → terminal event. The exact
tokenizer preflight must happen before the store mutation; an API-only character
estimate is insufficient. Wire this owner-thread preflight as part of T7d's
model adapter before enabling real generation.
If model execution fails after admission, retain that user turn and partial
answer, mark failed, and invalidate KV state when its position is uncertain.
Admission checks never destructively mutate the old branch. HTTP remains
responsive while GPU work runs.

### Frontend and builds

Use Yew client rendering with Rust components, `web-sys`/`wasm-bindgen` browser
bindings, and Rust futures for transport. Use shared serde DTOs in a pure Rust
crate that cannot depend on Metal, filesystem, or server runtime crates. Keep
native workspace default members separate from the browser target. Trunk builds
`crates/web-ui/index.html` plus Wasm/CSS/generated glue into ignored `dist/`.
The CLI's optional `web` feature enables the server and embedded release assets;
plain CLI builds must not require Wasm tools or a prebuilt `dist/` directory.
A build script produces an asset map only for `web` builds and gives an
actionable error when assets are missing. No downloads/builds inside `build.rs`.
Production needs one binary and no Node process or external asset host.

Use `pulldown-cmark` events mapped to safe Yew nodes, with raw HTML events rendered
as text and link schemes restricted to http/https/mailto. Use a Rust highlighter
with a small language set (Rust, shell, JSON, JavaScript/TypeScript, Python,
HTML/CSS, SQL, C/C++); unknown languages display escaped plain code. Spike
`syntect` with a Wasm-compatible pure Rust regex configuration; if unsuitable,
choose another Rust implementation before T9 and record the choice. No JS
highlighter. Browser input/output remains Rust even when showing other languages.
Cache completed message render trees and throttle active-message repaint to one
animation frame; never reparse the whole conversation per token.

Use system fonts and original CSS/icons (inline simple SVG is sufficient), no
Unsloth source or asset copying. Match the main chat structure in the inspected
Unsloth Studio checkout at `/tmp/unsloth-studio`, commit
`ec411c3f74495cabbe9236be9e1b6ad32d4960ba`: compact chat sidebar with New Chat
and Recents, model identity in the top bar, a centered welcome/composer for a
new conversation, and a bottom-docked composer for an active conversation.
Adapt only these structural and visual patterns to Kaplumba branding and its
local model API; omit Studio navigation, downloads, tools, projects, compare,
and all other unrelated features. Use restrained sans-serif type, dark muted
surfaces, compact spacing, and rounded controls. Keyboard focus traps/drawer
restoration, slider labels, numeric validation, scroll tracking, clipboard
failures, and IME composition remain first-class component behavior.

Official tool references checked during drafting:
[Yew getting started](https://yew.rs/docs/getting-started/introduction),
[pulldown-cmark API](https://docs.rs/pulldown-cmark/latest/pulldown_cmark/).
Pin compatible versions and record them when scaffolding; no dependency has
been installed or build compatibility demonstrated by this draft.

## File/module touchpoints

| Path | Current behavior → intended change |
|---|---|
| `Cargo.toml`, `Cargo.lock` | Native engine/kernels/CLI workspace → add protocol, server, and Yew crates with explicit native default members |
| `crates/chat-protocol/{Cargo.toml,src/lib.rs}` | New target-neutral DTOs, validation, versions, settings, run events/errors |
| `crates/web-ui/{Cargo.toml,index.html,Trunk.toml,src/**,styles/**}` | New Yew app, transport/reducer, sidebar/transcript/composer/settings, original dark CSS |
| `crates/server/{Cargo.toml,src/lib.rs,src/api.rs,src/worker.rs,src/store.rs,src/assets.rs}` | New localhost service, single engine owner, atomic store, asset handling |
| `crates/cli/{Cargo.toml,src/args.rs,src/main.rs,src/serve.rs}` | Parse `--serve`/`--port`; branch before stdin drain/model load; opt-in web feature and launch |
| `crates/server/{Cargo.toml,build.rs,src/assets.rs,src/api.rs}` | Optional embedded-asset feature, generated asset map, same-origin static fallback |
| `crates/engine/src/{chat.rs,tokenizer.rs}` | Existing first/next render and blocking turn → system role, exact-token restore, per-turn settings, explicit cancel/finalization, chunked replay |
| `crates/engine/src/{sampler.rs,model.rs}` | Existing host/device selection → advanced sampler policy, content-membership state, bounded parameters/buffers; preserve neutral fast path |
| `crates/kernels/src/elements.metal`, kernel dispatch bindings as needed | Existing top-k/draw → penalty-aware candidate ranking and min-p filtering; unrelated math unchanged |
| `crates/{chat-protocol,server,web-ui,engine}/tests/**` | Future protocol/store/session/GPU/browser validation, including deliberate negative controls |
| `crates/server/examples/mock_web.rs` | Optional loopback fake-engine browser smoke harness; uses temporary chat storage and serves the built `dist/` assets without loading the model |
| `crates/server/examples/webdriver_smoke.rs`, `scripts/browser-smoke` | Rust WebDriver harness and shell orchestration for model-free browser evidence |
| `scripts/{build-web,check-web}` | Reproducible Trunk/CLI packaging and model-free validation entry points; no Python/Node |
| `crates/web-ui/README.md` | Local prerequisites, build steps, and opt-in model server launch |
| `spec/local-chat-ui/implementation_notes.md` | Commands, actual evidence, decisions, and commit handover |

New names may be split into smaller modules during implementation; update this
plan and task file first when interfaces/scope change.

## API and state contracts

Use `/api/v1`, JSON error envelope `{code,message,request_id,details}`, UUID chat,
message, request and run IDs, and monotonically increasing chat revisions.
Settings DTO uses finite validated numbers and decimal strings for `u64` seeds.

| Endpoint | Contract |
|---|---|
| `GET /api/v1/status` | Model identity/fingerprint, state, context capacity, sampler limits/defaults, active run |
| `GET/POST /api/v1/chats` | List metadata / durably create empty chat |
| `GET/PATCH/DELETE /api/v1/chats/:id` | Transcript / rename or settings/system edits / delete; mutations require expected revision |
| `POST /api/v1/runs/:id/cancel` | Idempotent cancellation; terminal state remains queryable through chat |
| `GET /api/v1/stream` (WebSocket upgrade) | Start/edit/regenerate commands and stream events, authenticated to the local browser session |

Run commands include request ID, chat ID, expected revision, action and target
message ID, plus text for send/edit. Settings come from the specified server
revision; snapshot them at acceptance. Events: `accepted`, ordered `delta`
(monotonic sequence and text), `stats`, and exactly one `terminal` with canonical
revision/status. No auto-reconnect replay of a start command. Request ID is
persisted with the turn; duplicate commands return the existing result. A
conflicting payload with the same ID is rejected. Return 409 for busy/stale
revision, 422 for semantic validation/context, and explicit storage/model errors.

Use one WebSocket per owning page. Connection closure cancels only its run;
`pagehide` requests cancellation best-effort, but server-observed closure is
authoritative. Server ping/heartbeat detects unresponsive connections within
10 seconds; background-tab timer throttling alone must not cancel a healthy
socket. Explicit Stop/navigation cancels immediately, subject to in-flight GPU
work. A replacement page waits for terminal save before starting another run.
Serialize stop/switch/delete completion acknowledgments with the owner thread.

Use a bounded byte budget for outgoing text (256 KiB initially); merge chunks
every at most 16 ms. Never silently drop text; overflow cancels the slow client
and saves accumulated output. Persistence receives coalesced snapshots at most
every 500 ms, not synchronous writes in token callbacks. Finalization awaits
the last atomic save before reporting durable completion.

Bind loopback only, reject unexpected Host/Origin, disable cross-origin API
access, and require a local same-origin session token for mutations/WebSocket
upgrade. No account flow. Validate IDs before paths; no arbitrary file reads.

### Conversation state

States: idle → validating → accepted/prefilling → decoding → stopping →
completed/stopped/interrupted/failed. Validation failures leave idle data intact.
Each run snapshots its settings and resolved seed. Per-chat setting edits can
advance the chat revision during a run; output commits merge only run-owned
fields against the latest chat object so a terminal save cannot overwrite newer
settings/rename changes. An active run locks destructive history mutations until
it terminates. A single serialization authority assigns revisions.

Keep one active KV cache, keyed by model fingerprint + chat prefix token IDs.
Switching invalidates it; reselecting rebuilds once. Normal follow-up turns use
only the suffix. Replaying history is deterministic forward work, not resampling.
Check tokenizer/model fingerprint before continuing saved chats created with a
different checkpoint; allow reading, refuse continuation with a clear message
and new-chat action. No implicit conversion of old token IDs.

Add structured engine turn control/outcome instead of abusing output callback
errors as cancellation (currently these become tokenizer errors). Outcome owns
generated IDs, visible text, status, metrics and final KV validity. Cover every
decode branch, including pipelined paths, EOS, length stop, and cancellation
before any visible text. Forward/token-position/EOS conventions must be derived
from current code and token fixtures; never append a terminator twice. If stop
leaves uncertain cache state, retain exact transcript tokens and invalidate KV
for one bounded replay on the next turn. Do not continue from ambiguous state.

### On-disk layout and crash behavior

```text
~/.kaplumba/chats/
  <uuid>.json
  quarantine/<original-name>.<timestamp>.invalid
```

Schema v1: version, ID, revision, title/title-source, timestamps, model/tokenizer
fingerprints, system prompt/locked flag, current settings, messages, and turns.
A turn stores request/run IDs, message references, immutable settings/resolved
seed, generated token IDs, end reason, last stream sequence and metrics. Store
template version and enough exact rendered input-token metadata to replay
without retokenizing assistant text. Do not duplicate weights or store GPU data.

Write a unique same-directory temporary file, flush and sync, atomically rename,
and sync the directory before durable acknowledgment. Ignore/remove orphan temp
files on startup. Deletion must be durable before success. Serialize writes
within this server; acquire a nonblocking store lock to prevent two server
processes modifying the same directory. List from individual files initially;
do not maintain a second index requiring transactions. Interrupted last writes
leave either the old or new complete file. Streaming crash recovery may lose
up to the last checkpoint interval; do not promise lossless recovery from power
failure. Deleted chats never resurrect from queued writes.

## Sampling implementation

Keep advanced controls separate from the existing public `SamplerConfig` where
possible (neutral `SamplingPolicy` wrapper) so all current struct literals and
CLI seeded behavior remain stable. Add equivalent CPU reference and GPU policy
paths. The GPU must apply penalty before top-k candidate ranking; applying it
only after selecting the old top-k changes the distribution. Min-p belongs
before nucleus selection/draw. Use the model's final softcapped logits, never
an earlier activation/raw row.

Maintain a vocabulary-sized seen-token bitset (262144 tokens → 32 KiB) and fixed
candidate scratch, updated for newly admitted content/generated tokens. No
history scan or full-logit CPU readback per token. Include current user content
and generated prefix, exclude system and structural IDs, deduplicate membership.
Reference read-only MLX/llama.cpp sampling implementations before kernel work;
verify reference paths and cite actual path:line, with local A/B results, in the
notes as AGENTS.md §7 requires. This draft does not port reference kernel code.

## Sequencing, requirements, and risks

Complete tasks in order; each is independently committed after its validation.
Document changes before implementation if an API assumption fails.

### T7 server implementation slices

The original T7 grouped too many independently verifiable interfaces. Split it
before implementation: T7a creates the model-owner worker and command contract;
T7b adds loopback HTTP status and durable chat CRUD with origin/session checks;
T7c1 adds authenticated WebSocket command/event transport and bounded
cancellation; T7c2 adds durable run admission, idempotency, checkpoints and
terminal recovery; T7d adds CLI launch/mode conflicts and a real single-model
conversation check. Keep the model, tokenizer and `ChatSession` constructed and
used on the owner thread. T7a/T7b/T7c1/T7c2 use a deterministic fake engine for
race, failure and protocol tests; only T7d loads the real model.

| Requirement | Server slice |
|---|---|
| R1 launch, model state, exit 75 | T7a, T7d |
| R4 admission and durable CRUD | T7b, T7c2 |
| R6 cancellation, stop/switch, replay ownership | T7a, T7c1, T7c2 |
| R7 revision conflict and same-origin API | T7b, T7c2 |
| R8 request idempotency, lease and reconnect behavior | T7b, T7c1, T7c2 |

| Requirement | Tasks |
|---|---|
| R1 | T1, T7, T12a, T12b |
| R2 | T8, T10, T12b |
| R3 | T9, T10, T11, T12b |
| R4 | T2, T3, T7, T11, T12b |
| R5 | T1, T4, T5, T6, T10, T12b |
| R6 | T3, T4, T7, T10, T11, T12a, T12b |
| R7 | T3, T7, T10, T11, T12a, T12b |
| R8 | T1, T2, T7, T10, T11, T12b |
| R2 Unsloth Studio visual alignment | T13 |

### T10 frontend integration slices

T10 is split into two commits. T10a establishes the browser session, loads
status/chats, creates and selects chats, and wires the initial composer,
sampling form, settings persistence, WebSocket run/delta/terminal flow, stop and
metrics. T10b hardens validation and asynchronous boundaries: sequence gaps,
IME/duplicate sends, settings edits during generation, context errors, socket
loss and partial recovery. This keeps the usable first pass independently
reviewable before committing boundary fixes and their negative controls.

### T11 saved-chat action slices

T11 is split before implementation because navigation/mutations and transcript
branching have different state and failure paths. T11a wires the existing
revision-checked REST CRUD endpoints into the sidebar and makes navigation wait
for cancellation/terminal persistence. The model-free `mock_web` stream exposes
a deliberately slower `[[slow]]` input so browser checks can trigger navigation
while generation is active. T11b adds per-message edit/regenerate
controls on top of the existing `RunAction` protocol, with a confirmation step
before dropping later turns. Both slices refresh from the server after success
or admission conflict and keep the visible branch/draft when an operation fails.

| Requirement | Task |
|---|---|
| R3 copy and message actions, branch removal notice | T9, T11b |
| R4 new/select/rename/delete durable chats | T2, T7b, T11a |
| R6 edit/regenerate reconstruction and fingerprint checks | T4, T7c2, T11b, T12 |
| R7 cancel before switch/new/delete | T3, T7c1, T11a |
| R8 revision conflicts and stale view recovery | T7b, T7c2, T11a, T11b |

### T12 acceptance slices

T12a corrects the resident-cache lifecycle before packaging/evidence. The
executor retains the active chat identity, system prompt, exact token transcript,
and whether its GPU cache is valid. A normal Send may reuse the KV cache only
when the request is for the same chat, its exact prior transcript equals the
owner-thread transcript, the system prompt matches, and the model cache position
matches the recorded position. Chat switches, edit/regenerate, interruption,
invalid cache, or any prefix mismatch rebuild from persisted token IDs. T12b
packages the app and records browser/model acceptance after this lifecycle is
verified.

| Requirement | Task |
|---|---|
| R1 packaged optional web feature and model startup | T7d, T12b |
| R2 packaged browser layout and actions | T8, T10, T11, T12b |
| R6 incremental same-chat turns and exact reconstruction | T4, T7c2, T12a, T12b |
| R7 stop/disconnect cache invalidation | T3, T7c1, T12a, T12b |

### T12b packaging implementation details

The current repository has a CLI `web` feature and a separate mock server, but
no static asset route or build-time embedding. Add an `embedded-assets` server
feature required by the CLI web feature. The server build script reads the completed
Trunk `dist/` tree only when that feature is enabled and generates a path-to-byte
asset table; a missing or empty distribution fails with an actionable message.
The server router serves `/` and generated asset paths with MIME types, while
existing `/api/v1` routes retain priority. The plain CLI build remains independent
of Trunk, Wasm, and `dist/`. Add shell scripts for Trunk build, model-free
protocol/server/Wasm checks, and packaging checks. Add a Rust WebDriver smoke
harness only if the installed ChromeDriver is available; browser evidence can
use the existing fake-engine server and must not load the model. Real-model
continuation and performance acceptance remain conditional on `gpuq` capacity.
Split final evidence into T12b3 browser evidence and T12b4 real-model acceptance.
T12b3 uses only the deterministic preview executor. T12b4 loads a real model and
may start only when `gpuq status` reports at least 14 GiB unused. If that
threshold is unavailable, record memory/swap and leave model acceptance pending.

- Cancellation and borrowed session ownership are the highest correctness risk;
  establish engine outcomes/replay first, before connecting browser actions.
- GPU arithmetic changes can disturb neutral seeded draws. Preserve the neutral
  branch, prove live-path failures under sabotage, and block rollout on drift.
- Yew/Wasm highlighter compatibility and bundle size require a small Rust-only
  prototype. Cache parsing and ship only a bounded language set; no JS fallback.
- Filesystem errors can prevent the promised save on switch. Retain the current
  view, show unsaved state, allow retry; do not navigate away claiming success.
- Larger saved histories can consume host memory; load sidebar metadata lazily
  and only render selected transcripts. No automatic deletion; measure total
  browser/server/model memory alongside model phys_footprint.
- Dark layout reference was inspected in source, not verified in a running
  Unsloth session. Visual implementation needs screenshots of our UI and review
  against the retained layout description; no pixel-identical claim is made.
- Runtime dependency versions, kernel reference paths, and browser support must
  be verified at implementation time. Supported acceptance browsers: current
  Safari and Chromium on this Mac, plus 360 px emulation.

## Validation commands

The model-free workflow is implemented in `scripts/check-web`:

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk --locked
cargo test -p kaplumba-chat-protocol -p kaplumba-server
cargo test -p kaplumba-engine --test web_chat_session
cargo test -p kaplumba-engine --test web_sampling
scripts/build-web
scripts/check-web
scripts/browser-smoke
cargo build --release -p kaplumba-cli --features web
scripts/gpuq status
scripts/gpuq try -- ./target/release/kaplumba --serve --model "$MODEL_PATH"
```

Model-loading tests and benchmarks also require `gpuq status` and `gpuq try --`;
the unwrapped test examples above are for model-free fixtures only. Use dedicated
target directories in worktrees. Record final exact commands, deliberate failing
assertions, restored passes, GPU measurements, and screenshots in notes. Use
Rust browser/Wasm tests and a Rust WebDriver harness with installed browser
drivers; do not introduce Node/Playwright or Python tooling for this feature.
