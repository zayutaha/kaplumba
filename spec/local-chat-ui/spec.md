# Local chat UI

Status: implementation in progress, authorized by the user on 2026-10-15
(`now implement it`). Scope was first drafted at the user's request (“Draft it”)
and amended to use Rust/Yew in the same session.

## Goal

Provide a local browser chat interface for Kaplumba, using Unsloth Studio's
chat layout as a visual and interaction reference. Keep the experience focused
on saved text conversations and sampling controls: a chat sidebar, a central
conversation and composer, and a collapsible settings panel. Use original code,
Kaplumba branding, and the existing Rust/Metal engine. Preserve fast incremental
chat and one resident model while adding the engine capabilities the UI needs.

## Non-goals / restrictions

- No model downloads, model switching UI, training, adapters, provider setup,
  remote APIs, tools, agents, search, RAG, attachments, audio, image generation,
  artifacts, comparison, projects, export/import, or accounts.
- Dark theme only. No theme selector, onboarding tour, prompt library, or
  unrelated application navigation.
- Recreate the layout with original code. Do not vendor Unsloth source, CSS,
  assets, logos, or its application/backend dependency tree. Inspected Studio
  files declare AGPL-3.0-only; upstream is a reference, not a code dependency.
- Single local user, one model process, one active generation, one resident KV
  state. No request batching, generation queue, background chat generation, or
  per-conversation model instances.
- Frontend application code must be Rust using Yew, compiled to WebAssembly;
  backend must be Rust. Use handwritten CSS and build-generated browser glue.
  No React, TypeScript, handwritten JavaScript application, or Node runtime.
  Use Rust/browser APIs for rendering and syntax highlighting; do not smuggle
  a JavaScript UI framework through an interop wrapper.
- No Python in implementation. No weight-format, KV quantization, attention,
  prefill scratch, or speculative-decoding changes. New sampling behavior is
  opt-in through non-neutral controls; neutral settings preserve existing output.
- Min-p and repetition penalty explicitly expand engine sampling scope. Changes
  to sampling kernels are allowed; unrelated kernels and model math are not.
  Per-task sampling timing and fixed scratch allocation deltas are measured in
  T6; full process physical-footprint acceptance is measured once in T12.
- No silent history truncation, automatic chat expiry, or silent parameter
  clamping. No fabricated metrics or claims that planned tests already pass.
- Primary performance concern: TTFT, then decode tg/s, prefill pp/s, and memory.
  Network, persistence, and rendering work must stay outside GPU token execution.

## Requirements

### R1 — Local launch and model ownership

Implement the browser UI in Yew/Rust, build with Trunk for
`wasm32-unknown-unknown`, and share API types through a target-neutral Rust crate.
Add `kaplumba --serve [--model PATH] [--port PORT]`; default port 3000, bound
only to `127.0.0.1`. Print the URL; opening the browser is manual. Reject
conflicting prompt/chat/benchmark modes. Serve local built frontend assets and a
Rust API. Show model loading, ready, busy, and failure states. Select the model
at startup using existing path defaults; show its name/status without a picker.
Load it once on the engine owner thread and retain the engine GPU lock. A busy
GPU produces the existing exit 75. Existing CLI modes remain available.

### R2 — Layout and basic input

Match the structure and visual language of the Unsloth Studio main chat page,
with only basic text chat, saved conversations, and sampling controls. Keep
Kaplumba branding and implement the design in original Rust/Yew and CSS; use no
Unsloth source code, CSS, icons, images, or other assets. At desktop widths,
provide a compact collapsible chat sidebar with a New Chat action and Recents
list; a compact header that identifies the startup-loaded model and exposes
sampling controls; a centered empty-chat welcome and composer; and a scrollable
transcript with the composer docked at the bottom once the chat has messages.
Use the reference's restrained sans-serif typography, compact spacing, muted
dark surfaces, rounded controls, and subtle borders. At widths below 768 px use
modal drawers for sidebar/settings, opening one at a time. Support 360 px
screens without page overflow; code blocks may scroll horizontally. Dark theme
only, with no remote fonts or assets. Do not add Unsloth navigation or features
outside this scope.

Empty chats show a simple invitation to type. Enter sends, Shift+Enter inserts
a newline; IME composition must never submit. Reject whitespace-only messages
and keep multiline/Unicode content intact. Disable duplicate sends while busy;
no prompt queue. Auto-scroll while the reader is near the bottom, preserve
their position when reading earlier content, and offer a jump-to-latest button.

### R3 — Message display and actions

Stream responses incrementally. Render Markdown, lists, links, tables, and
highlighted fenced code with copy controls; render HTML as text and never
execute message content. No executable previews, math/diagram plugins, or
separate reasoning controls in this version. Preserve current engine output.
Copy copies message source text. User messages support edit-and-resend;
assistant messages support regenerate and Stop while running.

Regenerating an older answer replaces that answer and removes subsequent turns;
editing a user message replaces it and removes its following answers/turns.
Warn about removal when later turns exist. Commit the new branch only after
validation and context admission succeed; no branching UI. On generation failure
retain the new user message and any partial answer with an explicit status.

### R4 — Saved conversations

Store server-owned, versioned files under `~/.kaplumba/chats`; retain until
manual deletion. Sidebar supports new, select, rename, and confirmed delete;
sort by updated time. Default title is the first non-empty message's first
60 Unicode scalar values with whitespace collapsed, or “New chat”. User renames
are preserved. Empty new chats are saved too. No LLM title generation.

Persist system prompt, settings, ordered messages, exact generation token IDs,
turn status, resolved seeds, and final metrics. Save mutations atomically before
acknowledging success. Checkpoint streamed output at most every 500 ms and on
terminal state. Report write failures visibly, stop the active generation, and
retain recoverable in-memory output. Do not claim an unsaved answer was saved.
Startup converts unfinished turns to interrupted, preserving the last durable
checkpoint. Quarantine malformed/unsupported files individually and report them;
other chats remain usable. No GPU buffers or KV caches are persisted.

### R5 — Sampling controls and semantics

Provide a labeled slider plus numeric input for temperature, top-p, top-k,
min-p, repetition penalty, and maximum output tokens; seed is a text input
with an empty/random state. Values are per chat; new chats use the defaults
below. Edits are saved immediately, applied only to the next response, and
never mutate an in-flight request's settings snapshot. Reset sampling restores
defaults without changing messages or system prompt.

| Control | Default | Accepted values |
|---|---|---|
| Temperature | 1.0 | finite, 0 through 2; 0 selects greedy |
| Top-p | 0.95 | finite, greater than 0 through 1; 1 disables |
| Top-k | 64 | integer, 1 through engine-advertised device limit |
| Min-p | 0 | finite, 0 through 1; 0 disables |
| Repetition penalty | 1 | finite, 1 through 2; 1 disables |
| Maximum output tokens | 4096 | positive integer up to runtime context capacity |
| Seed | random | blank or decimal unsigned 64-bit integer |

The device top-k limit depends on vocabulary/staging geometry; do not assume
1024 is valid merely because it is the global ceiling. Top-k 0 is invalid in
Kaplumba, unlike Unsloth's “off” convention. Preserve seed precision by encoding
it as a decimal string across JSON/JavaScript. Resolve a random seed per turn,
record it, and initialize that turn's RNG from the resolved seed. A fixed seed
repeats only with identical context/settings; regeneration does not promise a
different result with a fixed seed.

Define sampling order: final model logits/softcap → repetition penalty →
temperature → top-k → min-p → top-p → normalized draw. Penalize each distinct
token present in preceding user/assistant content, the current user message,
and the generated prefix once: positive logits divide by the penalty; negative
logits multiply; zero stays zero. Exclude system prompt and structural template
tokens. Tokenize message content separately for membership, and exclude actual
special/template token IDs even if typed by the user. Keep membership through
the full retained conversation, without a recency window.

Min-p keeps candidates whose temperature-scaled probability is at least
`min_p * maximum_probability`; compare relative exponential weights before
top-p. Keep equality at the threshold and always retain the maximum. Top-p
retains the token crossing the cumulative threshold after renormalizing min-p
survivors. Deterministic ties use ascending token ID. Greedy applies repetition
penalty before argmax and bypasses temperature/top-k/min-p/top-p and RNG.
With min-p 0 and penalty 1, keep the existing arithmetic and execution path;
existing seeded engine/CLI results must remain unchanged.

### R6 — System prompt and context

System prompt defaults empty, saves per chat, and is editable until the first
accepted user message. Then it stays locked, even after deleting/regenerating
answers; create a new chat to change it. Render using the installed checkpoint's
verified system-role template, preserving the existing no-system rendering
exactly. Unsupported templates fail explicitly rather than ignoring the prompt.

Continue the active chat incrementally using the existing KV state. Switching,
restart recovery, edit, or regeneration reconstructs the retained prefix once
using stored token IDs and valid template terminators; then normal turns resume
incrementally. Preserve exact generated tokens instead of re-encoding displayed
text. A cancelled partial response is a closed assistant turn for subsequent
messages. Reconstruct the system prompt, penalty membership, and positional
bookkeeping consistently. Rebuild through bounded existing prefill chunks; do
not allocate scratch proportional to the full conversation.

Use the runtime engine context limit (currently 32768, not older specs' 8192).
Before mutation or generation, check exact retained-prefix + new template/input
+ reserved output budget against capacity. Reject overflow with used/needed/
reserved/limit counts, retain the draft and history, and offer a new chat or a
smaller output budget. Never drop old messages automatically.

### R7 — Cancellation and connection lifecycle

Stop, refreshing, disconnecting, selecting another chat, starting a new chat,
and deleting the active chat all cancel the active run first. Preserve a partial
response as stopped/interrupted, save it, and then switch; deletion subsequently
removes the selected chat. Empty partial responses remain explicit interrupted
turns with a regenerate action, not successful blank answers. Accepted user
messages remain. Do not continue generation in the background.

Check cancellation between bounded prefill chunks and decode steps, waiting for
already-submitted GPU work before releasing state. Exactly one terminal event
wins a completion/stop race. A disconnected client cannot replay generation by
reconnecting. Later page loads fetch the durable transcript instead.

### R8 — Concurrency, errors, and observability

Multiple tabs share saved data and one active client lease. Additional tabs may
read; simultaneous generation receives busy immediately, never queues. Mutations
use chat revisions to reject stale edits. A run belongs to its initiating
connection; disconnecting a different tab must not cancel it. Switching while
busy from another tab requires an explicit stop through the same API.

Show precise input, model, context, storage, and connection errors, preserving
drafts and partial text. Unknown network outcomes trigger a state fetch before
retrying; request IDs prevent duplicate user messages or runs. An unrecoverable
GPU error marks the model unavailable and requires restarting the server.

Show server-authoritative context usage/limit, TTFT measured from accepted run
through first visible non-empty text (including required context rebuild), and
generated tokens/second with its measurement interval documented. Show pending
or unavailable before measurement; preserve engine phase timing separately.
Count tokens from generation IDs, not text characters or network chunks.

## Acceptance criteria

1. A local launch serves the built UI offline, loads one model once, and supports
   a coherent multi-turn chat with incremental prefill. Existing CLI modes pass
   their regression checks. Another model process receives exit 75.
2. Browser checks at 1440, 768, and 360 px demonstrate dark-only layout, drawers,
   keyboard/IME handling, Markdown/code copy, streamed output, scroll behavior,
   and all selected actions. Keyboard focus, labels, and errors are accessible.
3. Create/rename/delete/restart/switch work against server files. Atomic-write,
   disk-full, malformed-file, stale-revision, crash-checkpoint, duplicate-request,
   and two-tab cases are exercised without duplicate runs or false save success.
4. Neutral sampler settings reproduce existing greedy/seeded token fixtures.
   Non-neutral min-p and penalty tests exercise real production GPU entry points
   against the specified reference distribution, including negative logits,
   threshold equality, repeated tokens, history scope, and greedy penalty.
5. System prompt rendering, exact-token history replay, and next-turn context
   are correct after switching, restart, stop, edit, and regeneration. Exact-fit
   context succeeds and one-token overflow rejects without data loss.
6. Stop/disconnect/navigation during prefill and decode save partial output and
   release the active-run lease after in-flight GPU work finishes. Stop/finish
   races produce one terminal record. Tests prove no background continuation.
7. Measure TTFT, tg/s, pp/s, and OS `phys_footprint` for CLI baseline versus UI
   on the same prompts/settings using interleaved A/B runs (at least five pairs),
   medians and ranges. Include 1k/2k/8k prefill and longest supported replay.
   Neutral sampling must keep the existing device path. If either throughput
   median regresses over 5% or warm TTFT grows over 50 ms beyond baseline spread,
   profile and resolve before acceptance. No model duplication, score matrix,
   retained GPU scratch pool, or context-dependent scratch growth is permitted.
8. Every assertion of test coverage includes an observed deliberate failure of
   the actual branch under test, followed by restoration and a passing run,
   recorded in implementation notes per AGENTS.md §3.4. These are planned
   criteria, not present coverage claims.

## Open questions

None. Technical defaults above were selected under the user's authorization to
choose and document implementation details. Any scope change requires amending
this specification before implementation.

## Current implementation evidence

- **1 — Partial.** The optional embedded web package builds and serves its UI
  offline in router tests. Real-model startup and a second model-process check
  still need the T12b4 GPU run.
- **2 — Partial.** Chrome screenshots cover 1440×1000, 768×1024, and 360×800;
  the fake-engine browser smoke covers sampling and a streamed response. Safari
  browser evidence remains open.
- **3 — Partial.** CRUD, revisions, persistence recovery, and navigation have
  automated coverage. Disk-full and two-tab browser acceptance remain open.
- **4 — Partial.** Protocol and sampler boundary tests pass; real production GPU
  sampling acceptance remains open.
- **5 — Partial.** Exact replay validation and cache-reuse selection are tested;
  real-model continuation, restart, and exact-fit/overflow acceptance remain open.
- **6 — Partial.** Worker/server cancellation tests and a browser socket-loss
  check pass; model prefill/decode stop races remain open.
- **7 — Pending.** No real-model A/B performance or `phys_footprint` runs were
  made because current GPU availability is below the 14 GiB load gate.
- **8 — Partial.** Negative controls are recorded for cache selection/reset,
  missing assets, and browser disconnect recovery. This does not claim that
  every acceptance assertion has been sabotage-verified.
