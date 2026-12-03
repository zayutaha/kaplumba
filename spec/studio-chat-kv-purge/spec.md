# Studio: free old-chat KV on New chat, keep the model resident

## Goal

When Studio opens a new chat or switches to a saved conversation, the engine
must drop the previous conversation's KV cache and state entries **without reloading the model**, while keeping the
exact shared Studio system prefix so the first reply of the new chat is still
fast. Separately, Studio must launch its backend with the engine's idle weight
release disabled, so the model stays in RAM when Studio sits idle.

## Context and measurements (2026-12-03, live Studio)

- Engine: `PID 42858`, build `src-50be1f…`, source tree
  `~/.kaplumba/work/studio-fine-kv.B9xzSk` (HEAD `72e0554`).
- Studio's shared prompt: `2,717` tokens total, of which `2,688` are the
  system/tools prefix (`84` KV blocks × `32` tokens).
- Cold prefill of that prefix: `4.6 s`; cached: `0.26 s`. A blind purge costs
  every new chat ~`4.4 s`, so the purge must keep the matched prefix.
- Live cache: `kv.pages_allocated=1196`, `kv.pages_cache=1185`,
  `allocated_bytes≈2.07 GB`, `state.entries=13`. Most of that is old-chat KV.
- Live weights: `idle_release_seconds=600`, `releases=2`, `restores=2`. The
  model has already been dropped and reloaded twice after 10 idle minutes.
- The manager (`~/.kaplumba/bin/studio-model-manager`) starts the backend
  without `--idle-release`, so the engine's 600 s default applies.

## User decisions

- Free the previous chat's KV memory on New chat (do not merely isolate it).
- Keep the shared Studio prefix; a blind purge is not acceptable.
- Old chats may re-read their KV after a purge.
- A busy engine is retried quietly for ~2 s, then the purge is skipped.
- The model stays resident when idle; only an explicit unload may release it.
- No quality loss, no KV quantization, no extra hardware.

## Non-goals / restrictions

- Do **not** reload the model or release weights on New chat.
- Do **not** erase blocks on the kept shared-prefix chain.
- Do **not** purge while any request, transfer, or cache/state write is in
  flight; refuse synchronously and change nothing.
- Do **not** add background purge machinery, pending queues, or timers in the
  engine. Refusal is immediate; retrying is the client's job.
- Do **not** change the model's answers, sampling, or context handling.
- Do **not** change the engine's default idle release for non-Studio
  deployments; only the Studio manager passes `--idle-release off`.
- Do **not** remove explicit unload (`POST /v1/memory/release`, model switch).
- No Python in engine/product code. Python changes are limited to the existing
  Splash backend/server (the project's engine client), which is already Python.

## Requirements

1. **R1 — Purge command.** The engine protocol gains a purge client frame that
   carries a correlation id, a 128-bit cache salt, and a token prefix to keep.
   The engine answers with the existing status JSON event under the same
   correlation id.
2. **R2 — Exact keep chain.** The purge probes the cache with the supplied
   tokens and salt and keeps exactly the matched block chain (plus their
   states). Everything else is erased leaf-first; states at erased blocks are
   evicted first. A prefix shorter than one block or a full miss keeps nothing.
3. **R3 — Real memory return.** After erasing, the engine compacts extents
   where needed and releases every empty extent but one runway, so
   `kv.allocated_bytes` actually falls rather than only `pages_cache`.
4. **R4 — Refusal is atomic.** If any request exists (queued or active), or any
   KV transfer / cache write / state write is in flight, the purge makes no
   change, records a busy refusal, and returns the status document with
   `cache.purge.last_busy=true`.
5. **R5 — Status.** `/status` gains a `cache.purge` object with cumulative
   attempts, successes, busy refusals, and the last purge's kept blocks,
   erased blocks, erased state entries, released bytes, and compactions.
6. **R6 — Backend route.** The Splash backend serves `POST /v1/cache/purge`
   with `{tokens, cache_salt}` (model optional), hashes the salt exactly as a
   chat request does, calls the runtime, and returns `200` with the purge
   counters, or `409 engine_busy` when `last_busy` is true.
7. **R7 — Gateway route.** The Studio gateway proxies `POST /v1/cache/purge`
   to the backend.
8. **R8 — Studio conversation changes.** `newChat()` and selection of a
   different saved chat fire a purge built from a minimal
   `[system, user "x"]` request body through the existing `promptTokens()`
   path, with the constant Studio cache salt. It retries on failure every
   ~250 ms for ~2 s, then stops silently. It never blocks the UI and never
   purges on boot before the model is ready.
9. **R9 — Idle residency.** The Studio model manager passes
   `--idle-release off` to the backend, so `/status` reports
   `weights.idle_release_seconds: null` and the weights are never released on
   a timer.
10. **R10 — Protocol version.** Engine and Python backend both move to
    protocol version 17; C++ goldens and Python fixtures are updated; a version
    mismatch is still rejected.
11. **R11 — Preserve the deployed image-span limit.** The work tree's
    `Protocol.hpp` and `server/protocol.py` both use `MAX_IMAGE_SPANS = 128`,
   matching the installed backend.

## Acceptance criteria

- After New Chat or a sidebar conversation switch posts the rendered Studio
  token sequence:
  - `cache.purge.last_busy=false`, `erased_blocks > 0` when conversation
    branches exist, and `kept_blocks` matches the rendered shared prefix.
  - `kv.pages_cache` falls to roughly the kept chain and `kv.allocated_bytes`
    falls by the released extent bytes. The original ~2.07 GB cache motivated
    a 1.5 GB savings estimate. The measured savings follow the cache actually
    present when the purge runs. The engine PID and `weights.restores` stay
    stable, and `weights.released=false`.
- The next chat request whose prompt starts with that prefix reports
  a `prompt_progress.cache` matching the retained blocks and
  reaches first token in ≤`0.5 s`; a cold prefill would be ~`4.6 s`.
- A purge sent while a request is streaming returns `409`, leaves
  `kv.pages_cache` unchanged, and is retried by Studio without an error toast;
  after the stream ends, the retry succeeds.
- After >10 minutes idle in Studio: `weights.idle_release_seconds=null`,
  `weights.released=false`, `weights.restores` unchanged, model answers
  immediately.
- `POST /v1/memory/release` still releases the weights.
- Protocol tests, engine-cache tests, and Python protocol tests pass; the
  golden file's frames all carry version 17.

## Open questions

None. Decisions taken above are confirmed by the user (2026-12-03).
