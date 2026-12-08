# Studio: multi-tab KV without wiping other tabs

## Goal

The user can keep several Studio tabs (on any device) open and send a message
from any of them without waiting on another tab and without destroying another
tab's cached conversation KV. KV must never pile up: at most two conversations'
KV are protected at once, and closing a tab or starting/opening another chat in
a tab frees the KV that tab no longer needs.

## Context (2026-12-08, live Studio)

- `newChat()` / `openChat()` in `studio.html` call `purgeSharedPrefix()`,
  which POSTs `/v1/cache/purge` with the rendered shared prefix. The engine
  (`Cache::purge`) keeps exactly **one** probed chain and erases every other
  block and state. So any tab opening/starting a chat erases every other tab's
  conversation KV.
- `Cache::purge` refuses atomically (`409 engine_busy`) while any request,
  transfer or cache write is in flight. Studio retries every 250 ms for up to
  8 s; once the other tab's reply ends the purge lands and wipes the KV that
  reply just built.
- Engine: `--max-concurrent-requests 2`; live build `src-34840dbb…` =
  `~/.kaplumba/work/kv-opt-lossless` commit `7fd28e5`.
- Backend `POST /v1/cache/purge` (loopback-only through the gateway) accepts
  `tokens` as uint32 values (`0..0xFFFFFFFF`) and forwards them unchanged.

## User decisions (2026-12-08)

1. At most **2** conversations' KV protected at once (LRU by last message sent).
2. A conversation with no message sent for **30 minutes** loses protection.
3. If 2 requests are already running, a 3rd tab's message **queues** (engine
   stays at 2 concurrent requests); no tab is stopped.
4. Background tabs' KV **may spill to the SSD cache** (existing 4 GB tier).
5. Switching to another saved chat in a tab **evicts** the left chat, same as
   New chat.
6. The same chat open in two tabs **counts once**.
7. A tab that disappears without saying so (crash, sleep) is treated as closed
   **30 s** after its connection drops.
8. Tabs on **all devices** count equally. The purge endpoint itself stays
   loopback-only.
9. No spec review requested; implement and test end to end.

Open question from the interview (displacement notice) was not answered; the
implementation decides: **silent** (the displaced chat re-reads on its next
message, which Studio's prefill progress already shows).

## Non-goals / restrictions

- No change to sampling, answers, KV format, or quantization.
- No reload of the model on purge; no change to idle weight release.
- No engine protocol version bump and no change to the Python backend: the
  live backend keeps running unchanged; only the engine binary, the gateway
  and the page change.
- Do not edit files owned by other in-flight specs (`kv-q8-rolling-trim`,
  `studio-zero-recompute`) in their trees; engine work happens in a separate
  worktree branched from the live commit `7fd28e5`.
- The purge stays atomic and refused while busy; the gateway retries, the
  client never waits on it.
- Never erase a chain that a live, protected tab needs.

## Requirements

- **R1 — Multi-chain keep (engine).** A purge keep list may be a sequence of
  segments `0xFFFFFFFF, s0, s1, s2, s3, chain…` (s0..s3 = that chain's 128-bit
  hashed salt, little-endian u32 words). The engine probes each chain with its
  own salt and keeps the union of matched chains. A list that does not start
  with the sentinel behaves exactly as before (frame salt). A segment whose
  header is truncated is ignored. `keptBlocks` reports the union size.
- **R2 — Tab lease.** Each Studio tab holds a lease on the gateway via one
  WebSocket (`GET /studio/kv/lease?tab=<id>`; amended from SSE because of the
  browser's 6-connections-per-host limit). The gateway pings every 5 s; no
  answer for 10 s counts as a dropped connection. The lease ends 30 s after the
  connection drops, or immediately on an explicit release (`pagehide` beacon
  `POST /studio/kv/release`).
- **R3 — Keep reports.** A tab reports what it needs kept with
  `POST /studio/kv/keep {tab, chat, salt, tokens, model, sent}`: `chat` is
  the chat id (null for an empty New-chat tab), `tokens` the rendered prompt
  tokens of its current conversation up to the next turn, `sent` true when
  the report follows a message the user sent. One entry per tab; a new report
  replaces the tab's previous one (so New chat / switching chats in a tab
  drops the old chat).
- **R4 — Protection policy.** Protected = (a) the 2 chats (deduplicated by
  salt+chat id, newest report wins tokens, last-sent = max across tabs) with
  the most recent last-sent time among live leases whose last-sent is within
  30 min; plus (b) the 2 most recent distinct prefix-only (chat null) chains of
  live leases. Nothing else is protected.
- **R5 — Purging.** (amended) The gateway purges only when a chain reported
  since the last purge is no longer protected (tab closed or lost, new or
  switched chat, cap displacement, 30-min idle), never because a chat grew. The
  purge keeps the protected chains joined as segments, waits for no chat
  completion in flight and ≥ 3 s after the last one, and retries `409`/`503`
  every 1 s. No purge while a live tab has not yet reported, or when no tab is
  known. Chats with images/PDFs (`media: true`, reported with their shared
  prefix tokens) cannot be expressed as token chains; while one is protected
  the purge is deferred instead of erasing its KV.
- **R6 — Studio no longer purges directly.** `newChat()`/`openChat()` send a
  keep report instead of calling `/v1/cache/purge`; after each completed reply
  the tab sends a keep report with `sent: true`.
- **R7 — No waiting on other tabs.** Sending from a tab never waits for a purge
  or for another tab's reply beyond the engine's own queueing.
- **R8 — Queued state.** A third concurrent request waits in the engine queue;
  the tab shows its normal "Preparing response…" state until it starts.

## Acceptance criteria

- Engine unit test: purge with two sentinel-joined chains keeps both and erases
  the rest; single chain unchanged; empty segments ignored; busy still refused.
  Sabotage (keep only the first segment) makes it fail.
- Gateway unit tests for the policy: cap 2, LRU, dedup across tabs, 30-min
  idle, 30 s disconnect grace, explicit release, prefix entries capped at 2,
  purge retry on busy, no purge without leases. Sabotage checks recorded.
- Live, two tabs A and B (isolated browser), each with a multi-turn chat:
  1. B sends while A is idle: A's next turn reuses its whole prompt
     (`cached_tokens` ≥ previous prompt − 64).
  2. B presses New chat: A's next turn still reuses its whole prompt.
  3. A and B send at the same time: both complete; neither waits for a purge.
  4. A third tab C chats: the least recently used of A/B loses protection
     after the purge; `kv.pages_cache` stays bounded (≈ two chats + prefix).
  5. Closing tab B: within ~30 s + purge, B's chat blocks are erased
     (`cache.purge.erased_blocks > 0`), A's prompt still fully cached.

## Open questions

None (displacement notice decided: silent).
