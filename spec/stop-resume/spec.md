# Stop while processing: resume from the previous message

## Goal

When the user stops a reply while Studio is still processing the prompt
(before any output), the next request must process only the new prompt, never
the whole conversation again. The engine keeps a guaranteed state at the end of
the previous message (the start of the latest turn), falls back to it on Stop,
and trims the cancelled prompt's partial KV. The stopped message returns to the
composer.

## Findings (2026-12-08, live engine `src-68c3ba9f…`)

- Warm conversation, stop mid-prefill, then a new message: the engine reused the
  history (8,416 of 13,297 tokens). The re-processed 4.9k tokens were the
  **stopped prompt itself**, which Studio keeps in the chat as an unanswered
  message and re-sends ahead of the new one.
- Cold conversation (history not cached, e.g. after reopening a chat): stop
  mid-prefill → next request reused only the 3,008-token system prefix of 9,559:
  **the whole conversation was re-processed**. Raw backend: cancel a 26k-token
  cold prompt at 20,480 → resend reused 0 (identical or extended prompt).
- Cause: mid-prefill progress checkpoints are *optional* and skipped while the
  memory governor refuses growth (`kv-48k-peak-trim` T3, `backsOffOptionalCheckpoint`).
  Live governor: `growth_allowed=false`, `system_pressure=warning`, 845 denied
  reservations. `studio-zero-recompute` T4's Stop retention keeps the latest
  checkpoint, of which there is none. The only mandatory states are the head
  (system prompt end) and the prompt's replay point (end of the prompt).
- `Cache::keepStoppedState` marks `stoppedTip = blocks.back()`, keeping the
  cancelled prompt's partial KV hot although, without a state, it cannot be
  resumed from.

## User decisions (2026-12-08)

1. "Use the previous message as a checkpoint and trim the KV cache till that
   message."
2. A message stopped before any answer leaves the chat and its text (and
   attachments) returns to the input box.

## Non-goals / restrictions

- No change to stops during output (decode): zero-recompute T4 behaviour stays.
- No change to sampling, KV format, or memory budgets; the new state is one
  ordinary state per request, like the head's.
- Engine work on branch `multi-tab-kv` in `~/.kaplumba/work/multi-tab-kv`
  (the deployed engine's lineage); do not edit other specs' trees.

## Requirements

- **R1 — Turn boundary (backend).** The backend computes `turn_tokens`: where
  the latest user message opens (the last user-role turn opening before the
  generation prompt), 0 when there is none or it equals the head. Sent to the
  engine with each request.
- **R2 — Protocol.** Request frame gains `u32 turnTokens` after `headTokens`;
  protocol version 17 → 18 in engine and backend; validation as headTokens
  (`< promptTokens`); goldens updated.
- **R3 — Mandatory state (engine).** The engine plans an ordinary (non-
  disposable, never backed off) state at the turn boundary (rounded down to a
  32-token block) whenever it lies past the request's restored state.
- **R4 — Stop before output (engine).** A request cancelled or stopped before
  its first generated token keeps the deepest state at or below the turn
  boundary (the new turn state, or the restored state it started from) as its
  stopped state, and erases its own published KV blocks beyond that state
  (those without states or children and not used by another request).
  Stops after output keep today's behaviour.
- **R5 — Studio.** A message stopped before any assistant output is removed
  from the chat and its text and attachments are put back in the composer.
- **R6 — Tests.** Engine unit tests for R3/R4 (cache-level), protocol round-trip
  + goldens, backend unit test for `turn_tokens`, page test for R5, each
  sabotage-checked. Live: cold and warm stop-then-new-message scenarios.

## Acceptance criteria

- Cold: history not cached, send a new message, stop mid-processing after the
  turn boundary was passed, send another message → `cached_tokens` ≥ turn
  boundary − 32 (history reused), not the system prefix.
- Warm: stop mid-processing, send a new message → `cached_tokens` ≥ previous
  conversation − 32, and the stopped prompt is not in the request.
- After a stop before output, `kv.pages_cache` does not keep the cancelled
  prompt's partial blocks (trimmed).
- All engine, protocol and backend tests pass; Studio works end to end.

## Open questions

None.
