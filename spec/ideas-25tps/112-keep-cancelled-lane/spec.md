# Spec 112 — Keep the kept lane when a request is cancelled (Stop)

## Problem (MEASURED 2026-11-28, stack-s110, Studio web UI)
Stopping a reply cancels the request. `Engine::keepEligible` refuses any request that ends
`Cancelled`, so the engine drops its kept lane. The next turn then restores from the block
cache's last state snapshot, which is often far back:

- Stop after ~4,100 tokens of chat, resend at once: `input 4,123 · cached 2,432` → 1,691 tokens
  re-prefilled, TTFT 10.6 s (Studio UI matrix, step 9).
- Stop, then the page's warm-up: `released (mismatch)` → rebuild from ~900 tokens on 5–8k chats.

A cancel that arrives mid-cycle is already deferred: `settle` parks it in `pendingEnd`, the
in-flight cycle completes, then `finish(Cancelled)` runs. The lane is then at a cycle boundary,
the same state as after a normal finish.

## Change
- `SPLASH_KEEP_CANCELLED_LANE=1` (default off): `keepEligible` may keep a `Cancelled` request's
  lane; every other condition is unchanged (lane present, no restore, no pending end, resident KV,
  no images, published tokens, not suspended, cache can rekey).
- Server (`server/backend.py`): under the same flag, remember a cancelled reply's streamed token
  ids in `token_memory`, so the next turn re-renders the partial reply as the exact tokens the
  lane holds.

## Acceptance
1. Flag off: greedy MD5 identical to stack-s110 and to the unmodified reconstruction
   (short, chat4, mid, paste5k).
2. Flag on: the same four MD5s (the change only acts after a cancel).
3. Stop → follow-up: under the flag the follow-up resumes the lane (`cached ≥ input − new tokens`),
   and its greedy output is token-identical to the same follow-up computed without the lane.
   A sabotage (one character changed in the partial reply) must change the output MD5.
4. No memory increase (peak footprint within noise).
