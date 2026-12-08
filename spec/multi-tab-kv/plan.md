# Plan: multi-tab KV

## Data flow

```text
tab (studio.html)                          gateway (studio_gateway.py)                 backend/engine
  EventSource /studio/kv/lease?tab=T  ---> LeaseBook: tab T live (conn open)
  POST /studio/kv/keep {tab,chat,salt,     LeaseBook.report(T, entry)
       tokens,model,sent}             ---> schedule purge (debounced)
  pagehide: sendBeacon /studio/kv/release  LeaseBook.release(T) -> schedule purge
                                           Purger thread:
                                             protected = policy(LeaseBook, now)
                                             tokens = join(chains, 0xFFFFFFFF)
                                             POST /v1/cache/purge {model,tokens,   ---> Cache::purge: probe each
                                                   cache_salt}                          segment, keep union
                                             409 -> retry 1 s
```

### Per-segment salt

Studio's salt depends on the chat's frozen memory snapshot
(`studioCacheSalt`), so protected chains can carry different salts, while a
purge frame carries one salt and erases everything it does not keep. So each
segment carries its own hashed salt in the token list:

```text
tokens = SEG(salt_a, chain_a) SEG(salt_b, chain_b) …
SEG(s, c) = 0xFFFFFFFF, s0, s1, s2, s3, c…   (s0..s3: the 128-bit hashed salt as four little-endian u32 words, lo first)
```

A list that does not start with the sentinel is the old single-chain form
using the frame's salt. The gateway hashes salts exactly as the backend does
(`request_fields.cache_salt`: blake2b, 16-byte digest, person
`b"splash-salt"`, little-endian); a test pins the gateway's hash against the
backend function. No real vocabulary reaches token id `0xFFFFFFFF`, and salt
words that happen to equal it are fine: a segment header is located only at a
segment start (fixed 5-token header), never by scanning salt words.

## Engine (worktree `~/.kaplumba/work/multi-tab-kv`, branch `multi-tab-kv` from `7fd28e5`)

- `runtime/engine/Cache.cpp` `Cache::purge`: parse segments; for each,
  `probe(chain, PromptIdentity{{}, segSalt})`, union blocks. Rest unchanged.
- `runtime/engine/Protocol.hpp`: document the segmented form on
  `PurgeRequestFrame`. No wire change.
- `dev/tests/engine/engine_cache_test.cpp`: new test using `Prefixes`
  fixture (four independent one-page chains) incl. per-segment salts.
- Build: `make build/splash build/engine-tests/engine-cache -o build/splash.metallib -o build/host-step.metallib -j8`
  (Metal compiler absent; metallibs copied from the live install).

## Gateway (`~/.kaplumba/bin/stack-s93/root/server/studio_gateway.py`, mirrored to `studio-runtime/server`)

- New module `studio_kv_leases.py` (pure policy + purger thread, unit-testable
  with a fake clock and fake backend).
- `studio_gateway.py` routes: `GET /studio/kv/lease` (SSE, keepalive comment
  every 15 s; on disconnect → `LeaseBook.disconnected(tab, now)`),
  `POST /studio/kv/keep`, `POST /studio/kv/release`. Chat completions passing
  through mark `last_completion` for the debounce.

## Page (`studio.html`)

- `kvLease`: tab id (sessionStorage), EventSource open on boot after ready,
  auto-reconnect (EventSource does this).
- `reportKeep(sent)`: render `requestBody(toolSchemas(), chat|draft, "x")`
  through `promptTokens`, POST keep. Called from `newChat`, `openChat`
  (replacing `purgeSharedPrefix`), and after `generate()` finishes.
- `pagehide` → `navigator.sendBeacon('/studio/kv/release', …)`.

## Amendments (2026-12-08, during implementation)

- Lease transport is a WebSocket with gateway pings (see R2), not SSE.
- Purges are drop-triggered and deferred while a media chat is protected (see R5); `implementation_notes.md` has the reasons.

## Risks

- Keep reports carry up to ~131k tokens (~0.9 MB JSON): acceptable on LAN.
- Purge while the gateway's view is stale (tab finished but has not reported):
  debounce 3 s after the last completion; the next report fixes it, worst case
  the last answer re-prefills once.
- Other agents deploying a `splash` built from `kv-opt-lossless` would drop R1;
  then segmented lists degrade to "keep the first chain". Recorded in
  implementation notes; branch `multi-tab-kv` must be merged into their tree.

## Requirement → task

R1 → T1, T2; R2–R5 → T3, T4; R6–R8 → T5; acceptance → T6, T7.
