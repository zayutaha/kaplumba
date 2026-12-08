# Implementation notes: `multi-tab-kv`

Running log, newest first.

## 2026-12-08 — T5–T7 page, deploy, live acceptance

- **Divergence: purges trigger only when a chain loses protection** (tab closed/lost, new or switched chat, cap displacement, 30-min idle), never because a chat grew. Reason found while writing the page: chats with images/PDFs cannot be expressed as a token keep list (the gateway returns no token ids for them, and the engine keys those blocks by image identity too), so purging after every reply would erase a PDF chat's KV after each answer (~40 s re-read each turn). Media chats are reported with `media: true` plus their shared-prefix tokens; while one is protected the purge is **deferred** (`stats.deferred_media`), not run. Known limitation: while a media chat stays protected, dropped chains are not purged until it is unprotected (≤ 30 min idle or displaced); the engine's memory governor still applies.
- Race fixed: a chat displaced before the purger thread observed it protected was never purged; `LeaseBook.reported_keys` now feeds every reported chain into `Purger.seen`.
- Page (`studio.html`): per-page-load tab id (not sessionStorage: duplicated tabs copy sessionStorage), websocket lease opened from `poll()` once ready, `reportKeep()` after `newChat`/`openChat` (replacing `purgeSharedPrefix`, which stays as the fallback) and after each reply, `pagehide` beacon release, `pageshow` (bfcache) reconnect. Reports use `studioUserMessage` (not `studioDraftMessage`, which would pin the next draft's date).
- Deploy: backups `~/.kaplumba/studio-runtime/engine/splash.bak.20261208-1025*`, `*.pre-multitabkv-*` beside the gateway/page in both `stack-s93` and `studio-runtime`. Manager restart: `kill -TERM` the manager (it stops backend+gateway), relaunch detached with its env (`KAPLUMBA_SPLASH_RELEASE`, `KAPLUMBA_STUDIO_CURRENT_MODEL`, `KAPLUMBA_SPLASH_MODELS` — contains a space; captured with `ps -E -ww`) → `nohup ~/.kaplumba/bin/studio-model-manager --no-open > ~/.kaplumba/studio-manager-multitabkv.log`. Ready in ~8 s. Gateway bytecode is timestamp-based (no stale-pyc issue here).
- **Deploy-order hazard:** a gateway sending segmented keep lists to an engine without T1 makes the engine probe one chain starting with the sentinel → keeps nothing → wipes every chain, shared prefix included (performance only). Engine must be ≥ `18c25d0`; anyone redeploying `splash` from `kv-opt-lossless` must merge branch `multi-tab-kv`.
- Live acceptance (`live_tabs.cjs`, one headless Chrome profile, tabs A/B/C, effort low, max_tokens 160):
  1. A after B chatted: cached 3,232 of 3,357 (previous total 3,263). PASS.
  2. B New chat → purge (kept 105 blocks, erased 10); A next turn cached 3,360 of previous 3,370. PASS.
  3. A and B sent together: streams overlapped 4.4 s, both started 28–29 ms after the click (no waiting); A cached 3,616/3,723. PASS.
  4. Tab C chats: purge kept 116, erased 27 blocks, released 34.6 MB; `pages_cache` 134 → 116. PASS.
  5. Close C (protected): purge 0.5 s later (release beacon), erased 9 blocks, `pages_cache` 137 → 128; A next turn cached 4,096 of 4,111. PASS. (First draft closed B, whose chat 4 had already displaced → correctly no purge; test fixed.)
  - `live_crash.cjs`: SIGKILLed browser (no beacon) → purge 30.4 s later, erased 4 blocks. PASS.
- Effort-switch quick fix re-checked on the final page: high→low reused 3,296/3,427, low→instant 3,424/3,561. Patch kept as `work/effort-switch-quickfix.diff`.
- Final deployed copies of the gateway/page/policy/models.json are in `work/`.

## 2026-12-08 — T3/T4 gateway

- **Divergence from plan: the lease is a WebSocket, not SSE.** Chrome allows 6 HTTP/1.1 connections per host across all tabs; one EventSource per tab plus streaming completions would stall pages at ~3 tabs. WebSockets are outside that pool. The gateway pings every 5 s (`KV_PING_SECONDS`); browsers answer pings in the network stack, so throttled background tabs keep their lease. No pong for 10 s (`KV_SILENT_SECONDS`) = connection gone, then the 30 s grace. A sleeping laptop is therefore freed after ≤ ~40 s; a closed/crashed tab after 30 s (closed tabs also send a `pagehide` release beacon → immediate).
- Activity for LRU/idle = a message sent **or** the chat newly shown in a tab (opening a chat is intent to continue). A non-sent report for the same chat keeps the old activity time.
- Bug the HTTP test caught: a tab whose lease connected before its first keep report made the protected set empty → purge with `tokens: []` → wipes everything including the shared prefix. Fix: no purge while any live tab has not reported (`LeaseBook.protected` returns `may_purge=False`). Unit + HTTP tests cover it.
- With no tabs known the gateway never purges, so non-Studio clients' cache behaves as before.
- Sabotage results: policy — no chat cap, no cross-tab dedup (needed a stronger test: shared chat most recent in both tabs), no disconnect grace, no idle expiry, no debounce, no busy retry: each fails a named test. Gateway — no completion tracking → `test_purge_waits_for_running_completion`; no silent-drop check → `test_silent_connection_counts_as_gone`; disconnect never reported → two failures.
- Tests: `python3 -m unittest spec/multi-tab-kv/test_kv_leases.py spec/multi-tab-kv/test_gateway_kv.py` (`KV_LEASES_ROOT=<dir with server/>` to test a copy).
- The running gateway (PID 16981) still has the old module loaded until T6 restarts it; `studio.html` is read per request, so the page must work against the old gateway (404 on `/studio/kv/*` → old `purgeSharedPrefix` path).

## 2026-12-08 — T1/T2 engine (`18c25d0` on branch `multi-tab-kv`)

- `Cache::purge` parses segments `kPurgeSegment(0xFFFFFFFF), s0..s3, chain…` (`Cache.hpp` constants), probes each chain under its own salt, keeps the union. Non-segmented lists unchanged.
- Gotcha: on this hybrid model `probe().cachedTokens()` is 0 unless a recurrent state is published at the block end; the test fixture `SaltedPrefixes` publishes a `TestState` per chain.
- Sabotage: (a) `break` after the first segment → `segmented purge did not keep both chains and erase the other two`; (b) XOR 1 into salt word s0 → same failure (salted chain not matched). Reverted; passes.
- Build (fresh worktree, metallibs copied from `~/.kaplumba/studio-runtime/engine/`): `make build/splash build/engine-tests/{engine-cache,cache-property,persistent-cache,protocol,engine} -o build/splash.metallib -o build/host-step.metallib -j10` (61 s). Protocol test needs the golden path: `./build/engine-tests/protocol dev/tests/engine/protocol_golden.txt`.
- New binary `build/splash` build id `src-68c3ba9f50da8b5d6970d110bc84209991bcb79bbbb3ac26dca7dc213237ad18`.

## 2026-12-08 — pre-implementation facts

- Live engine build `src-34840dbb989903ca5291d512543d49c96f23d9a408ad1be9ed305c111e517f77` = `~/.kaplumba/work/kv-opt-lossless` commit `7fd28e5` (computed with `dev/tools/build_identity.py write` over each recent commit; HEAD `caaad9b` = `src-b258429a…`, not deployed). Engine work for this spec lives in worktree `~/.kaplumba/work/multi-tab-kv` (branch `multi-tab-kv`), so the deploy is live + this change only. **Whoever deploys next from `kv-opt-lossless` must merge branch `multi-tab-kv` first**, or segmented purges degrade to keeping only the first chain.
- Live processes: engine `splash serve-native` (PID 16906) under backend `server.server` (PID 16905, port 9321, `PYTHONPATH=~/.kaplumba/studio-runtime`), gateway `server.studio_gateway` (PID 16981, port 18821, `PYTHONPATH=~/.kaplumba/bin/stack-s93/root`), manager `~/.kaplumba/bin/studio-model-manager` (PID 75609).
- The deployed `studio.html`/`studio_gateway.py` (`stack-s93` == `studio-runtime` copies) are ahead of the repo's `spec/studio-rich-components/work/` copies; the deployed files are the source edited here.
- Same day, unrelated quick fix (user request, no spec): mid-chat thinking-effort switch no longer re-reads the chat (Studio keeps the chat's first effort in the template line and adds the template's own `Thinking effort level: X` line as a later system message). Live test: switch high→low reused 3,200/3,331 tokens, low→instant 3,328/3,461; control (fix off) 3,008/3,562 (shared prefix only). Backups `*.pre-effortsplit-20261208-*`.
