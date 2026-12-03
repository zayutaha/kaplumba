# Tasks: Studio KV purge + always-resident weights

Status legend: `[ ]` todo, `[x]` done + commit hash.

## Engine (tree `~/.kaplumba/work/studio-fine-kv.B9xzSk`)

- [x] **T1 — protocol frame and version.** `runtime/engine/Protocol.hpp`:
  bump `kProtocolVersion` to 17, add `FrameType::PurgeRequest = 0x0007`,
  `PurgeRequestFrame {correlationId, cacheSalt, promptTokens}`, add it to
  `ClientMessage`, add `kPurgeRequestFixedBytes = 28`, keep `maxImageSpans=128`.
  Test: compiles; `static_assert`/unit coverage in T3.
- [x] **T2 — protocol codec.** `runtime/engine/Protocol.cpp`: payload bounds,
  `encodePurgeRequest` + `decodePurgeRequest` (count bound, exact length,
  token values), `frameTypeName`, client dispatch. Test: T3.
- [x] **T3 — protocol tests and goldens.** `dev/tests/engine/protocol_test.cpp`
  adds a purge round-trip and malformed-payload cases; regenerate
  `dev/tests/engine/protocol_golden.txt` (all headers version 17, one
  `purge_request` line). Test: `build/engine-tests/protocol
  dev/tests/engine/protocol_golden.txt`.
- [x] **T4 — KvCache enumeration/predicate.**
  `runtime/engine/KvCache.hpp/.cpp`: `blockIds()` and
  `erasable(blockId)`. Test: engine-cache suite constructs a chain, checks
  ids and leaf/parent erasability.
- [x] **T5 — Cache::purge.** `runtime/engine/Cache.hpp/.cpp`: counters,
  `CachePurgeResult`, `CachePurgeSnapshot`, probe keep chain, leaf-first erase,
  state eviction, compaction loop (≤64), `releaseEmptyExtents(true)`, busy
  refusal. Test: engine-cache checks the keep chain, discarded tail and atomic busy
  refusal, and live T14 checks extent release and state eviction.
- [x] **T6 — engine entry + dispatch.** `runtime/engine/Engine.hpp/.cpp`:
  `purgeCache(tokens, salt)` refuses when `requests_` is non-empty;
  `runtime/engine/NativeRuntime.hpp/.cpp`: `handlePurge` calls it and answers
  with `StatusJsonEvent`. Test: compiles; live T14.
- [x] **T7 — status section.** `runtime/engine/Status.cpp`: `cache.purge`
  with `attempts`, `purges`, `busy_refusals`, `last_busy`, `kept_blocks`,
  `erased_blocks`, `erased_states`, `released_bytes`, `compactions`.
  Test: CPU engine-cache snapshot and runtime-status goldens. Engine T1–T7
  committed as `0a3ee15`.
- [x] **T8 — Python protocol v17.** `server/protocol.py`: version 17,
  `PurgeRequestFrame`, `_PURGE_REQUEST = struct.Struct("<QQQI")`, encode,
  bounds, `MAX_IMAGE_SPANS=128`. Test: `dev/tests/server` protocol tests.
- [x] **T9 — runtime/backend purge.** `server/runtime.py`: `purge_cache()`
  writes the frame and waits on the status waiter with the same correlation
  id. `server/backend.py`: `purge_cache(tokens, salt)` mirrors
  `release_weights` error handling. Test: Python unit tests with a fake peer.
- [x] **T10 — HTTP route + gateway.** `server/server.py`: `POST
  /v1/cache/purge`, validate `tokens`, hash `cache_salt`, call backend, return
  200 with counters or 409 `engine_busy`. Deployed
  `~/.kaplumba/bin/stack-s93/root/server/studio_gateway.py`: proxy the path.
  Test: `curl` against the live backend/gateway (T14).

  Backend T8–T10 committed as `335244c`. Gateway committed as `d2eebc29`.

## Studio and launcher (kaplumba repo)

- [x] **T11 — Conversation-change purge.** `studio.html` (deployed + repo copy): helper
  builds `requestBody(toolSchemas(), null, "x")`, calls `promptTokens`, posts
  `/v1/cache/purge` with the constant salt, retries 250 ms up to 2 s, skips on
  boot. `newChat()` and switching through `openChat()` schedule the purge.
  Source commits `d2eebc29` and `f89fdfad`. Live browser proof in T14.
- [x] **T12 — idle release off.**
  `crates/server/src/bin/studio_model_manager.rs`: add `--idle-release off`.
  Test: `cargo test --locked -p kaplumba-server --bin studio_model_manager`; inspect the
  spawned backend command. Built and installed manager commit `80e91bdc`.

## Verification and handover

- [x] **T13 — engine build + CPU suites.** Regenerate build identity, compile
  changed objects, relink `build/splash`, run `protocol` and `engine-cache`
  tests. Record the exact commands and any manual-link deviation.
- [x] **T14 — deploy + live purge proof.** Install engine/backend/gateway/UI,
  verify model files and Python imports before startup. Check `/status`
  around New Chat and saved conversation switches. Record pages, bytes,
  retained prefix, TTFT and a busy 409. See implementation notes.
- [ ] **T15 — idle residency + explicit unload.** After >10 min idle, confirm
  `weights.idle_release_seconds=null`, `released=false`, `restores` unchanged;
  confirm `POST /v1/memory/release` still releases and the next request
  restores.
- [ ] **T16 — notes and final commit.** Finish `implementation_notes.md` with
  measurements, deviations, and deployment commands; commit all engine, repo,
  and deployed-source changes with `spec/studio-chat-kv-purge: T<n> …`.
