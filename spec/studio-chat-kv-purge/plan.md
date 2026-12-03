# Plan: Studio KV purge + always-resident weights

## Architecture / data flow

```text
Studio page (studio.html)
  newChat() / openChat()
    -> promptTokens([system, user "x"])  (existing /apply-template + /tokenize)
    -> POST /v1/cache/purge {tokens, cache_salt}
         |
         v
Studio gateway (studio_gateway.py)  --proxy-->  Splash backend (server.py)
                                                    |
                                                    v
                                              backend.purge_cache()
                                                    |
                                                    v
                                              runtime.purge_cache()
                                                    |
                              PurgeRequest(0x0007) over the SPLH socket
                                                    |
                                                    v
                                              NativeRuntime::handlePurge
                                                    |
                                                    v
                                              Engine::purgeCache
                                                    |
                                                    v
                                              Cache::purge
                                                probe(keep tokens, salt)
                                                erase everything else, leaf-first
                                                compact extents, release empties
                                                    |
                                                    v
                              StatusJsonEvent (same correlation id)
```

The keep set is the block chain matched by `Cache::probe(keepTokens, salt,
images={})`. `extendMatch` already drops the last token and only matches whole
`kv::kPageTokens` (32) blocks, so the live 2,717-token dummy prompt keeps the
first `84` blocks = the 2,688-token shared prefix. Clean-browser defaults in
the deployment test produced 2,804 tokens and retained 87 blocks (2,784 tokens).
When selecting a saved conversation, render a minimal prompt using its date
when available.

## Protocol

New client frame `PurgeRequest = 0x0007`, fixed 28 bytes, then tokens:

```text
 0 u64 correlationId
 8 u64 cacheSalt.lo
16 u64 cacheSalt.hi
24 u32 keepTokenCount
28 u32 keepTokenCount × keepTokenCount
```

`keepTokenCount` is bounded by `ProtocolLimits::maxPromptTokens` and the payload
length must be exactly `28 + 4 * count`. The engine answers with
`StatusJsonEvent{correlationId}` exactly like `ReleaseRequest`. Version moves
`16 -> 17`.

## Engine algorithm (Cache::purge)

1. Count the attempt. If `blocked` (Engine has any request, queued or active),
   `!requests_.empty()`, `transfersInFlight()`, or `writesInFlight()`, set
   `last_busy`, count a refusal, return `busy` with no changes.
2. `setWantedChains({})` — no request means no restore chain to protect.
3. Probe with the keep tokens and identity (empty images, supplied salt).
4. Snapshot `states_.entries`.
5. Enumerate `kv_.blockIds()` and sort by `chainLength` descending (children
   before parents). For each block not in the keep set:
   - `states_.evict(block)` (public no-throw wrapper),
   - erase if `erasable(block)` (`children==0 && !activeUsers && !held &&
     transfer==None`), else count it refused and leave it (its ancestors are
     then also skipped).
6. Compact extents (`compactExtent()` until false, capped at 64) and
   `releaseEmptyExtents(keepRunway=true)` to return Metal buffers.
7. Record last counts and success; return them.

`KvCache` gains `blockIds()` and `erasable()`. `CacheSnapshot` gains a
`CachePurgeSnapshot`. `Status.cpp::writeCache` writes `purge`.

### Why this frees memory

`reclaimEmptyExtents` destroys whole Metal buffers, but only extents with no
used pages. The shared prefix was allocated first; later chats fill later
extents. Erasing the later chats leaves those extents empty and they are
released. `compactExtent` handles the case where kept pages are scattered.

## Files and touchpoints

Engine tree: `~/.kaplumba/work/studio-fine-kv.B9xzSk` (git repo, HEAD 72e0554).

| File | Change |
|---|---|
| `runtime/engine/Protocol.hpp` | version 17, `FrameType::PurgeRequest`, `PurgeRequestFrame`, variant, fixed size, keep `maxImageSpans=128` |
| `runtime/engine/Protocol.cpp` | bounds, encode/decode, name, dispatch |
| `runtime/engine/KvCache.hpp/.cpp` | `blockIds()`, `erasable()` |
| `runtime/engine/Cache.hpp/.cpp` | `CachePurgeResult`, `CachePurgeSnapshot`, `purge()`, `CacheSnapshot.purge` |
| `runtime/engine/Engine.hpp/.cpp` | `purgeCache(tokens, salt)` gated on `requests_.empty()` |
| `runtime/engine/NativeRuntime.hpp/.cpp` | `handlePurge`, frame dispatch |
| `runtime/engine/Status.cpp` | `cache.purge` section |
| `dev/tests/engine/protocol_test.cpp` + `protocol_golden.txt` | round-trip, malformed payloads, version-17 goldens |
| `dev/tests/engine/engine_cache_test.cpp` | keep-chain, full purge, busy refusal, disk-only blocks |
| `server/protocol.py` | version 17, `PurgeRequestFrame`, encode + bounds, `MAX_IMAGE_SPANS=128` |
| `server/runtime.py` | `purge_cache()` waiter |
| `server/backend.py` | `purge_cache()` |
| `server/server.py` | `POST /v1/cache/purge` route + handler |
| `dev/tests/server/*` | Python protocol tests for the new frame/version |

Kaplumba repo:

| File | Change |
|---|---|
| `crates/server/src/bin/studio_model_manager.rs` | append `--idle-release off` to backend args |
| `spec/studio-rich-components/work/studio.html` | `newChat()` purge call + helper |
| `spec/studio-rich-components/work/studio_gateway.py` | proxy route |

Deployed tree: `~/.kaplumba/bin/stack-s93/root/server/` (`studio.html`,
`studio_gateway.py`); backend/engine at
`~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/`.

## Build and deploy constraint

The Metal compiler (`xcrun metal`) is absent, and the work tree's `.config`
records are stale, so `make` would try to rebuild all `.air` files and fail.
The existing `build/` has every engine object, `build/engine/libsplash.a`, and
both metallibs (`splash.metallib`, `host-step.metallib`). Therefore:

1. Regenerate `build/engine/BuildIdentity.hpp` with
   `python3 dev/tools/build_identity.py write --root . --header … --stamp …`
   and the exact constants from `make -n`.
2. Compile only changed `.cpp` files with the exact `ENGINE_CXXFLAGS` to the
   same object paths.
3. Recompile `runtime/main.mm` with `-include build/engine/BuildIdentity.hpp`.
4. `ar rcs build/engine/libsplash.a <changed .o>`; link `build/splash` with
   `clang++ main.o libsplash.a -framework Foundation -framework Metal -framework
   IOKit -framework IOSurface`.
5. Build tests by compiling their sources and linking against
   `libsplash.a` (the protocol test is standalone; engine-cache uses the CPU
   extent storage).
6. Copy `build/splash` to `$R/engine/splash` and the changed `server/*.py` to
   `$R/server/`, then restart the Studio manager/backend once.
7. Build the manager with
   `cargo build --release --package kaplumba-server --bin studio_model_manager`
   and install it as `~/.kaplumba/bin/studio-model-manager`.

If relinking fails only for want of a Metal-built object, fall back to
installing the command line tools' Metal compiler; no kernel sources change,
so the existing `.metallib` must be reused, not rebuilt.

## Risks and fallbacks

- **Extent fragmentation**: kept pages could pin many extents. `compactExtent`
  moves them; if it cannot (no receiver free pages), `released_bytes` is
  smaller but correctness holds. Acceptance requires ≥1.5 GB; live layout has
  the prefix first, so this is expected to pass.
- **Pinned states**: a pinned state at a purged block would block erasure.
  With no requests, leases are released; any refused block is counted and its
  ancestors remain, so no invariant breaks.
- **Busy races**: a request may arrive between the engine check and the erase.
  The frame is handled between commands on the engine thread, so no request
  can start mid-purge; the check is authoritative.
- **Token mismatch**: if Studio's settings changed and the dummy prompt does
  not match the cached prefix, the probe keeps less; the purge still frees
  memory, and the next reply pays a partial cold prefill. No correctness risk.
- **UI race**: `newChat()` stops a stream then purges; the backend retries for
  ~2 s. If the request is still winding down, the purge is skipped and memory
  stays until the next New chat, which is acceptable.

## Requirement -> task map

| Requirement | Tasks |
|---|---|
| R1, R10 | T1, T2, T3 |
| R2, R3, R4 | T4, T5, T6 |
| R5 | T7 |
| R6, R7 | T8, T9, T10 |
| R8 | T11 |
| R9 | T12 |
| R11 | T1, T8 |
| Acceptance | T13, T14, T15 |
