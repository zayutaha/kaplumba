# Implementation notes: Studio KV purge + always-resident weights

Running log. Newest facts first; keep specifics (paths, numbers, commands).

## 2026-12-03 — pre-implementation facts

### Live deployment

- Engine PID `42858`, binary
  `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26/engine/splash`,
  build id `src-50be1fb1596d450c10b0810b4e8dda667ea45ace22eb5fb7f1dce9c77cf5b0af`.
- Source matching that binary: `~/.kaplumba/work/studio-fine-kv.B9xzSk`
  (HEAD `72e0554`; `build/splash` byte-identical).
- Manager PID `29593` (`~/.kaplumba/bin/studio-model-manager`, built 30 Nov
  10:28 from `crates/server/src/bin/studio_model_manager.rs`).
- Gateway `http://127.0.0.1:18821`, backend `http://127.0.0.1:9321`.
- Backend protocol v16, schema 8. Installed `$R/server/protocol.py` has
  `MAX_IMAGE_SPANS=128`; the work tree had 64.
- Studio cache salt string: `inkling-studio-system-prefix-v1`; hashed by
  `request_fields.cache_salt` with `blake2b(digest_size=16,
  person=b"splash-salt")`, little-endian.
- Live cache: `pages_allocated=1196`, `pages_cache=1185`,
  `allocated_bytes≈2.07 GB`, `state.entries=13`; footprint ~2,467 MB.
- Live weights: `idle_release_seconds=600`, `releases=2`, `restores=2`.

### Measured prompt shape

`/apply-template` with the live system+tools and a one-character user message
returns `2,717` tokens. `Cache::extendMatch` uses
`(tokens-1)/32` blocks, so it matches exactly `84` blocks = `2,688` tokens,
the shared system prefix. The user tail (~29 tokens) is not kept.

### Build environment (important)

- `xcrun -sdk macosx clang++` works (Apple clang 21).
- `xcrun -sdk macosx metal` is **missing**.
- `build/` already holds all engine objects, `engine/libsplash.a`,
  `splash.metallib`, `host-step.metallib`, and `build/splash`.
- `make -n build/splash` wants to rebuild every `.air` because the
  `.config` records are stale, so do **not** run the normal make target.
- Manual path: regenerate `build/engine/BuildIdentity.hpp`, compile changed
  `.cpp` files with
  `-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4`,
  recompile `main.mm` with `-fobjc-arc -include build/engine/BuildIdentity.hpp`,
  `ar rcs` the archive, then link with the four frameworks.
- `.venv` does not exist in the work tree; use `python3` for
  `dev/tools/build_identity.py`.
- Existing test binaries: `build/engine-tests/protocol` (standalone),
  `build/engine-tests/engine-cache` (CPU extent storage).

### Engine facts confirmed in source

- `Cache::probe` is side-effect-free apart from lookup counters and returns the
  matched block chain; `Cache` is a friend of `CacheProbe`.
- `KvCache::erase` throws if the block has children, active users, a holder,
  or a transfer. It releases the page to the pool.
- `KvCache::subtree` is postorder (children first) and returns empty if any
  descendant is active/held/transferring.
- `KvCache` exposes `chainLength` (depth), `key().parent`, `children`,
  `contains`, `generation`; no block enumeration — add `blockIds()`.
- `StateCache::evict(kvBlock)` is the public no-throw wrapper around the
  private `erase(kvBlock, false)`; it refuses pinned states.
- `Cache::releaseEmptyExtents(true)` calls
  `KvPool::reclaimEmptyExtents(keepRunway=true, max, no form)`, which destroys
  whole Metal buffers and keeps one empty extent per form.
- `Cache::compactExtent()` moves pages within already-allocated extents (no
  new allocation), calls `pool_.compactExtent`, then `followMoves` updates
  block and request page references.
- `Cache::transfersInFlight()` and `writesInFlight()` are the in-flight gates.
- `Cache::requests_` is `std::unordered_map<uint64_t, Request>`; `Engine` has
  its own `requests_` that also holds queued (not yet admitted) requests.
- `Engine::releaseWeights` uses `weights_.release(now, idle(), false)`;
  `--idle-release off` parses to infinity, and status writes `null` for it.
- `Status.cpp` comment: "idle_release_seconds is infinite with
  --idle-release off, and so null."

### Protocol facts

- C++ `kProtocolVersion = 16`; client frames Request `0x1`, Cancel `0x2`,
  MaskResponse `0x3`, StatusRequest `0x4`, ReleaseRequest `0x5`, Stop `0x6`.
- `ReleaseRequestFrame` is `u64 correlationId`, answered by
  `StatusJsonEvent{correlationId}` with the full status JSON.
- Request salt layout: `u64 lo` then `u64 hi` at offsets 86/94.
- `ProtocolLimits::maxPromptTokens = 1<<20`.
- Python `PROTOCOL_VERSION = 16`, same frame numbers; `_RELEASE_REQUEST =
  struct.Struct("<Q")`.
- Golden file `dev/tests/engine/protocol_golden.txt` embeds the version in
  every hex line (bytes 4-5, currently `1000`); all lines must move to `1100`.
- Python `wire.serialize_message` dispatches dataclasses; add
  `PurgeRequestFrame`.
- Backend control route model: `POST /v1/memory/release` is `fieldless=True`,
  handler `_post_memory_release`; it returns 409 `engine_busy` when the engine
  cannot release.
- Gateway `do_POST` proxies only `/apply-template`, `/v1/chat/completions`,
  `/v1/completions`; add `/v1/cache/purge`.
- Studio `promptTokens(body)` posts `_splash_token_ids:true` to
  `/apply-template`; the gateway renders then tokenizes with
  `add_special:false, parse_special:true`.
- `requestMessages(null, "x")` builds the system message plus one user turn;
  it uses `new Date().toDateString()` for a fresh object. The live system
  prefix includes tools and the date line.

### Decisions not in the original plan

- Keep the dummy prompt's full token list. `extendMatch` already truncates to
  whole 32-token blocks and drops the last token, so the dummy user tail is
  not kept in the live template. A prefix shorter than one block keeps
  nothing.
- Record `last_busy` rather than a new result event; the status document is
  built synchronously in `handlePurge`, so it describes that purge.
- Gate the purge in `Engine::purgeCache` on `requests_.empty()` as well as in
  `Cache::purge`, because queued requests can hold admission probes/wanted
  chains without appearing in `Cache::requests_`.
- Clear `wanted_` chains at the start of a successful purge.

## Commands

Build identity (adjust constants only if the Makefile changes):

```bash
cd ~/.kaplumba/work/studio-fine-kv.B9xzSk
python3 dev/tools/build_identity.py write --root . \
  --header build/engine/BuildIdentity.hpp \
  --stamp build/engine/build-identity.json \
  --constant 'runtime=qwen-hybrid-dflash8' \
  --constant 'engine_cxxflags=-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' \
  --constant 'engine_objcxxflags=-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -fobjc-arc' \
  --constant 'engine_linkflags=-framework Foundation -framework Metal -framework IOKit -framework IOSurface' \
  --constant 'production_metalflags=-std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4'
```

Live status:

```bash
curl -s http://127.0.0.1:18821/status | python3 -m json.tool | head -80
curl -s http://127.0.0.1:18821/status | python3 -c 'import json,sys;d=json.load(sys.stdin);print(json.dumps({"kv":d["kv"],"cache":d["cache"].get("purge"),"weights":d["weights"]},indent=1))'
```
