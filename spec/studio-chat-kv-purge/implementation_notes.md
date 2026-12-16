# Implementation notes: Studio KV purge + always-resident weights

Running log. Newest facts first; keep specifics (paths, numbers, commands).

## 2026-12-03 — live conversation-switch and unload verification

- The user selected the locally available Inkling 2 Mini IQ3_S after the
  Unbound source file disappeared. Stopped the upstream recovery transfers.
  Studio serves `local/inkling-2-mini` at port 18821, Splash at 9321, and the
  model manager at 18822. The model runs in engine PID `50008` under manager
  PID `49864`.
- The installed Python release ships unchecked-hash bytecode. The first
  restart loaded an old `server.pyc` and the new purge route returned 404.
  Backed up the four affected bytecode files and recompiled with
  `py_compile.PycInvalidationMode.CHECKED_HASH`. Verified that the installed
  interpreter imports `find_route("/v1/cache/purge", "POST")`, the v17 protocol
  and both purge methods, then restarted the service serially. All later
  conversation-switch changes were deployed as HTML and needed no restart.
- Backend T8–T10 landed as `335244c`. The installed Python 3.13 interpreter
  ran 115 protocol/runtime tests with the pinned OpenAI test dependency in a
  temporary import directory. C++ engine-cache, native protocol and status
  tests also passed rebuilt from their individual `make` targets. An isolated
  Cache.cpp build with an empty keep set failed the purge test with
  “purge did not keep the matched prefix and erase its tail”.
- Live New Chat click after a 34,814-token test prompt dropped cached pages
  from 1,087 to 87 and allocated KV from 1,623,195,648 to 289,406,976 bytes.
  The purge returned 1,333,788,672 bytes, erased 1,000 blocks and left one
  state entry. Next reply reused 2,784 tokens, reached first token in 359 ms
  in Chromium, and showed 261 ms engine prefill. A control request made while
  the long prompt was active returned 409 with engine_busy and no successful
  purge. Wrong-origin and invalid-token requests returned 403 and 400.
- Live sidebar switch between two browser test conversations returned HTTP
  200, cut cached pages from 1,097 to 87 and released 1,060,110,336 bytes
  (1,349,517,312 to 289,406,976). It erased 1,168 blocks including
  disk-only entries, evicted seven state entries and retained the same 87
  prefix blocks. Neither purge changed the engine PID or weight residency.
  Sidebar support is committed as `f89fdfad`. The gateway reads HTML per
  request, so a browser reload fetches the fix without a service restart.
  A browser race test verified that a second sidebar selection cancels the
  first selection's busy retry and reselecting the open chat sends no purge.
- Live 32,768-token synthetic text completion on the deployed build recorded
  13 isolated decode samples. All showed 1,392 MiB / 1,459,617,792 bytes of
  active KV and 2,277 MiB / 2,387,607,552 bytes of total KV allocation. Engine
  identity reported `bf16`, `quantization: none`, and `scale_type: none`.
  Eight attention applications retain the full sequence and 40 use a
  1,024-token window. The BF16 payload floor at 32K is 1,184 MiB before
  retained replay windows and extent allocation.
- Clicked New Chat after the 32K test to remove its synthetic branch.
  Total allocations fell from 2,312,110,080 to 22,020,096 bytes and the
  purge reported 2,290,089,984 bytes returned. OS memory pressure during
  prefill had moved the Studio prefix off RAM. The purge retained all 87
  logical blocks and one state. The subsequent reply reused 2,784 tokens
  at 398 ms TTFT and left the restored prefix resident. The next reply
  reused 2,784 tokens at 236 ms. The model restore count stayed at one.
- Explicit POST to /v1/memory/release reported `released=true` with the
  idle timer disabled. A matching request restored the weights in PID
  `50008` and increased the restore counter from zero to one. A subsequent
  reply used the cached prefix at 230 ms. The idle watcher checks PID,
  native submitted/completed counts and weight state every five seconds.
  The six CPU weight-residency tests passed, including an idle-only check
  advanced far beyond the former ten-minute timer and an explicit release.
- Temporary verification files and the exact build/deploy scripts are in
  `/tmp/studio-kv-purge.wd7UfO`. `relink.py` performs the dependency-aware
  rebuild. `smoke.cjs` drives Chromium against Studio, including the
  `--switch-chat --existing-cache` path that exercises the live sidebar
  without starting inference. `idle-check.py` resets the observation window
  whenever a native request runs.

## 2026-12-03 — implementation and first deploy attempt

- Engine T1–T7 landed as `0a3ee15`. C++ protocol, engine-cache, and
  runtime-status suites passed. Splash v17 retains 128 image spans.
- Studio T10–T11 source landed as `d2eebc29`. Browser interception recorded
  zero purge requests on boot, two busy responses followed by a successful
  third POST at 510 ms, and eight busy requests over 1,799 ms before the
  two-second retry window expired. An existing draft was present. The gateway
  restricts this control route to loopback even in its public access mode.
- Manager T12 source landed as `80e91bdc`. Six manager tests passed and the
  release binary built with `cargo build --locked --release -p kaplumba-server
  --bin studio_model_manager`. The existing prepared-model directory override
  is paired with `KAPLUMBA_STUDIO_CURRENT_MODEL_ID` so an externally started
  Studio model can keep its existing API ID when moving back under the manager.
- A clean Studio browser rendered 2,804 prompt tokens and reused 2,784
  (87 whole blocks) on the existing model. One cached request measured 392 ms
  to first token. The earlier 2,688-token measurement used different Studio
  prompt settings. The purge obtains the prefix from the current rendering.
- Relinked build `src-3b1123a2be82affaed41c201a65867e5f5434c78a97f0ede721a77606fad428c`
  in `/tmp/studio-kv-purge.wd7UfO`. The relink used the existing archive and
  rebuilt every object whose compiler dependency record included a changed
  source or header. It regenerated BuildIdentity.hpp, recompiled main.mm,
  and linked Foundation, Metal, IOKit, and IOSurface. Both existing Metal
  libraries matched the deployed copies byte for byte.
- Initial deployment backed up all eight changed files to
  `~/.kaplumba/bin/backup-studio-chat-kv-purge.eleygb01` and preserved the local
  HTML inline-math CSS by replaying only the Studio source delta. The engine
  stopped before the manager was started.
- The old engine had its model open after the GGUF disappeared from the
  filesystem. Startup failed on the now-dangling prepared-model symlink. The
  initial preflight checked API readiness and catalog metadata, which did not
  detect the missing backing file. Future deployment preflights should verify
  the target and draft symlinks resolve before stopping a running engine.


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
