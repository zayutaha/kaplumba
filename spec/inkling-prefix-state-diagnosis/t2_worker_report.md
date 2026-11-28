# T2 worker report

## Implementation

- Added `SPLASH_CACHE_LIFECYCLE_TRACE` instrumentation in `runtime/engine/Cache.cpp`, `Cache.hpp`, and `Engine.cpp`. When enabled, the cache opens the path named by the same environment variable and writes bounded JSONL records. With the flag off, the recorder member, lookup request-ID argument, includes, and trace calls compile out; the trace-off state-removal wrapper is inline.
- Events cover capture scheduling, awaited and memory capture cuts, capture publication results, state publication acceptance/rejection, checkpoint retirement, state reclaim and pending reclaim, invalidation, disk-copy removal, state removal during KV/subtree/poison cleanup, lookup selection, lost-state detection, and junction selection. Identity is the cache's 128-bit block-identity digest, which incorporates its cache salt. No per-token/decode or verbose KV-page events are emitted.
- The recorder reserves room for `trace_incomplete` within both the 512-record and 128 KiB limits. It stops recording after overflow or file errors, uses fixed stack storage for each record, catches no exceptions because its path is `noexcept`, and does not affect inference control flow.
- The guarded fixture in `dev/tests/engine/engine_cache_test.cpp` uses real Cache operations to verify publication/capture and lookup fields, removal followed by a miss and republish followed by a hit, record-cap and byte-cap markers, continued fixture execution, and both ordinary and capped traces.

## Verification

- Default engine-cache fixture: built and passed at `/tmp/inkling-prefix-state-diagnostic-t2/build/engine-tests/engine-cache` without the trace flag. The default binary has no `CacheLifecycleTrace` symbols.
- Diagnostic engine-cache fixture: built with `-DSPLASH_CACHE_LIFECYCLE_TRACE` and passed at `/tmp/inkling-prefix-state-diagnostic-t2/build/diag/engine-tests/engine-cache`.
- Full isolated diagnostic engine: built at `/tmp/inkling-prefix-state-diagnostic-t2/build/diag-engine/splash` with the trace flag. Its build identity is recorded in `build/diag-engine/engine/build-identity.json`; source SHA/build ID is `095ce96995a46181d28698f4b170ea0ee3dfb57ba32a0d3e0daf68cd342f1891`.
- Verified all 118 files under `runtime/metal/` byte-identical to the build-matched parent source before reusing its shader libraries. The isolated libraries match the parent hashes: `splash.metallib` `eb4f453e238e9b62f2d91ca5813406974c04cf716eab1e6c9339da4954483694`; `host-step.metallib` `8e177c753e2051cd8a31c79bf031b3fae8daf04f5564ced9fc37db064bdfe51a`.
- `git diff --check` passes. No model was loaded, no service or installed file was touched, and no live request was made.

## Coordinator handoff

The isolated binary and fixture evidence are ready for coordinator-owned capture. The saved Studio sequence has not been run. Its trace must be checked for a `trace_incomplete` marker and both file caps before attribution; an incomplete capture cannot establish a lifecycle cause.

## Coordinator verification before live capture

- Sabotaged the fixture's required `state_publish` expectation to `state_publish_sabotaged`, rebuilt, and ran `build/diag/engine-tests/engine-cache`; it failed with `required cache lifecycle event was not recorded` (exit 1). Restored the exact test source, rebuilt, and both diagnostic and default fixtures passed.
- The first full diagnostic relink attempt correctly refused to compile Metal because this Mac has no Metal compiler. Reused only the already-built libraries after confirming every `runtime/metal/` source matches the build-matched parent; rebuilt all C++ engine objects and linked the diagnostic binary. Exact identity verification now passes: `src-67fb4e75d565db220f12615586c914e729ef09e9b1b1ea55d52449f6a561beea`.
- Final library hashes remain `splash.metallib` `eb4f453e238e9b62f2d91ca5813406974c04cf716eab1e6c9339da4954483694` and `host-step.metallib` `8e177c753e2051cd8a31c79bf031b3fae8daf04f5564ced9fc37db064bdfe51a`.
- Live saved-sequence capture is still pending coordinator execution; do not mark T2 complete until the trace is complete and the original service is restored.

## Final diagnostic capture

- Fixed a first live-test failure before accepting any trace: capture scheduling/cut hooks used `blockAt()` before publication, which could throw `state boundary KV block is not published`. Diagnostic-only hooks now log those boundaries with no block ID, and rejected capture results do not perform a block lookup. The exact four requests then completed through the original Studio gateway; the server remained ready.
- Root identity in events now walks to the first KV block so the digest reflects the request's cache salt. The fixture uses a nonzero test salt and fails if the trace contains only zero identity. Diagnostic and default engine-cache fixtures pass.
- Exact final diagnostic binary identity: `src-0a0a94de1258d2fb18916192d8b3482baf052ae620e6af7b5a254709ffe5e26c`. Shader libraries remain the verified parent binaries listed above.
- Final replay trace: 44 records, 6,277 bytes; no `trace_incomplete` marker. All four saved requests completed. It recorded state capture/publication at 2,912 and 2,944 tokens, lookup resume at 2,944 for requests 2/3, then a 2,912-token resume for request 4. The 128-bit root identity was `79ccad84b14e675075176728992447f0` for those events.
- An earlier safe replay of the same four bodies completed with 33 records / 4,669 bytes but request 4 recorded `lost_state` at 2,912 after state 91 had been reclaimed during request 2. This did not recur in the final replay: request 4 selected state 91 at 2,912. That run-to-run difference is real; one replay does not establish stable cache retention. It points to state reclaim under changing per-request branch shape, not a guaranteed prompt-template invalidation. Keep both traces when diagnosing the policy.
- An earlier unsafe-instrumentation run stopped request 1 and triggered a backend restart; it is invalid and not evidence about production cache behavior. Original service was restored after the final capture and verified at build `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, BF16 KV, Studio HTTP 200.
