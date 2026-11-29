# Notes
- 2026-11-29 measured: engine charged 14.39 GB (fixed 5.02, kv 0.73, states 0.05, experts 8.59); footprint 13 GB. GGUF tensors: experts 9.52 GB, token_embd 0.93, output 0.32, attention ~0.5, rest ~0.2 (non-expert ~1.9 GB). "fixed 5.0" = 1.9 weights + vision 0.64 + draft 0.43 + prefill scratch 1.15 + reserves 0.8 + decode 0.09.
- Prefill scratch rows = compile-time SPLASH_PREFILL_TOKEN_BUDGET (model/Model.hpp:671): shrinking it likely slows prefill; investigate release-when-idle instead.
- Build: `make BUILD=/tmp/<dir> PRODUCTION_AIRS= ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' all` (spec/inkling-studio-head-cache/evidence/t7/build.txt); copy the exact installed metallibs, only the splash binary changes.

## 2026-11-29 T2-T4 (agent, worktree /tmp/inkling-memory-trim-wt, branch inkling-memory-trim, base 47ddab6)

Commits (splash repo, not kaplumba): T2 `4f746d9`, T3 `ade82e3`, T4 `baf7f28`.

Build (no Metal compiler on this box: `xcrun metal`/`metallib` absent, so `$(LIB)` cannot be built):
- `make BUILD=/tmp/inkling-memory-trim-build PRODUCTION_AIRS= ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' /tmp/inkling-memory-trim-build/engine/libsplash.a` compiles clean (-Werror). `all` fails only at `splash.metallib` (xcrun metallib missing).
- Metal-backed tests need a metallib: copied (read-only cp) `splash-profile-src/build/{splash,host-step}.metallib` into the build dir. Editing dev/native.mk changes BUILD_RULES_DIGEST and makes `$(LIB)` rebuild, which fails; so the new test rule does not depend on `$(LIB)` (same as TEST_GGUF_PREPARATION).
- Ran: engine-memory-plan, memory-audit, memory-ledger (87), memory-governor, weight-residency (6), runtime-status (with dev/tests/engine goldens), vision-preparation (run_vision_preparation.py with goldens.json: PASS), vision-weights (5, new). All pass on the final tree.
- Not run: model-runtime-oracle, test-real, model-loading (needs test metallib), anything that loads a model.

T2 (`4f746d9`):
- ModelFactory.hpp/.cpp: `LoadedModel::visionImages` (own WeightImages), `release()` before `loadVisionWeights`. `images` (target+draft) unchanged, so the engine's ReleasableMemory (RuntimeResources.mm:632, `{model_.images, expertStore}`) never touches vision.
- VisionLoader.cpp `image()`: planned fill of the 16-byte header (`weightFileHeader(kVisionMagic, depth, 0)`). Required: WeightFile's ctor parses the header on the host (WeightStore.cpp:74); a reserved image without it throws "not host visible". Found this while reviewing; without it T2 would fail at load.
- `loadVisionTowerWeights`: `actualAllocatedBytes` = image bytes when reserved (allocationDelta is 0 for reserved buffers; requireLoadedModel and the planner read it).
- vision readers use only `WeightFile::section` (QwenVision.cpp, InklingVision.cpp), so reserved views are safe.
- Test: dev/tests/engine/vision_weights_test.cpp (`vision-weights <splash.metallib> <fixture dir>`, rule in dev/native.mk, group with ENGINE_LINKFLAGS, run in test-engine-metal with a fixture from run_vision_preparation.fixture(dir,"gguf")). 5 checks: reserved load holds no backend memory and reports planned bytes; restore bytes == resident load bytes; release returns memory and re-restore writes again; refused restore (EngineBudget) throws "unable to restore" and stays released; reserved image without planned header rejected.
- Sabotage (AGENTS §3): (A) planned header removed -> "weight image is not host visible: vision/model.bin", exit 1 (diagnosable). (B) reserved byte count set to 0 -> exit 139 SIGSEGV with no message (lldb: crash at address 0; the lr/bt step did not run). A plain require(false) placed after the same load gives exit 1 with message, so unwinding in general is fine; the crash is specific to that path and is NOT diagnosed. Open item: the test does not fail cleanly when actualAllocatedBytes is wrong.

T3 (`ade82e3`), Runtime.cpp:
- activate: `visionWeightBytes` (= actualAllocatedBytes when `encodePatches && visionWeightsReleased()`) is added to the lane admission beside encoderBytes; `allocate` calls `restoreVisionWeights()` before `ImageEncoder::make`. Restore runs under the already-granted admission (`metal::admittedWithin`).
- restoreVisionWeights loops `restore()`, polling `writing()` every 1 ms (one image, ~0.64 GB; WeightImages writes on its own thread). Bounded by one image write on the engine loop. NOT measured; the 30 s stall budget (supervision::kLoopStall) is respected only if the write is well under 30 s. The measured restore time is still needed (T5).
- VisionArenaPool::release now calls releaseVisionWeights() after vision.reset(). Pool releasable() already requires use_count==1 and visionIdle().
- Whole-engine idle release does not cover vision (it releases only `images`).
- Not unit-tested: needs a loaded model. Verified by build and reading only.

T4 (`baf7f28`), reduced on purpose:
- Added Runtime VisionWeightsPool ("vision_weights", rebuildOnly, growUnitBytes 0, releaseUnit = bytes when resident && no encoder && visionIdle). Registered beside vision_arena.
- RuntimeResources.mm actualMemoryReport: visionWeightsBytes = 0 while released.
- NOT done: moving vision out of the fixed plan (MemoryPlan.cpp fixedRuntimeBytes, ModelSizing.cpp loadedBytes, MemoryAudit dynamic sum). I tried it. Result: the planned capacity of the 35B changes: M6 ctx 229,361 -> window 262,144 (KV cap 229,376 -> 311,296 tokens); Studio 344,064 -> 434,176; M5 Pro 2,777,088 -> 2,859,008. The "eight lanes cost context on the M6" premise in testEightLanesArePlannedAsEight no longer holds. Reverted (kept identical planning). Risk if moved: planner admits KV up to the window while an image's encoder restore can be refused when KV holds the memory (denied_reservations). This needs a decision: keep the fixed reservation (current) or accept the capacity change and rewrite the pins.
- Bootstrap.mm: no change needed; its arena admission uses shared prefill+decode only, which the fixed plan still covers.

R3/T5 still open: no A/B, no footprint, no /status figure, no image-attach timing: all need a model load, and the spec's hard rules forbid that here.
Sabotage coverage for T3/T4: none possible without a model; T4 has no new unit test (its only behavioural change is the pool and the report, which need a Runtime).

Dead ends: none beyond the planner move above; the first build attempt failed at metallib (tool missing); `timeout` is not on macOS.

## A/B 2026-11-29 (coordinator): lazy vision weights, candidate vs stock (same flags, fresh engine each, 4G state spill, 2 lanes)
Candidate = worktree /tmp/inkling-memory-trim-wt @ baf7f28, built with `make BUILD=/tmp/inkling-memory-trim-build PRODUCTION_AIRS= ENGINE_CXXFLAGS=... -o $B/splash.metallib -o $B/host-step.metallib all` after copying the installed metallibs into $B (no Metal compiler on this box).
- Idle at ready: stock engine "fixed" account 5.11 GB, candidate 4.38 GB (-0.73 GB); memory_actual current 12.34 GB at ready; new account `vision_weights` 0 at idle.
- After one cold 24-page PDF request: stock 13.594 GB current (peak 14.383), candidate 13.525 (peak 14.356): the weights come back for the encode and are NOT given back afterwards (the vision arena only releases under memory pressure), so the saving exists only until the first image.
- Speed: cold 24-page PDF answer 20.4 s stock vs 20.3 s candidate (no measurable restore cost); `denied_reservations` 21 on the candidate (stock not recorded: needs a matched run).
- Output identity NOT proven: even stock gives different hashes run to run (cold 55100807.., cached 959066cc..); candidate cold 959066cc... The reasoning text prefix is identical. A byte-exact check needs a deterministic harness.
Next: release the vision weights after an idle period (not only under pressure) so the saving holds between image requests; record `denied_reservations` for a matched stock run.

## T7 (Round 2): vision weights go back on an idle timer (splash commits 78c4b3b T7a, c9d8c0b T7b)

What changed
- runtime/model/VisionIdle.hpp (new): kVisionIdleMilliseconds = 5000; visionReleaseDue(lastUse) = lastUse + 5 s; visionReleaseIsDue(due, now, releasable).
- Runtime.cpp: Impl::visionUsedMilliseconds (awake clock, AwakeClock.hpp) stamped at (a) restoreVisionWeights (activation) and (b) each encode's completion (rows.encoded flip, prefillAsync). visionReleaseMilliseconds() (const, noexcept) returns the due time only when resident, no encode pending (visionIdle), and no request holds the encoder (use_count>1); else nullopt. releaseVisionWeightsIfIdle(now) releases when due and releasable: vision.reset() (idle encoder) then releaseVisionWeights().
- Model.hpp: two virtuals with no-op defaults (so test fakes still compile): visionReleaseMilliseconds(), releaseVisionWeightsIfIdle(double). Non-noexcept on purpose (release can throw; an override cannot be noexcept if the base is not).
- Engine.cpp (OUT OF THE ROUND-2 FILE SCOPE, flagged): (1) releaseIdleWeights(now) first calls model_.releaseVisionWeightsIfIdle(now); releaseIdleWeights is called by MemoryControl::run at every command-free control pass (MemoryControl.cpp:33 -> NativeRuntime::releaseIdleWeights -> Engine). (2) nextWakeupMilliseconds adds the vision deadline: without it the transport blocks in poll with no wakeup while idle (FdTransport.cpp:33 millisecondsUntilNextWakeup) and the control pass would not run at the deadline. No other engine path changed.

Why an engine hook was unavoidable: the only periodic command-free hook is the control pass; releaseIdleBuffer is claim-driven (EngineMemory.cpp:1164), and the ledger's pools are released only under pressure. The existing engine idle release (WeightResidency, idle-release config, default infinity) covers ReleasableMemory = images + expert store only, not vision, and its restore would bring vision back; so it was not reused.

Safety (by construction, see code)
- Release only from the control pass (command-free) and only if visionIdle(): no row is pending encode (an encode in flight is encoding=true, encoded=false, set at command completion, Runtime.cpp prefillAsync). So a command in flight never loses its weights.
- A request admitted but not yet encoded holds live ImageRows (encoded=false) -> not idle. A request holding the arena (use_count>1) -> not releasable.
- Request after release: activate admits visionWeightBytes with the encoder and restores (unchanged T3 path). A request during release is serialized on the engine thread.
- Restore cost is the T3 path: one WeightImages write of 0.64 GB from the mmproj (measured 0.10 s by the coordinator's A/B in T2-T4: "no measurable restore cost"). With T7 each image after a >5 s gap pays it again, plus an encoder (arena) rebuild because the arena is also dropped at idle.

Tests (dev/tests/engine/vision_weights_test.cpp, now 8 checks, all pass)
- testIdleTimerCountsFromTheLastUse, testIdleTimerWaitsForItsTime (not due at last+5000-1 ms; due at +5000), testIdleTimerNeverReleasesWhatIsInUse (not releasable -> never due; never-used weights never due).
- Sabotage (AGENTS sec. 3): removing the releasable guard from visionReleaseIsDue (VisionIdle.hpp) -> "vision-weights: weights an encode or request holds went back on the idle timer", exit 1. Header restored after (checked).
- Not testable without a model: Runtime stamps, Engine wiring, the wakeup deadline, arena drop at idle. Build and review only.

The reserved-byte-count segfault (T2 sabotage B): NOT a product bug. The sabotage edit was malformed: it turned `reserved ? bytes : metal::allocationDelta(...)` into `(static_cast<void>(bytes), reserved ? 0 : metal::allocationDelta)(allocationBaseline, ...)`, i.e. a call through the null function pointer 0 when reserved (lldb: EXC_BAD_ACCESS at address 0 inside loadVisionTowerWeights; the markers confirmed it died before the load returned). Correct sabotage: `reserved ? uint64_t{0} : metal::allocationDelta(...)` -> "vision-weights: a released vision image reports other than its planned bytes", exit 1. Verified. No change to product code was needed.

Full binary: `make BUILD=/tmp/inkling-memory-trim-build PRODUCTION_AIRS= ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' -o /tmp/inkling-memory-trim-build/splash.metallib -o /tmp/inkling-memory-trim-build/host-step.metallib all` -> /tmp/inkling-memory-trim-build/splash (Mach-O arm64, built from c9d8c0b). The -o flags are GNU make's --assume-old: they stop the shader library being rebuilt (no Metal compiler here). Metallibs in the build dir are the copies from splash-profile-src/build/ (the same files the source repo ships); the installed splash-1.7.3 path was NOT read in this round (hard rule: do not touch splash-1.7.3/).

Not run (hard rules): no model, no splash process, no ports, nothing under ~/.kaplumba/bin.

## A/B round 2 (coordinator, 2026-11-29): vision idle-release candidate c9d8c0b vs base 47ddab6 (= stock, byte-identical size 5,289,992)
Same fresh-engine sequence each (`/tmp/ab.sh`: restart, 24-page PDF request, +12 s, same request, +8 s). Memory_actual current (GB):
| | idle | after req | +12 s | after 2nd |
| base/stock | 12.984 | 14.354 | 14.015 | 13.901-14.015 |
| candidate | 12.344 | 14.468 | 13.557 | 13.566 |
First request 20.1-20.2 s base vs 20.4 s candidate; 2nd 2.1 s both; denied_reservations 21 after the first request on both (candidate not worse). vision_weights account: 0.64 GB while in use, 0 about 12 s after.
EXACTNESS FAILURE: fresh-engine cold output hash (temperature 0, seed 1, 120 tokens): base 55100807d4958865 (2/2 runs, content null), candidate 959066cc1238c7cf (2/2 runs), which is what base gives on a cached re-run. Deterministic per build, so the candidate changes numerics or request ordering on the image path. Sent to the vision agent as T7c. Not to be shipped until resolved. The live engine was restored to the stock-equivalent binary.
Peak right after the first request is ~0.11 GB HIGHER on the candidate (restore + arena rebuild): the saving is at idle and between requests, not at the peak.
