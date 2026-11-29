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
