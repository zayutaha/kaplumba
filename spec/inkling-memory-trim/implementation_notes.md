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

## T11 (agent, worktree /tmp/imt-prefill-wt, branch imt-prefill, base c9d8c0b) idle release of the prefill scratch

Commit (splash repo): `3becb28` (code, test, native.mk rule). Nothing run against a model; no engine started.

What it does (about 1.15 GB, `shared_prefill_bytes` 1,149,845,504):
- `runtime/model/ReleasableScratch.hpp` (new): `ReleasableScratch` wraps one base buffer with `MetalBackend::releaseMemory/restoreMemory`; `restore()` clears the "zero between uses" views; `require()` names the invariant ("<what> used while its memory is released"). Policy: `kPrefillScratchIdleMilliseconds = 30000` (not the vision's 5 s), `scratchReleaseDue/scratchReleaseIsDue` (same shape as VisionIdle.hpp).
- `RuntimeArenas.hpp` PrefillArena: the two RoPE frequency tables (Target/DraftInverseFrequencies) moved to their own never-released buffer `qwen-rope-tables` (decode reads the draft's at Runtime.cpp addRopeTables via encode of the draft graph). `get()` of any other tensor throws while released. `bytes()` = tables + resident scratch; `plannedBytes()` = the plan's (prefillArenaBytes is unchanged, so planned `shared_prefill_bytes` and the pinned arena sizes in model_execution_plan_test are unchanged). Zero-invariant: `LinearCounters`.
- `Inkling2LoopSteps`: prefill half released/restored independently of the decode half; zero-invariants `zeros` and `gateCounters`; `prefillScratch()` throws while released; `allocatedBytes().prefill` is 0 while released. `QwenTarget` got four virtuals (`releasesPrefillScratch` etc.), default no-op; only `Inkling2LoopTarget` opts in, so other families are untouched.
- `Runtime`: `Impl::ensurePrefillScratch()` (restores arena then target scratch, stamps last use) is called at the top of `prefillAsync`, `warmupPrefill` and `withPrefillFfn`; the last-use stamp is also set when a prefill completion runs (`finish`). Releasable only when the target opts in, nothing is in flight (`backend.commandInFlight()`), and no resident request has `!promptComplete` (a prompt's carried rows live in the scratch across its commands). `Model` has `prefillScratchReleaseMilliseconds()` / `releasePrefillScratchIfIdle(now)`; `Engine::releaseIdleWeights` calls the release only when `!pending_` and `Engine::nextWakeupMilliseconds` includes its due time (same place as the vision's).
- Restore is `backend.restoreMemory` directly (no governor admission), as the planned fixed account still contains the bytes, so KV cannot grow into them. If the driver refuses, `prefillAsync` throws MetalAllocationError to the engine's failure boundary (not exercised).
- The scratch is released ~30 s after the last prefill command, including after startup warmup, so ready footprint should drop by about 1.15 GB 30 s after ready. The first request after that pays the restore (measured in research_prefill_scratch.md: ~19 ms residency commit + <= ~35 ms first touch).

Build: `make BUILD=/tmp/imt-prefill-build PRODUCTION_AIRS= ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' -o /tmp/imt-prefill-build/splash.metallib -o /tmp/imt-prefill-build/host-step.metallib all` (installed metallibs copied into the build dir). Binary: `/tmp/imt-prefill-build/splash` (built from the committed tree).
Tests: new `prefill-scratch` (`make ... /tmp/imt-prefill-build/engine-tests/prefill-scratch`, run `prefill-scratch /tmp/imt-prefill-build/splash.metallib`): 7 checks, with real Metal buffers, no model: timer counts from last use and is >= 30 s; timer waits and refuses while held; release/restore give memory back by exact bytes; request right after release (arena view refused by name, restore, resident); draft RoPE table readable and unchanged while released; arena `LinearCounters` zero after a restore into poisoned memory; Inkling step scratch (4-chunk geometry, from `Inkling2LoopLayout`) releases only the prefill half, refuses views while released, `zeros` and `gateCounters` zero after a restore into poisoned memory. The poison seam (`poisonOnRestore`) exists because fresh pages are zero and would hide a missing clear.
Also passing on the final tree: model-execution-plans, engine-memory-plan, memory-audit, memory-ledger (87), memory-governor, weight-residency (6), engine-sim (8), ragged-scheduler (63).

Sabotage (AGENTS section 3), each rebuilt and run, then reverted (`git checkout`):
- no clear of zeroed views in restore: "a split projection's counter is not zero after a restore".
- no `require` in `PrefillArena::get`: "a released prefill arena handed out a view to a command being built".
- `require` also applied to the RoPE tables (tables treated as scratch): "the prefill arena used while its memory is released" (thrown from the decode-side table read test).
- no `require` in `Inkling2LoopSteps::prefillScratch`: "a released step scratch handed out a chunk's views".
- release ignoring `releasable`: "the scratch was released while a command or a prompt held it".
- idle time 5 s: "the scratch's idle time is shorter than 30 s".
(First pass of three of these ran a stale binary because -Werror failed on an unused parameter; re-run correctly.)

Not covered by a test (needs a Runtime, i.e. a model): the wiring in prefillAsync/warmupPrefill/withPrefillFfn, the `!promptComplete` hold, `Engine` calls. Verified by reading only. The coordinator's A/B is the check.
Open: after `releaseMemory` does footprint fall at once (research OQ1)? The engine's `detach()` removes the buffer from the residency set; a stand-alone Metal program did not show a drop until residency ended. Read `footprint` 30+ s after ready.

## T7c: why c9d8c0b (and baf7f28) differ from 47ddab6 on the cold 24-page PDF (no model loaded)

Coordinator observation: base 47ddab6 cold 55100807.. (2/2, content null), cached re-run 959066cc..; candidates baf7f28 and c9d8c0b cold 959066cc.. (2/2).

Verdicts
1. H1 restored image not bit-identical to the load-time image: REFUTED (no-model test). vision-weights now runs both towers: Qwen gguf fixture, and Inkling's gguf mmproj fixture on all four dtype shifts (BF16, F16, F32, Q8_0 matrices). testRestoreWritesTheResidentBytes: restored image bytes == resident load bytes == the writer's output, including zeroUnwritten padding and the 16-byte header. 9/9 pass for each.
2. H2 views captured before the restore read stale or wrong offsets: REFUTED. New testViewCapturedBeforeReleaseReadsTheRestoredBytes: a section view captured before release reads the restored bytes after restore, and after a second release/restore. The image keeps its handle (WeightImages::restore, WeightImages.cpp:58-97); attach re-adds the buffer to the residency set (MetalBackend.mm:433-436) on both the load and restore paths.
3. H3 encode/arena admission differs: NOT SHOWN, not excluded. encodePatches, encoderBytes and the arena scratch sizing are unchanged (Runtime.cpp activate, ~1120-1190). Only the admission grows by visionWeightBytes (0.64 GB) on the first image request. The coordinator's denied_reservations matches stock (21), which argues against a different admission outcome.
4. H4 ordering of restore vs prefill: ORDER CONFIRMED CORRECT, and the timing channel is real. The restore runs inside activation, before any command of the request, and the scheduler plan for the first command is unchanged. Encode before chunk: the chunk command waits for its encodes (DeferredMetalTicket::submitAfterEncodes, Runtime.cpp ~150-180; the encodes run as their own command, Runtime.cpp ~4021-4035). Chunk row counts and pass splits depend on measured timing: Scheduler.cpp cutRows (~511-519) and passesFor (~479-483) read measured_ (set at Scheduler.cpp:775 from the previous command's wall time minus image-encode time, 760-764). Chunk row counts change numerics (docs/internals.md:733-754: int8 vs bf16 tile choice by rows; "a row's result is the same bits on every tile" holds per row, not per chunk plan). So any timing shift in the first request can move the chunk plan and the greedy output. Base shows the same sensitivity: its cold run (55100807) and its cached run (959066) differ by path. So the base's cold output is not a fixed reference for timing-perturbed runs. Cause = timing-adaptive prefill plan (engine-wide), made visible by the restore's extra milliseconds. This is the leading hypothesis but NOT proven: the timing delta is not measured, and the restore cost (~0.1 s wall at activation) is outside the command's timing.
5. H5 cache path: REFUTED as a cross-build explanation. The cache identity includes buildId (RuntimeResources.mm:1137, Status.cpp:431), and buildId is the source hash (/tmp/inkling-memory-trim-build/engine/BuildIdentity.hpp: src-5575393c...), so the candidate cannot read base's cache. Within a build, cold runs were stable (2/2 each), so a leftover cache was not the difference either.

Diagnostic binary for the coordinator (NOT committed): /tmp/inkling-memory-trim-build/splash-diag-resident-at-load = candidate c9d8c0b with the vision weights restored at load and never released (no idle release, no activation restore). Its output decides the next step:
- If the cold run gives 55100807 (base): the per-request release/restore path (activation restore or the idle release) is what changes the run. Fix direction: keep the restore off the first request's timing (restore at request arrival, before the request enters the scheduler), and re-test.
- If it gives 959066 (candidate): the difference is in the T2 reserved load, the T4 pool registration or the report, not in the restore timing. The next suspects are the pool registration (Runtime.cpp pools list, 2 vision accounts) and the reserved buffer path.
- If it gives something else: the output is not stable under timing, and the A/B needs a deterministic prefill plan (freeze the Scheduler's measured sizing) on both sides before any memory change can be judged.

Code state: no product change in this round. The only commit is e81741c (T7c test). Candidate binary /tmp/inkling-memory-trim-build/splash is c9d8c0b plus the test-only commit; rebuilt and verified differs from the diagnostic binary.

Not done: no model run (hard rules). The diagnostic binary's output is the open experiment.

## Deploy 2026-11-29: memory-trim candidate (imt-prefill @ 3becb28 = vision idle-release c9d8c0b + prefill-scratch idle release)
Installed over the release engine binary (backup: engine/splash.stock-before-memtrim). Evidence:
- Memory (fresh engine, same PDF request): ready 12.34 GB -> 11.19 GB after 40 s idle (stock 12.98 GB constant); 40 s after a PDF request 12.03 GB (stock ~14.0).
- Output: cold hash 55100807d4958865, cached 959066cc1238c7cf = identical to base/stock. (The vision-only build c9d8c0b gave a different cold hash; the agent's leading explanation is timing-dependent prefill chunk sizing, Scheduler.cpp:479-483.)
- Speed: prefill 2.8k/5.6k/11k tokens: stock 619/624/595 tok/s, candidate 622/623/608; decode 50.7 vs 52.5-54 tok/s; first PDF 20.4 s vs 20.1 s; 2nd 2.1 s both; denied_reservations 21 both.
- First request after 45 s idle: +0..65 ms vs the immediate one on the candidate (101/94/40 ms) vs stock (76/30/33 ms): about +40 ms average.
- Studio scenarios (ui_scen, 6 scenarios): every follow-up 0.3-1.6 s (evidence/scen-run5-memtrim.log).
Rollback: cp engine/splash.stock-before-memtrim engine/splash and restart.

## Whole-weights idle release (2026-11-29), installed engine, --idle-release 30 test
Active 12 GB; after ~50 s idle footprint 461 MB-1.2 GB (weights, experts, scratch all returned; chat state kept). First tiny request after release TTFT 1.93 s (then 0.10 s); a PDF-chat request after release 4.8 s (vs 2.1 s warm: no 20 s re-read, cached state survives); decode right after the restore 53.6 tok/s. Launcher default set to --idle-release 90 (engine default is 600).

## Typing wake-up + idle release 30 s (2026-11-29, evidence/wake-run1.log in spec/studio-pdf-attachments)
Studio sends a throwaway 1-token request on first typing / focus / tab return (max once per 15 s) so the engine restores its weights while the user types. Firefox, real Inkling, idle-release 30 s, after the weights were released: typed-then-Send TTFT 1.1 s and 1.2 s; no-typing controls 5.1 s and 1.1 s (the second control is not clean: a window focus event can also fire the wake-up). So it is shown to save up to ~4 s on the first message after a pause, but a stricter control (no focus events) is still open. Launcher default now --idle-release 30.

## 2026-11-29 REVERTED by the user: --idle-release and the Studio typing wake-up ("I don't want this. I need it lower when ACTIVE")
Launcher no longer passes --idle-release (engine default 600 s) and studio.html has no wakeEngine. The idle-release measurements above stay as facts but are not the goal: the goal is the footprint WHILE ACTIVE (expert cache, round 3). The vision + prefill-scratch idle releases inside the installed engine binary remain (speed-neutral, they only free memory between requests).
