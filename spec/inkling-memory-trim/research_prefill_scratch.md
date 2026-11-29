# T8 research: the 1.15 GB shared prefill scratch (Inkling-2-Mini, Splash 1.7.3 profile source)

Source tree (read only): `~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src/runtime` (abbrev `R/`).
No model was loaded, no engine or server started, no engine file edited. Two standalone Metal micro-programs (no model) were run for the allocation-cost question (section 4); they live in the session scratchpad, not in the repo.

## 0. Verdict in six lines

- `shared_prefill_bytes` = **1,149,845,504 B (1.150 GB)** = two Metal buffers made once at load, never freed: `qwen-shared-prefill` (PrefillArena, 609.3 MB) + `inkling2-prefill-scratch` (Inkling2LoopSteps, 540.5 MB) + ~33 MB I could not attribute by hand. Both are sized for a **prefill group of 4 chunks x 2048 rows = 8192 rows** (streamed experts => `kPrefillGroupChunks = 4`, `R/model/RuntimeArenas.hpp:50,133`).
- Everything in it is dead outside a prefill command, except one 256-byte RoPE table that decode reads (must be relocated before any release) and a few "zero between uses" invariants (must be re-zeroed after a restore).
- Footprint counts the **whole** buffer from the moment it enters the residency set, touched or not (measured, section 4). So the 3/4 of the group tensors that short prompts never touch are NOT free today.
- Re-allocating the whole 1.15 GB costs about 19 ms (residency commit) + first-touch page work (<= ~35 ms) per restore. That is 3 to 14 percent of a 0.4-0.6 s cached follow-up TTFT, so releasing **between every prefill** is not speed-neutral. Releasing **after an idle period** is neutral while a conversation is active (cost lands on the first request after idle only).
- `SPLASH_PREFILL_TOKEN_BUDGET` cannot be shrunk here at all: it is a compile-time kernel constant (needs a metallib rebuild; this box has no Metal compiler) and no Inkling measurement of chunk size vs speed exists. The host-only knob `kPrefillGroupChunks` (4 -> 2) saves 0.305 GB with an upper-bound slowdown of about 1.6 percent on 8K+ cold prompts and 0 on prompts up to 4096 tokens (derivation in section 5).
- Ranked speed-neutral patches are in section 7: chunks 4->2 (0.305 GB), idle release of the whole arena (up to 1.15 GB at idle), extension-only elastic buffer (0.457 GB), liveness aliasing (~0.2 GB), captured-rows shrink (<= ~0.11 GB).

## 1. Exact breakdown

Geometry used (from `R/model/Inkling2Loop.hpp:343-440` and the GGUF header of the draft): hidden H = 2304, 24 weight layers x 3 loop passes = 48 applications, block period 6 (stack planes 4, previous planes 2), KV width 1024, 8 experts/token of 128 (expert intermediate 1152), draft: 3 layers, 4 captured target layers (`dflash.target_layers [5,23,41,48]`) so `targetHiddenSize` = 9216, context-KV width 2048. Row counts: chunk rows `kPrefillRows` = 2048 (`R/metal/abi/ExecutionGeometry.h:48`), chunks = 4. All sizes are `alignUp` to 16 KiB (`R/Checked.hpp:63,73`). "G" = group tensor: holds one aligned chunk-slice per chunk, so size x4.

Where allocated: `Runtime::Impl::Impl` builds `PrefillArena` at `R/model/Runtime.cpp:767` (buffer: `R/model/RuntimeArenas.hpp:471-472`, `allocateBuffer(bytes, Shared, "qwen-shared-prefill")`); the Inkling step scratch is built by `Inkling2LoopSteps` at `R/model/Inkling2LoopSteps.cpp:145` (`"inkling2-prefill-scratch"`), constructed through `makeQwenTarget(..., geometry.prefillChunks)` at `Runtime.cpp:751-755`. Reported as `prefillArena->bytes() + target.prefill` at `Runtime.cpp:4741`. Both are plain `Bound` Shared buffers (not `Addressed`), so no address tables point into them.

### 1a. `qwen-shared-prefill` (PrefillArena), 609.3 MB known part

Formulas: target tensors `targetTensorBytes` (`R/model/RuntimeArenas.cpp:8-60`), MoE workspace `workspaceFor` (`R/ops/MoE.cpp:72-98`, routes = 2048*8 = 16384, int8 passes off because experts stream), prefill-only tensors `prefillTensorBytes` (`RuntimeArenas.cpp:131-210`).

| Tensor | Formula (rows R = 2048) | MB | Group? | Lifetime |
|---|---|---:|:-:|---|
| Hidden0, Hidden1, Normalized | R*H*2 each | 37.75 each (113.2) | G | carried across layers of a group |
| AttentionOutput | R*H*2 | 37.75 | G | carried (MoE writes it after the layer load, FFN conv reads it) |
| FullPacked | R*6592*2 | 27.00 | - | one chunk's attention phase |
| FullQueries | 24*(R+31*lanes)*128*2 | 12.78 | - | attention phase |
| AttentionHidden | R*3072*2 | 12.58 | - | attention phase |
| MoE selectedExperts / routingWeights / groupedRoutes / routeRows | routes*4 each | 0.26 each (1.05) | G | routing -> expert passes of that chunk |
| MoE groupedInput | (routes+7)*H*2 | 75.53 | - | expert passes only |
| MoE expertIntermediate | (routes+7)*1152*2 | 37.77 | - | expert passes only |
| MoE expertOutput | routes*H*2 | 75.50 | - | expert passes only |
| Captured | R*9216*2 | 37.75 (x4 = 151.0) | G | written at layers 5/23/41/48, read by the draft context prefill after all layers (`Runtime.cpp:2162,2195`) |
| ContextProjected, ContextHidden | R*H*2 each | 9.44 each | - | draft context prefill (end of command) |
| ContextKv | R*2048*2 | 8.39 | - | same |
| DraftRopeCos, DraftRopeSin | R*64*4 each | 0.52 each (x4 = 4.2) | G | draft RoPE tables of the command |
| InputTokens, TargetPositions, DraftPositions, LaneLayout | tiny | ~0.3 total | G | host writes before encode (`Runtime.cpp:1913-2021`) |
| TargetInverseFrequencies / DraftInverseFrequencies | 0 B (Inkling has no RoPE) / 64*4 B | ~0 | - | **read by decode too** (`Runtime.cpp:1377-1378` via `4084`) |
| LinearPartials/Counters/Table/Sums/Rotated, attention partials+stats, tile descriptors | needs device plans | **~33 (residual)** | - | prefill projections; counters must be zero between uses (`RuntimeArenas.hpp:502-503`) |

Hand-computed arena subtotal 575.9 MB; the 33.4 MB gap to the known total is the linear scratch (int8 tile table for the widest projection, 9216 x 2048 = 18.9 MB, plus sums/rotated/partials), the relative-attention workspace and the MoE tile descriptors. Closing it exactly needs `ExecutionPlans` (a Metal device); a 20-line test that calls `prefillTensorBytes` and prints the array would do it (no model needed). The coordinator should treat 33 MB as "linear/attention workspace, unattributed", not as missing.

### 1b. `inkling2-prefill-scratch` (Inkling2LoopSteps), 540.54 MB

`tensors()` and `place()` at `R/model/Inkling2LoopSteps.cpp:43-115`; carried tensors are x chunks (4), the rest once. Sizes at 2048 rows, 1 lane (2 lanes changes the total by 49 KB):

| Tensor | Formula | MB | x chunks? |
|---|---|---:|:-:|
| stack | 4 planes * H * 2 B * R | 37.75 (x4 = 151.0) | yes (`carried`) |
| previous | 2 planes * H * 2 B * R | 18.87 (x4 = 75.5) | yes |
| residual | H * 4 B * R | 18.87 (x4 = 75.5) | yes |
| mixed | 3*H*4*R | 56.62 | no |
| messages | 4*H*4*R | 75.50 | no |
| keyInput, valueInput | H*2*R each | 9.44 each | no |
| keys, values, convolvedKeys, convolvedValues | 1024*2*R each | 4.19 each | no |
| keyTaps, valueTaps | 64*2*R each | 0.26 each | no |
| gateConcat | 2H*2*R | 18.87 | no |
| gateLow | 3*64*2*R | 0.79 | no |
| gateForget, gateGain | H*4*R each | 18.87 each | no |
| gateCounters | `MessageGate::kCountersBytes` | ~0 | no |
| zeros | H*2*R | 9.44 | no |
| relativeStates | 384*4*R + lanes*31*384*4 | 3.19 | no |
| rowSinks | 24*4*R + lanes*31*24*4 | 0.21 | no |
| **total** | | **540.54** | |

The three carried tensors alone are 302.0 MB.

### 1c. What a "chunk" costs (the number that matters for patches)

Carried or per-chunk bytes (arena group tensors + loop carried tensors) = **152.39 MB per chunk** (76.89 + 75.50). Chunk 0 is always used; chunks 1-3 (457.16 MB) are used only when one prefill command holds more than 2048 rows (a prompt > 2048 tokens, or two lanes whose rows together exceed 2048; `preparePrefill`, `Runtime.cpp:1950-2030`, `CommandLimits::commandRows`, `RuntimeArenas.hpp:174-185`).

## 2. What is live when

```
decode step         : prefill arena NOT used, except DraftInverseFrequencies (256 B) at Runtime.cpp:4084 -> 1378
                      (TargetInverseFrequencies is read at 2796/3032 for RoPE targets; zero bytes for Inkling)
prefill command     : everything above (per chunk, serially; layer-major across the chunks of a group)
between commands of the SAME prompt (prompt > one command): the carried tensors (stack, previous, residual,
                      Hidden0/1, Normalized, AttentionOutput, Captured) are live state. Do not release then.
idle / between requests: all of it is dead.
```

Checks behind this: decode uses `decodeArena` and `Inkling2LoopSteps::decode_` / `verifyScratch()` (`Inkling2LoopTarget.cpp:87`, `decodeArena->linearScratch()` at `Runtime.cpp:1702,2540,2794,2868`), never `prefillScratch`. The draft context rebuild for a restored lane (`addDraftRebuild`, `Runtime.cpp:2031-2041`) runs inside the prefill command (`2303`), so a cached follow-up still needs chunk 0 of the arena. `shared_decode_bytes` (47.0 MB) is a different allocation.

Invariants a release/restore must re-establish (the buffer contents are undefined after `restoreMemory`, `R/metal/MetalBackend.hpp:449-455`):
1. `LinearCounters` zero (`RuntimeArenas.hpp:502-503`).
2. Inkling `zeros` and `gateCounters` zero (`Inkling2LoopSteps.cpp:147-151`).
3. `DraftInverseFrequencies` (and `TargetInverseFrequencies` for RoPE families) filled (`RuntimeArenas.hpp:487-499`). Cleaner: move these two tiny tables into a small never-released buffer, because decode reads them.
4. Views stay valid handles across release (`MetalBackend.hpp:449-451`) but their GPU address changes; fine here because the arena is `Bound`, not `Addressed`.

## 3. Precedent for elastic memory in this engine

- Backend primitives that already exist: `reserveBuffer` (memory released from the start), `releaseMemory`, `restoreMemory` (`R/metal/MetalBackend.hpp:428-455`, `MetalBackend.mm:2451-2545`). `releaseMemory` requires no command in flight; `detach()` leaves the residency set and the accounting at once (`MetalBackend.mm:405-450`).
- `ElasticPool` (`R/model/ElasticPool.hpp`): the engine's `MemoryLedger` releases `rebuildOnly` pools first when it needs memory (`R/engine/MemoryLedger.cpp:412-425`, stage `Rebuild`).
- `VisionArenaPool` (`R/model/Runtime.cpp:632-659`): the encoder arena is built on demand and released when idle (`vision.reset()`).
- `ReleasableMemory` + `WeightResidency` (`R/engine/ReleasableMemory.hpp`, `WeightResidency.hpp`): whole-engine idle release of the weight images, restored before the next request, admission-checked. Keep-alive for the residency set is 600 s (`MetalBackend.hpp:375`).
- The ExpertStore already uses "allocated below the floor, reserved above it" (`spec/inkling-expert-offload-sweep/implementation_notes.md:45`).
- Measured by this project: lazy vision weights restore cost "no measurable restore cost" inside a 20 s PDF answer (T2-T4 A/B in `implementation_notes.md`). That bounds the restore at about 0.1 s but does not resolve ms.

## 4. Does releasing and re-allocating cost measurable time? (measured, not guessed)

Standalone Metal program, no model, `newBufferWithLength` of 1,149,845,504 B Shared + a `MTLResidencySet` add/commit/request (same calls as `MetalBackend::newBuffer` at `MetalBackend.mm:1348-1358` and `Residency::add` at `Residency.hpp:96-104`). 5 repetitions, box busy (live Splash server up, 6.5 GB unused, so read as approximate):

```
newBufferWithLength              0.03-0.06 ms   (lazy; nothing is touched)
residency add+commit+request    18.8-20.9 ms
first small GPU command          0.6-0.7 ms    (3.7 ms the very first time)
CPU memset of all 1.15 GB       35.4-40.0 ms   (upper bound for first-touch zero-fill)
```

Footprint of that process (`/usr/bin/footprint`): 4.4 MB at start, 4.4 MB after `newBuffer`, **1101 MB right after the residency request**, 1182 MB after the first GPU command, unchanged after touching the pages. So a buffer in the residency set is charged in full whether or not it was ever written. (Consequence: today chunks 1-3 are charged even if no prompt over 2048 tokens ever ran.) In my minimal program the footprint did not fall after `removeAllocation`+commit+another GPU command, because the set had been requested resident and only `endResidency` (heartbeat lapse or keep-alive end, `Residency.hpp:42-47,100-130`) lets go. The engine's `detach()` does remove from the set (`MetalBackend.mm:445-450`), and weights idle release shows the release path works in the engine, but **the coordinator's A/B must read footprint after a release to confirm the drop** (open item OQ1).

Cost model for the engine path (`restoreMemory` = `newBuffer` + `attach` -> `Residency::add`):
- whole arena (1.15 GB): ~19 ms + <= ~35 ms first touch = 19-55 ms.
- extension chunks only (0.457 GB): ~8 ms + <= ~14 ms.
- vs cached follow-up TTFT 0.4-0.6 s (studio specs): 19-55 ms is 3-14 percent. **Not speed-neutral if done on every prefill.** vs a cold 2K-token prompt (3.4 s at ~600 tok/s) it is about 0.5-1.6 percent. After an idle period only the first request pays it.

## 5. Can `SPLASH_PREFILL_TOKEN_BUDGET` shrink without slowing prefill?

No, and it cannot be tried here.

- It is a `#define` in the kernel ABI (`R/metal/abi/ExecutionGeometry.h:48`), used inside kernels (`R/metal/kernels/common/attention_sequence.h:29-30`) and host plans (`ops/Linear.cpp:26,250,263` with a `% 128` static_assert, `ops/MoE.cpp:512`, `ops/PagedAttention.hpp:41`, `ops/AneFfn.hpp:53`, warmup loop over rows 1..2048 at `ops/ExecutionPlans.cpp:86-106`). Changing it means rebuilding `splash.metallib`. T2-T4 notes record that `xcrun metal`/`metallib` are absent on this box, so the metallib can only be copied, not rebuilt.
- Expert-tile selection depends on routes per expert, i.e. on chunk rows: M64 only from 64 routes per expert = 1,024 tokens (`spec/inkling-m64-prefill-probe/spec.md:17`; 2048 rows give 128). A smaller chunk moves GEMM tile classes and the quantized-prefill row classes (128-row tiles).
- No Inkling measurement of chunk rows vs prefill speed exists in `spec/*`. The only chunk-size numbers (`spec/ideas-25tps/49-prefill-465-ttft-500`: 512-row vs 2048-row commands, +0.19 GB vs +1.34 GB peak) are the Gemma engine, a different runtime. The 100tps survey also rejects larger chunks on memory grounds.
- Inkling prefill measured: 608.4 tok/s at 8,189 tokens (GPU 13.25 s of 13.47 s wall) and 587.7 tok/s at 16,379 (GPU 27.53 s of 27.87 s) (`spec/inkling-prefill-profile/profile_report.md:36-37`); MoE gate/up/down are 53-56 percent of GPU time; `moe_expert_load` <1 percent. So prefill is GPU-compute-bound and the chunk rows should stay at 2048.

The host-only knob that does exist is the number of chunks per command, `kPrefillGroupChunks` (`RuntimeArenas.hpp:50`), which only controls how many 2048-row chunks share one layer-major command (one expert load per layer per group; `QwenTarget.hpp:670-726`). It removes 152.39 MB per chunk. Upper bound on its cost, from the profile above: the whole non-GPU part of an 8K prompt is 0.22 s (1.6 percent) and of a 16K prompt 0.34 s (1.2 percent); going from 4 to 2 chunks at most doubles the per-group host/SSD wait, so the loss is bounded by those numbers. Prompts of 4096 tokens or fewer (every chat turn and most attachments) run one command either way: zero change expected. The path "prompt longer than one command" is already exercised (16K prompts, 8192-row commands). Needs the A/B in section 8 before it is believed.

## 6. Why not alias with decode scratch

Decode scratch is 47.0 MB in total (`shared_decode_bytes` 47,038,464). Prefill and decode commands are serialized, so the decode scratch could live inside the prefill arena, but it carries state between steps (penalty table, counters that must be zero between layers, convolution tape), so every prefill would have to restore it. Saving 0.047 GB at a high bug risk: not recommended.

## 7. Ranked, concrete, speed-neutral patches

All numbers are in the "fixed" account and in `footprint` (a buffer in the residency set is charged in full, section 4). Greedy output stays byte-identical in each case (same math per chunk; only the dispatch grouping, the address of scratch, or the timing of allocation changes), but each needs the deterministic harness gate from the spec (T10).

### P1. Two chunks per prefill command instead of four. Saves 0.305 GB (2 x 152.39 MB)
- Touch: `R/model/RuntimeArenas.hpp:50` (`kPrefillGroupChunks`, used at `:133`). Because the constant also sizes the KV runway (`R/engine/RuntimeResources.mm:800-802`), `R/engine/StreamedMemoryPlan.hpp:62`, `R/engine/MemoryPlan.hpp:171` and `Qwen4ExpTarget.cpp:488`, make it `geometry.prefillChunks` there, or add an Inkling-only value in `RuntimeGeometry::from` (`:127-137`) so other families keep 4. Tests pinning 4: `dev/tests/engine/model_execution_plan_test.cpp:554`.
- Effect: arena and loop scratch both shrink through the existing formulas (`prefillArenaBytes`, `Inkling2LoopSteps::scratchBytes`), plan and `shared_prefill_bytes` follow. `commandRows` becomes 4096 (Scheduler cuts at 4096).
- Speed: 0 for prompts up to 4096 tokens; upper bound 1.6 percent (8K) / 1.2 percent (16K) from section 5.
- Risk: low. No kernel, no memory-lifetime change. KV capacity planner gets +0.305 GB of headroom (bonus, not required).
- Test: `model-execution-plan`, `engine-memory-plan`, `memory-ledger` unit tests; footprint at ready; greedy identity at 1k, 4k, 5k, 8k, 16k prompts; interleaved cold-prefill A/B at 4,096 and 8,189 tokens (`spec/inkling-prefill-profile` harness) plus long-prompt TTFT.

### P2. Idle release of the whole arena (elastic pool, "rebuild" class). Saves up to 1.15 GB at idle / at ready (0.845 GB if P1 is applied first)
- Mechanism: make both buffers reservable (`reserveBuffer` / `releaseMemory` / `restoreMemory`, `MetalBackend.hpp:428-455`), owned by a new `PrefillScratchPool : ElasticPool` next to `VisionArenaPool` (`Runtime.cpp:632-659`, registered where the others are, `:695-702`). `state()`: `releaseUnitBytes` = arena bytes when no command is in flight and no request has an unfinished prompt (`!promptComplete` entries, the carried-state condition in section 2) and an idle timer (suggest 60-120 s after the last request; weights use `idleReleaseSeconds`, `WeightResidency.hpp:17`) has elapsed. `release()` calls `backend.releaseMemory` on both bases. Restore in `prefillAsync` (`Runtime.cpp:3688`) **before** `preparePrefill` (`:1950`, which writes tokens into the arena by CPU) under `metal::admittedWithin` when the planner already reserves the bytes (as the vision-weights restore does), then re-run the invariants of section 2 (zero counters/zeros/gateCounters).
- Required prerequisite: move `DraftInverseFrequencies` and `TargetInverseFrequencies` (`RuntimeArenas.hpp:487-499`) into a small buffer that is never released, because decode reads them (`Runtime.cpp:4084 -> 1378`, `2796`, `3032`).
- Do not add `PrefillTensor` views over a released base without re-binding: views are handles of no memory while released and a command that binds one fails (`MetalBackend.hpp:449-451`); that failure is the safety net, not a feature to rely on.
- Speed: steady chat unchanged (arena stays resident while requests keep coming). First request after the idle period pays 19-55 ms (section 4), versus TTFT 0.4-0.6 s: about 3-14 percent on that one request. If that is unacceptable, shorten nothing; instead keep chunk 0 resident (P3) and release only the rest.
- Accounting: keep the planned `shared_prefill_bytes` in the fixed account (as T4 did for vision, `implementation_notes.md`), so the freed memory shows in `footprint` but does not change planned KV capacity, and the restore can never be refused. Moving it out of the plan would change capacity pins (`testEightLanesArePlannedAsEight`), the same trade-off T4 reverted.
- Same file as the vision agent's Runtime.cpp work (`/tmp/inkling-memory-trim-wt`, T7): serialize, do not edit concurrently.
- Test: unit test with a fake backend that releases, restores, and checks counters re-zeroed; sabotage = skip the re-zero of `LinearCounters` / `zeros` / `gateCounters` and confirm the identity run or a unit test fails with a diagnosable message (AGENTS.md section 3 rule: show it can fail); live: footprint after release (OQ1), TTFT of first request after idle, A/B of cached follow-up TTFT while active.

### P3. Extension-only elastic buffer (chunks 1..3 split off). Saves 0.457 GB (0.152 GB after P1) at idle and whenever no prompt over 2048 rows is running
- Idea: re-lay the group tensors so chunk 0's slice lives in the always-resident core buffer and chunks 1..N-1 in a second buffer that is released when no command needs it. Restore only when a command holds more than one chunk: cost 8-22 ms on prompts that already take at least 3.4 s (0.2-0.6 percent), zero on all short prompts.
- Touch: `PrefillArena` (`RuntimeArenas.hpp:467-545`, `TargetArena::groupViews` at `:378-386`) and `Inkling2LoopSteps::prefillScratch` (`Inkling2LoopSteps.cpp:170-180`; its carried tensors use `index * alignUp(bytes)`, easy to split). Hazard: `groupViews` gives chunk c a view of length `bytes - c*part` (to the end of the tensor, "the first chunk's view all of them", `RuntimeArenas.hpp:370-384`), so chunk 0's view spans later chunks; for the streamed case it must be cut to `part`, which needs an audit that nothing binds a chunk-0 view expecting later chunks' bytes (a dense target's single command of two steps does).
- Speed-neutral by construction (no change for prompts <= 2048 rows); more code than P1 for 0.15 GB beyond it. Use P3 instead of P1 if P1's 1.6 percent upper bound is not accepted: P3 saves 0.457 GB with no slowdown on any prompt up to 2048 rows.

### P4. Liveness aliasing inside one chunk. Saves about 0.19 GB (+~0.03 GB draft-context tensors)
- Facts from `QwenTarget.hpp:670-726` and `Inkling2LoopTarget.cpp:162-300`: per layer the order is mixer + gates + routing for every chunk, then one expert load, then each chunk's expert passes one after another, then the next layer. Metal encoders here are serial (default `computeCommandEncoder`, `MetalBackend.mm:1778,2037`), so program order is the lifetime. The MoE grouped tensors (groupedInput 75.5 + expertIntermediate 37.8 + expertOutput 75.5 = 188.8 MB) are live only in the expert phase; `mixed`/`gateConcat`/`gateForget`/`gateGain`/`gateLow` (113.3 MB) are live only inside a chunk's gate calls (`addGates`, `Inkling2LoopTarget.cpp:249-277`); `messages` (75.5 MB) lives from the mixer mix to the FFN gate of the same chunk. The expert phase and the mixer/gate phase never interleave, so the MoE grouped scratch can overlay the mixer-phase region (peak = max, not sum): about 189 MB. The draft `Context*` tensors (27 MB) live only after all layers and can overlay it too.
- Constraints: tensors with a zero-between-uses invariant (`zeros`, `gateCounters`, `LinearCounters`) must not alias. The MoE matmuls may read `tileRows-1` rows past the live rows (`workspaceFor` comment, `MoE.cpp:80-83`), so aliased garbage is read but, by the row-independence of the tiles, not used; this must be proven with a bitwise identity run.
- Speed: unchanged (no allocation cost). Risk: highest of the list (silent corruption if any dispatch order assumption is wrong); needs the full sabotage/identity protocol. Do last.

### P5. Shrink `Captured` below 4 x 2048 rows. At most ~0.11 GB
- The draft only needs its window (2048 tokens, `SPLASH_DRAFT_SLIDING_WINDOW`, `ExecutionGeometry.h:49`), and `activeDraftCaptures` returns at most two spans per dispatch (`Runtime.cpp:1397-1407`, `DispatchDraftCapturePlan` holds 2). If total captured rows per command are bounded well below 8192, `Captured` (151 MB, G tensor) could hold only the bounded rows with per-chunk offsets assigned from a prefix sum of `chunk.capturedRows`. I did not prove the bound (checkpoint/boundary spans add captures, `DraftBoundaryPlan`); it needs an audit of `draftContextPlan` before it is a patch. Low yield, medium risk.

### Not worth doing
- Shrink `SPLASH_PREFILL_TOKEN_BUDGET` (section 5): not buildable here, unmeasured, moves GEMM/MoE tile classes.
- Alias with decode scratch (section 6): 0.047 GB.
- Lazy-touch hope: footprint already counts untouched pages (section 4); no free saving from laziness.

## 8. Expected totals and how to test (for T10)

```
today                     fixed prefill scratch 1.150 GB, charged at ready
P1 (chunks 4->2)          -0.305 GB, always         (active and idle)
P2 (idle release)         -1.150 GB at idle/ready   (-0.845 if after P1)    first request after idle +19..55 ms
P3 (extension only)       -0.457 GB when no long prompt (-0.152 after P1)    0 on prompts <= 2048 rows
P4 (aliasing)             about -0.19..0.22 GB, always                       0 speed
P5 (captured shrink)      <= -0.11 GB, always                                0 speed, needs audit
```

Suggested stacking for the acceptance goal (ready footprint down, speed unchanged): P1 (or P3) first for the active-footprint reduction, then P2 for idle/ready. Combined: ready footprint -1.15 GB, footprint while active -0.305 GB (P1) or -0.457 GB (P3), first request after idle +19..55 ms.

A/B protocol (interleaved A B A B, medians, same flags, 2 lanes, `denied_reservations` recorded for the matched stock arm):
1. `footprint -f bytes` at ready, after a 6K-token prefill, after 120 s idle (P2), and after a release (OQ1).
2. Cold prefill tok/s at 1,024 / 4,096 / 8,189 / 16,379 tokens (reference: 608.4 and 587.7 tok/s at the last two, `inkling-prefill-profile`), TTFT of a cached follow-up, decode tok/s, first attach of an image/PDF.
3. Greedy identity with the deterministic harness (note: even stock gave different hashes run to run in the 2026-11-29 A/B, so the harness must fix seeds/lanes/arrival order).
4. Sabotage per patch (record the failure observed): P1 none needed beyond identity; P2 skip re-zero (counters/zeros); P3 map chunk 1 to chunk 0's slice; P4 alias two live tensors.

## 9. Open questions

- OQ1: after `releaseMemory`, does `footprint` drop immediately in the engine (residency set heartbeat, `Residency.hpp:42-47,100-130`)? My minimal Metal program showed no drop until residency ended. Weights idle release implies it works in the engine; verify with one `footprint` reading.
- OQ2: the unattributed ~33 MB (linear + attention workspace): print `prefillTensorBytes` in a unit test (no model needed) to close it.
- OQ3: is the first-request-after-idle +19..55 ms acceptable (P2)? If not, ship P1/P3 only and release the rest.
- OQ4: lane count for Studio is 2 (`--max-concurrent-requests 2`); the 1,149,845,504 B figure was identical in 40 status files, so lanes do not move it (the lane term is 49 KB).
