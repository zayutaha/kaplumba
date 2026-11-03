# Handover: Splash IQ3_S sustained decode target

> **Current status — 2026-11-03.** The active target is **42–47 tok/s**, as
> recorded in the current spec, not the older 50 tok/s goal below. The older
> analysis and action plan are historical: several assumptions (notably that
> a large global L2 cache is the obvious next step and that disk reads alone
> explain the full gap) have since been challenged by measured capacity and
> replay work. Use the update here first.

## 0. Current handoff

- The T1.4g post-prefill governor transition is implemented in Splash checkout
  `/private/tmp/splash-s2-integrated`, commit `4bf5688`. It raises decode
  capacity only after `releaseSharedPrefillArena` confirms an actual release
  and passes the released byte count. Focused expert-growth, refusal,
  memory-governor and runtime-bootstrap tests pass. The full runtime-resources
  suite remains blocked by its injected startup admission case (`0 MiB
  reclaimable`), before reaching the focused cases.
- Kaplumba has the current capacity and replay evidence in
  `evidence/t2.2-memory/post-prefill-capacity-20261103.md`. Those figures are
  **offline projections**, not live acceptance results. At L2=2,816, the
  arena is 11,960,631,296 B and projected max-context footprint is
  18,790,339,464 B, just 142,456 B below the 18,790,481,920 B cap. At L2=3,584,
  the arena and footprint rise by about 1.613 GB, putting the projection about
  1.612 GB over that cap.
- Independent replay math: at an assumed 4.8 GB/s over 128 outputs, 42 tok/s
  allows 14.629 GB of traffic; 47 tok/s with 2% overhead allows about 12.808
  GB. The synthetic L1=60/L2=2,816 replay is 18.228 GB for the 80/70 policy
  and 17.638 GB even with a perfect one-step oracle. L1=60/L2=3,584 replays at
  12.944 GB, near the speed target, but it does not fit the current max-context
  memory cap. Therefore simply freeing 1.6 GB by shrinking this cache is not
  supported as a way to preserve 42–47 tok/s. No safe spare allocation has
  been verified. The layout optimizer's 31.83% reduction is still only a
  one-trace source-demand projection (24.157 GB), not a measured speedup.
- The exact IQ3_S checkpoint is already local; no download is needed. Local
  preparation succeeded from the two `~/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-
  IQ3_S-0000*-of-00002.gguf` shards and the cached DFlash2 draft. Do not rerun
  the 80+ GB digest; prepared directory:
  `/private/tmp/splash-t3b1-worktree/install/models/.resolved/16563ecc3f93fce7ad81f93120f6d5a780f8320324a283ccf667eb003609709a`.
- Live startup was attempted with `/private/tmp/splash-15-root-build/splash`
  and the local checkpoint. At auto memory it reached the protected macOS
  reserve gate (1,994 MiB reclaimable versus 2,048 MiB required, then 1,076 MiB
  and critical pressure). At `--max-memory 16G` it selected 2,774 expert slots
  / 5,670 MiB, then was stopped during an unhealthy Metal command wait; no
  request or throughput result was produced. Both runs were stopped, and no
  model process remains. The box recovered to 14 GiB unused; swap was already
  about 3.1 GiB used before these attempts, so compare swap **deltas**, not its
  absolute number.
- Immediate next work: use the existing actual predictor output and a longer
  (at least 1,024 output) replay to test whether a better layout reduces bytes
  at the L2=2,816 memory footprint; then do a live startup/request only after
  checking no model process owns the engine lock. If the replay cannot fit the
  42 tok/s byte budget, pursue a measured reduction in per-token cache-miss
  traffic or revise the target; do not claim that reclaiming generic reserve
  or increasing L2 is safe. Keep one model process at a time and capture
  `/usr/bin/time -l` phys_footprint plus before/after `sysctl vm.swapusage`.

## 0.1 Current evidence and limits

The currently built Splash binary has SHA-256
`748fa7740550c4c9d175d88c8560c6916440635c4d64103637ae33a9046ce5df`.
It includes T1.4g. This build has not demonstrated the target throughput on a
live request. The synthetic replay uses a short paired trace and proxy bytes;
it omits long-run predictor quality, SSD read amplification, and live system
pressure. Its arithmetic is useful to reject obviously infeasible allocations,
not to certify tokens/s or memory use.

## 1. Executive Summary & Core Discovery

### The Bottleneck Is Disk I/O, Not GPU Compute
In recent screening sessions, throughput plateaued at **10.9–11.28 tok/s** (128 outputs, frozen prompt). Previous notes mistakenly attributed this to a "GPU compute / ALU bottleneck" based on `total_gpu_ms = 11,741 ms`.

Telemetry in [`status-after.json`](spec/splash-iq3-sustained-42-47tps/evidence/15tps-screen-20261102/iq3-hybrid-explore0-longprompt-128-r1.status-after.json) reveals the real bottleneck:
- **30.54 GB of expert weights** were read from the SSD during a single 128-token decode (`streamed_experts.decode.read_bytes = 30,542,544,896`).
- **8,413 ms out of the 11,345 ms decode wall time (74.2%)** was spent inside CPU host steps waiting synchronously on disk reads (`host_steps.work_ms.total = 8413.03 ms`).
- In `SPLASH_EXPERT_EXECUTION=overlap` mode, `total_gpu_ms` includes GPU threadgroups spinning/waiting on completion events while the host thread loads missing experts from disk.
- Hardware math: At **273 GB/s unified memory bandwidth**, the model's active compute demand (~1.45 GB active weights/token under IQ3_S) takes **~5.3 ms per token** (~188 tok/s raw memory-bandwidth ceiling). With DFlash speculative decode (verifying 8 rows with shared weight reads), **50 tok/s is fully achievable on this hardware once disk reads stop blocking the hot path**.

---

## 2. Root Cause: Why Are We Reading 30 GB from Disk?

1. **Low Baseline Expert Residency**:
   - The model has **24,576 total experts** (48 MoE blocks $\times$ 512 experts/block).
   - The current baseline `--expert-memory 9200M` allocates only **86 slots per block** (`l1_slots = 4,128` total), representing only **16.8% residency**.
   - Result: A **24.8% cache miss rate** per decode cycle (`streamed_experts.decode.hit_rate = 75.2%`), generating 2,832 on-demand loads and 24.96 GB of demand disk reads.

2. **The Global Slot Pool (T1.1b) Is Not Yet Integrated**:
   - The building blocks ([`GlobalSlotPool.hpp`](/private/tmp/splash-s2-integrated/runtime/model/GlobalSlotPool.hpp), [`MoeSlotMap`](/private/tmp/splash-s2-integrated/dev/tests/engine/moe_slot_map_test.mm), [`ExpertProtectionPolicy.hpp`](/private/tmp/splash-s2-integrated/runtime/model/ExpertProtectionPolicy.hpp)) have all passed unit tests, but **[`ExpertStore.cpp`](/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp) still uses legacy per-block isolated slot recyclers**.
   - Evicted L1 experts are dropped entirely and must be re-read from SSD on their next activation instead of demoting in-memory to an L2 pool.

3. **Memory Governor Refused Post-Prefill Growth (T1.4d)**:
   - While prefill scratch release (`releaseSharedPrefillArena`) and store growth (`ExpertStore::grow()`) were implemented in Splash commits `2a93ae5` and `9f6fb17`, growth during live runs failed with `denied_reservations`.
   - **Why growth failed**:
     - At startup, `MemoryGovernor` is initialized with `limitBytes_ = startupBudgetBytes` (17,995,923,456 B).
     - Transitioning to the decode limit (`kDecodePhaseBudgetBytes = 18,750,000,000 B`) was placed in `Bootstrap.mm` inside `requireWarmupAndAnnounce()` under `if (decodePhaseTransition && prefillReleaseConfirmed)`.
     - During startup warmup, prefill scratch is *not* released yet, so `prefillReleaseConfirmed` is false at startup!
     - As a result, `limitBytes_` remained stuck at the startup budget (17.99 GB). When `growExpertArena()` requested an additional ~2.5 GB, `tryReserve()` saw `observed (15.78 GB) + requested (2.5 GB) > limitBytes_ (17.99 GB)` and returned `AllocationFailure::EngineBudget`, aborting the growth before decode started.

---

## 3. Immediate Action Plan for Next Model

### Step 1: Fix Decode Phase Transition in `Bootstrap.mm` / `Runtime.cpp`
Ensure `MemoryGovernor::transitionToDecodePhase()` is called when prefill scratch is released during the live request lifecycle, or that `growExpertArena()` requests admission under the decode budget (18.75 GB) rather than being blocked by the startup budget (17.99 GB).
- **Files**:
  - `/private/tmp/splash-s2-integrated/runtime/engine/Bootstrap.mm`
  - `/private/tmp/splash-s2-integrated/runtime/model/Runtime.cpp:513` (`growExpertArena`)
  - `/private/tmp/splash-s2-integrated/runtime/engine/MemoryGovernor.cpp`
- **Verification**: Run `dev/tests/engine/memory_governor_test.cpp` and `runtime_bootstrap_test.mm`.

### Step 2: Implement T1.1b (Wire `GlobalSlotPool` into `ExpertStore`)
Replace the isolated per-block `SlotRecycler` in [`ExpertStore.cpp`](/private/tmp/splash-s2-integrated/runtime/model/ExpertStore.cpp) with the verified [`GlobalSlotPool`](/private/tmp/splash-s2-integrated/runtime/model/GlobalSlotPool.hpp).
- On L1 replacement, demote the old expert to L2 in-place (no byte copy).
- On lookup, check `GlobalSlotPool::place()`: if it's resident in L2, promote it in-place and update the block's `slotTable`.
- Only on a true miss across L1 and L2, read from staging and GPU-repack.
- **Fail-first test**: Verify with unit tests in `dev/tests/engine/expert_store_test.mm` and ensure `global_slot_pool_test` passes.

### Step 3: Verify the Live 128-token Screen (T1.8)
Run the server with the integrated binary from `/private/tmp/splash-s2-integrated`:
```bash
/private/tmp/splash-15-root-build/splash --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S ...
```
- Verify in `/status` that:
  1. `streamed_experts.decode.demand_read_bytes` drops drastically.
  2. `host_steps.work_ms.total` collapses from 8,413 ms toward zero.
  3. Decode tokens/sec scales up toward the 50 tok/s target.
- Observe process `phys_footprint` and ensure zero host swap growth (`sysctl vm.swapusage`).
