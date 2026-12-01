# Job E: idle-between-turns KV RAM (R8 / T8)

- Spec: `/Users/zayaantaha/coding/kaplumba/spec/inkling-kv-half-32k/` (R8, interview answers, research.md)
- Worktree: `/Users/zayaantaha/.kaplumba/work/kvhalf-e` (detached HEAD 3becb28). Source read-only. No model load, no server, no port contact, no commits, no GPU work.
- Path convention: `runtime/...:N` is relative to the worktree root above.
- Tags: **[Src]** verified in source at the cited line. **[Snap]** arithmetic on the live `/status` snapshot in task.md. **[Est]** estimate, not measured. **[Inf]** inference from source plus snapshot, to be confirmed by measurement.

---

## 0. Verdict (read this first)

1. **Idle KV has no timer.** Nothing evicts cached KV pages between turns. RAM is given back only (a) under a memory claim, or (b) under macOS host pressure when headroom is under 1 GiB. The write-behind copy to disk does not run at all on Studio's temporary tier unless something demands it.
2. **The idle bytes are mostly local (window) K/V of Full pages, not global K/V.** In the task.md snapshot, 224 of 1,022 resident pages are Full (5 MiB of local K/V each, 1,120 MiB in total). Global K/V is 1,022 MiB. Free-slot slack is 90 MiB.
3. **The 224 Full pages are almost certainly the 32-page tails that state checkpoints pin.** Those tails are what branch-back to an older message needs. The spec says branch-back must not get slower. So the largest idle pool is protected by the spec, and the only lever the spec leaves is the tails of *other* conversations, which the snapshot cannot separate out.
4. **The 50% target is not reachable for a single ~32k-token conversation.** The minimum resident set for the newest chat's follow-up is about **1,182 MiB** [Est], against a 50% target of **1,116 MiB** of the 2,232 MiB allocated [Snap]. Even dropping everything outside that set gives at most **47%** [Est].
5. **The change that is still exact and zero-write is "idle copy-then-drop of non-current conversations, with tails protected".** It returns memory only for disk-copied pages of other conversations. Its size is unknown until a per-conversation breakdown is measured. Expect near 0 MiB if the snapshot is one conversation with checkpoints, and up to roughly 960 MiB if the snapshot is mostly other chats. Both are estimates.
6. **Decision needed from the user:** does "branch-back must not get slower" also cover older checkpoints of the *same* conversation, or only the newest one? The interview answer says any older message; R8 says current chat. This decides whether the 960 MiB of checkpoint tails is in scope at all. See §6.

---

## 1. What keeps cached pages in RAM between turns

**Ownership.** A KV block's page is owned by the cache (a "prefix" reference) once it is published. Requests hold separate counted references. [Src] `runtime/engine/KvPool.hpp:98-100`; `runtime/engine/KvPool.cpp:111-113` (`prefixPages++`). `/status` reports this as `kv.pages_cache` = `pool.pagesPrefix` [Src] `runtime/engine/Status.cpp:456`.

**Request end.** `Cache::endRequest` drops the request's references and its last cut's copy handles. It does not free the cache-owned pages. [Src] `runtime/engine/Cache.cpp:199-233`. So a finished turn's whole chain stays resident.

**Window trim is not idle.** Full-to-Slim trimming (`Cache::trimWindows`, `runtime/engine/Cache.cpp:2386-2447`) runs only from command preparation, once per command. [Src] `runtime/engine/Engine.cpp:1611-1636`. Nothing trims after the last command, so the tails of a finished turn stay Full until the next command.

**States pin tails.** Each composite state (a checkpoint, a head, or an ordinary state) pins the `windowPages` (32) blocks that end at it. [Src] `runtime/engine/KvCache.hpp:81-95`; `runtime/engine/KvCache.cpp:388-396` (`windowPins`, `pinnedBlocks_`), `runtime/engine/KvCache.cpp:458-467` (`tailPins`, Full-form blocks only). A block with a window pin is not trimmable. [Src] `runtime/engine/KvCache.cpp:1116-1125` (`trimmable = ... && !entry.windowPins`). A state is refused unless its tail is Full, or Full on disk. [Src] `runtime/engine/Cache.cpp:518-523` (`stateTailFull`); `runtime/engine/KvCache.hpp:219` (`tailFull`).

**A state in RAM needs its KV resident.** [Src] `runtime/engine/Cache.hpp:384-387`. Reclaim takes the state before its page.

**Who frees RAM at idle (complete list from source):**

| Trigger | Source | Frees KV? |
|---|---|---|
| Engine idle timer | none for KV. `Engine::idle()` = no requests and no command (`runtime/engine/Engine.hpp:288-290`). | No |
| Vision weights, 5 s | `runtime/model/VisionIdle.hpp:11`; `runtime/engine/Engine.cpp:2316-2320` | No (weights) |
| Prefill scratch, 30 s | `runtime/model/ReleasableScratch.hpp:20`; `Engine.cpp:2322` | No (scratch) |
| Weights idle release | `Engine.cpp:2323`, `Engine.cpp:2327` | No (weights) |
| Idle model buffers | `EngineMemory.cpp:1156-1171`, called only inside a claim's take | Not KV, and only on demand |
| Memory claim (admission or growth) | `EngineVictims::take` (`runtime/engine/EngineMemory.cpp:1156`), `Cache::peek/take` (`runtime/engine/Cache.cpp:1317, 1370`) | Yes, on demand |
| Host pass (macOS headroom short) | `MemoryGovernor::controlPass` (`runtime/engine/MemoryGovernor.cpp:490-525`), `hostPass` (`:442`). Triggers when `deficitBytes` > 0 (`:373-380`), with a 1 GiB margin (`runtime/engine/MemoryLedger.hpp:34`) and a 1 s settle (`:36`). | Yes, on host pressure, **even at idle** |

The host-pass row is the one real idle path. On this 24 GiB box it fires whenever free headroom drops under about 1 GiB plus refused demand. [Src] `MemoryGovernor.cpp:373-380`. Whether it fired during the 2.14 GiB snapshot is not recorded, so this is unmeasured.

**Eviction order when a claim does need memory.** The reclaim walk orders victims by `lastUsed` (shared monotonic recency). [Src] `runtime/engine/CacheRecency.hpp:9-25`; `Cache.cpp:1496` (`takeOldest`), `Cache.cpp:1621-1649` (`reclaimKvLeaf`):
- A leaf that has a disk copy is dropped at once. No write. [Src] `Cache.cpp:1625-1628` calls `kv_.dropPage`, which requires `residentChildren == 0`, no active users, and no hold. [Src] `runtime/engine/KvCache.cpp:917-922`.
- A leaf with no copy but a state needing it is demoted (a write, `demoteKv` at `Cache.cpp:2732`), or erased.
- `Cache::releaseTails` (`Cache.cpp:2347-2385`) evicts states whose tails hold passed pages, keeping each request's head state and newest state.

**Disk writes.**
- Studio runs a *temporary* disk tier ("Persistent cache off ... the SSD cache keeps temporary files", `runtime/engine/RuntimeResources.mm:253`). `persistent_` is false. [Src] `runtime/engine/Cache.cpp:48`.
- Write-behind on a temporary tier copies only on *demand*: `copying() = persistent || demandBytes_ != 0` [Src] `runtime/engine/WriteBehind.cpp:44`. Demand comes from the memory governor (`Engine::copyDemandBytes`, `runtime/engine/EngineMemory.cpp:235-247`). Points are queued with a 10 s delay and a 2048-token minimum (`runtime/engine/WriteBehind.hpp:56-57`), but they are not written without demand (`WriteBehind.hpp:35-42`).
- So copies on disk exist only where an earlier claim created demand. The 590 disk blocks in the snapshot are an accident of past demand. Nothing wrote them for R8.

**What a follow-up in the most recent chat needs resident for today's TTFT.**
- Global K/V of the whole chain. Every prefill row and every decode token reads all global layers over all keys, with no sparsity. [Src] `research.md:115-131` (R3 audit, "dense global reads"). So all Slim pages of the chain must stay resident. If they are restored from disk, about 1 GB of reads are added to a 0.69 s TTFT [Est], since SSD is 4.25 to 5.5 GB/s [research.md, R3 verdict].
- Full tail of the newest point: the 32 blocks before it (local K/V of the last 1024 tokens) [Src] `KvCache.hpp:81-95`.
- The deepest state in RAM, which sits on a resident block [Src] `Cache.hpp:384-387`.

**Branch-back to an older checkpoint in the same chat** needs that checkpoint's state and its 32-block Full tail. A tail on disk is read back whole: 32 × 6 MiB = 192 MiB [Est, from page sizes]. Measured branch-back today is 0.25 to 0.29 s (`spec/inkling-kv-half-32k/implementation_notes.md`, T1 and T5c lines).

---

## 2. Byte budget of idle KV (2,142 MiB used, 2,232 MiB allocated)

Input: task.md snapshot `kv.allocated_bytes` 2,340,421,632; `pages_cache` 1,022; `pages_free` 40; window full 224 / slim 798; `pinned_blocks` 485; `disk kv_blocks` 590, 2.36 GB on disk, nonpersistent.

**Page sizes [Src]:** Full page = 48 applications × 4 KiB × 32 tokens = 6 MiB; Slim page = 8 global applications × 4 KiB × 32 = 1 MiB. So Full = Slim + 5 MiB local (`research.md` R2 §1; `spec/inkling-kv-reuse-efficiency/implementation_notes.md:1`). Extent sizes at Studio's launch: 18 pages per extent, so 108 MiB Full and 18 MiB Slim [Src, `research.md` R2 §2].

**Extent solve [Snap, derived]:** 2,232 MiB = 108·a + 18·b. Pages allocated are 18(a+b). Used + free = 1,062 pages gives a + b = 59. Combined: a = 13 Full extents, b = 46 Slim extents. That gives 234 Full and 828 Slim pages allocated, and 10 free Full and 30 free Slim (the free split is derived; the total 40 is measured). Check: 224 + 798 + 10 + 30 = 1,062.

| Bucket (idle snapshot) | Pages | MiB | % of 2,232 allocated | Basis |
|---|---:|---:|---:|---|
| **Global K/V**, all resident pages (1 MiB each) | 1,022 | 1,022 | 45.8% | [Snap] + [Src] page sizes |
| **Local K/V of Full pages** (5 MiB each) | 224 | 1,120 | 50.2% | [Snap] + [Src] |
| &nbsp;&nbsp;of which newest point's tail (32 pages) | 32 | 160 | 7.2% | [Est] |
| &nbsp;&nbsp;of which other Full pages (tails of other states, or of other conversations) | 192 | 960 | 43.0% | [Inf] see below |
| **Free-slot slack** (10 Full × 6 + 30 Slim × 1) | 40 | 90 | 4.0% | [Snap, derived] |
| **Total allocated** | | **2,232** | 100% | [Snap] exact |

**Which of the 2,142 MiB have an exact disk copy?** Not reported in `/status`. [Unknown] Known: 590 blocks have a disk copy in total (`kv_blocks`, `runtime/engine/Status.cpp:531`), about 2,250 MiB on disk. If every copy is page-sized, that is about 332 Full and 258 Slim copies [Est]. Those copies are not all resident, so this does not give the resident-with-copy figure.

**Pinned blocks, a useful inference.** `pinned_blocks` = 485 counts blocks that some state's tail holds, in any residency (`KvCache.cpp:388-396`). Resident pinned blocks must be Full, because a pinned block is not trimmable (`KvCache.cpp:1125`) and states are refused unless their tail is Full (`Cache.cpp:518-523`). Only 224 Full pages are resident. So **at least 261 of the 485 tail-pinned blocks are not in RAM** [Inf]. The older checkpoints' tails are already largely on disk, not in RAM. That is consistent with the reclaim order (§1).

**Cross-check with the reuse-efficiency snapshot** (`spec/inkling-kv-reuse-efficiency/implementation_notes.md:3`): 284 Full and 288 Slim used, 1,992 MiB used, 2,142 MiB allocated [Snap, from notes]. There local Full bytes are 284 × 5 = 1,420 MiB, which is **71% of used**. Across both snapshots the local K/V of Full pages is 52 to 71% of used idle bytes. Global K/V is 29 to 48%.

**Decomposition of the 960 MiB "other Full" pool [Unknown].** It is either:
- (a) tails of older checkpoints of the *same* conversation. Branch-back to them is protected by the spec (§6), so this pool is out of scope. Or
- (b) tails of other conversations. This pool is in scope under the idle drop in §4.

The snapshot cannot tell (a) from (b). The 1,022 resident pages are consistent with one ~32.6k-token chain plus checkpoint tails [Inf]. That would make (a) the likely case, and idle drop would return close to 0 MiB. This is the first thing the measurement in §5 must settle.

---

## 3. Feasibility of 50% at idle

Target: 50% of allocated = **1,116 MiB** (or 50% of used = 1,071 MiB). [Snap]

**Floor for the newest conversation alone** [Est]: its N resident chain pages, all global K/V (N × 1 MiB), plus its own 32-page Full tail (32 × 5 MiB extra): `floor(N) = N + 160` MiB.
- N = 1,022 (the snapshot): floor = 1,182 MiB. Already above 1,116.
- N = 1,014 (the 32,468-token T1 prompt, `research.md` R2 §4): floor = 1,174 MiB. Also above.
- Largest N for ≤ 1,116 MiB, if the 90 MiB slack is released: N ≤ 956 pages, about **30.6k tokens**.
- Largest N for ≤ 1,116 MiB, if the 90 MiB slack stays: N ≤ 866 pages, about **27.7k tokens**.

**Best case with every non-newest byte dropped** [Est]: 2,232 − 1,182 = 1,050 MiB returned, **47.0%**. So 50% is infeasible for a 32k newest conversation with tails protected.

**Conclusion:** R8 as written (≥50% returned, newest chat unchanged) holds only if the newest conversation is under about 28k to 31k tokens. For the 32k workload that motivates the spec, it does not hold, with or without idle drop. Any reduction above 47% needs a change to the newest chat's own K/V, which is R7 (the codec) or the window, both out of R8's scope.

---

## 4. Smallest exact change: idle copy-then-drop of non-current conversations

### 4.1 Definition

- **K1 (kept, always):** the chain of the newest point (highest `lastUsed` state, `CacheRecency`), with its 32-block tail. Plus the chains of any request in a lane. Stays resident.
- **K2 (kept by default, policy open):** tails of checkpoint states of the newest conversation, for branch-back. See §6.
- **D (droppable):** resident blocks not in K1 or K2, with a disk copy for their K/V in their current form (`kv_.slot`), no transfer in flight, not poisoned, no active user, no hold, and no resident state that needs them. States in RAM on D are either also disk-copied (and go with the drop) or keep their blocks.

### 4.2 Mechanism (phase 1, zero writes)

- At `Engine::idle()` (`runtime/engine/Engine.hpp:288`) for T_idle (proposal: 30 s, the same class as `runtime/model/ReleasableScratch.hpp:20`), request one **Optional-class ledger claim** for D bytes, with timing Immediate.
- Let the existing walk pick the victims: `Cache::walkFor` (`runtime/engine/Cache.cpp:727`) and `Cache::peek` (`:1317`). Each D leaf goes through `reclaimKvLeaf` (`:1621`), which calls `kv_.dropPage` (`runtime/engine/KvCache.cpp:917`). This reuses the existing invariants (`residentChildren`, active users, holds, state-in-RAM) instead of re-implementing them. Calling `dropPage` by hand throws `std::logic_error` on those conditions (`KvCache.cpp:919-922`), so do not bypass the walk.
- Victim filter: a new predicate on `VictimQuery` (or `TakeRights`), passed through `Engine::EngineVictims::take` (`runtime/engine/EngineMemory.cpp:1156`), that admits only D.
- Between commands only (`pending_` is null), so no command reads a page being dropped.

### 4.3 Expected return [Est, unmeasured]

Returned bytes = Σ bytes of resident D blocks.

- If the snapshot is one conversation with checkpoint tails (§2, case a): D ≈ the blocks not in K1 or K2, which are mostly Slim pages not on any tail. Expect ~0 to 60 MiB, then the empty-extent release (`pool_.reclaimEmptyExtents`, called at `runtime/engine/Cache.cpp:1485` and `:1543-1545`) on top. Under 50%.
- If the 960 MiB pool is other conversations (case b) and all of it has disk copies: returns up to ~960 MiB, which is ~43%. Plus slack, that is ~47%. Still under 50% for the 32k newest chat (§3).

### 4.4 Interaction with the 2-lane server

- Studio runs `--max-concurrent-requests 2` (task.md). Drop runs only when `Engine::idle()`. If a request arrives mid-drop, the existing walk already refuses to take held or active blocks, so nothing needs to be added for correctness.
- A restore in progress (`restores_`, started by `Cache::startRestore`, `runtime/engine/Cache.cpp:2709`) holds its block. A drop must not take a block with a pending restore. The walk should check `restores_` and skip those. The existing `endRequest` path shows the pattern (`runtime/engine/Cache.cpp:199-233`).
- With two active conversations, K1 is the union of both chains. The "newest" definition must use the lane's chains, not one point.

### 4.5 Risks

1. **Branch-back to an older message gets slower** if K2 or any dropped tail is restored from disk: 192 MiB of reads per checkpoint [Est], at 4.25 to 5.5 GB/s, roughly +35 to +45 ms [Est] on a 0.25 to 0.29 s branch-back, about 12 to 18% [Est]. The spec forbids this. It is only acceptable if measured within the run-to-run spread. Keep K2 out of D unless the user accepts it.
2. **Thrash:** the user returns to an older chat every turn, and each return restores what was dropped. The 30 s idle threshold limits this to real idle.
3. **Copy-coverage gap:** D is limited to blocks that already have a copy. Phase 1 cannot free a Full page with no copy. Phase 2 (below) adds writes.
4. **Phase 2, copy-then-drop (only if phase 1 falls short and the user allows writes):** demand the copies through write-behind at idle (`runtime/engine/WriteBehind.cpp:71` `run(demandBytes)`; `runtime/engine/EngineMemory.cpp:235-247`). Cost: one write of each copied page, up to ~1.3 GB [Est]. Disk quota is 4 GiB (`--max-cache-disk 4G`) with 2.36 GB in use (task.md). The copies would push past the quota, and `Cache::keepDiskLimit` (`runtime/engine/Cache.cpp:2917`) then gives copies up, which can drop copies R8 needs. Needs a quota check before writing.
5. **SSD write budget:** `--max-cache-disk-writes` is unset by default, so every write passes (`runtime/model/SlotFile.hpp:47`). Idle writes are not gated.
6. **Telemetry is missing.** `/status` does not split resident bytes by class. Without that, nothing can be verified. See §5 phase 0.

### 4.6 File touchpoints

| File | Intent |
|---|---|
| `runtime/engine/Engine.cpp` (loop ~`:264`, `nextWakeupMilliseconds` `:595`, idle hook near `:2316`) | Idle trigger after T_idle, wakeup scheduling |
| `runtime/engine/EngineMemory.cpp` (`EngineVictims::take` `:1156`) | Admit D victims only |
| `runtime/engine/Cache.cpp` (`walkFor` `:727`, `peek` `:1317`, `reclaimKvLeaf` `:1621`) | Victim predicate; never bypass the walk |
| `runtime/engine/MemoryGovernor.cpp` / `MemoryLedger.hpp` | Idle claim class and timing |
| `runtime/engine/Status.cpp:448-470` (`writeKv`) | New counters: resident bytes by class (phase 0) |
| `dev/tests/engine/cache_property_test.cpp`, `engine_cache_test.cpp`, `kv_page_cache_test.cpp`, `persistent_cache_test.cpp` | Unit tests: K1/K2 never dropped; D dropped leaf-first; restore-pending blocks skipped; sabotage each predicate |

`KvCache.cpp` `dropPage` and `orders` are not changed.

---

## 5. Measurement plan (coordinator-run, `spec/inkling-kv-half-32k/kvbench.py`)

**Phase 0 (source, before any run):** add per-class counters to `/status` `kv`: resident pages and bytes split into {K1 chain, K2 checkpoint tails, D with copy, D without copy}. Without this, the §2 decomposition stays an inference.

**Scenario (new `KVBENCH_SCEN=chats`).** Current `kvbench.py` has no idle phase: its sampler polls `/status` every 0.2 s only while a request runs (`kvbench.py:83-104`), and it sleeps at `:129` and `:158`. Add:

1. Chat A: 32.5k-token prompt, r1 (cold) and r2 (follow-up) and r3 (branch-back to its prefix). Same as today.
2. Chat B: ~8k-token prompt, one turn. Chat C: ~4k-token prompt, one turn. Chat C is the newest.
3. **Idle 45 s** (past T_idle + settle). Sample `/status` `kv` every 2 s: `allocated_bytes`, `active_bytes`, `pages_cache`, `pages_free`, `window.full_pages`, `window.slim_pages`, `window.pinned_blocks`, `disk.kv_blocks`, plus the phase-0 counters. Also `phys_footprint` via `/usr/bin/time -l` on the server PID (AGENTS.md §10.3).
4. Then, in chat C: follow-up r4 (TTFT), branch-back r5 to C's checkpoint (TTFT).
5. Then, in chat A: follow-up r6 (TTFT). This is the cost of dropping A. Report it, do not gate it, until §6 is answered.

**Arms:** baseline (`base2`, current binary) vs candidate, interleaved A B A B, 3 to 5 reps (AGENTS.md §10.2 #5). Report medians and spread for: idle allocated bytes, idle `phys_footprint`, r4 TTFT, r5 TTFT, r6 TTFT.

**Quality:** deterministic arms (`verify-rows all`, as `det2`/`det1`), comparing `text_hash` of r1 to r5 against the baseline hash `c284ff498471` (`spec/inkling-kv-half-32k/implementation_notes.md`, T5c). A branch-back text must match.

**Gates:** idle allocated ≤ 1,116 MiB (50%), r4 TTFT and r5 TTFT within baseline spread, text hashes identical. The gate fails by design if §3 holds (N ≥ 956 for the 32k chat); the report must then say so, with the measured floor.

**Kill condition for phase 1:** if the phase-0 counters show D with copies < 100 MiB, stop. Idle drop cannot reach 50%, and no run is needed.

---

## 6. Open questions and conflicts (for the user)

1. **Conflict:** interview answer "branching back to an older message must NOT get slower" vs R8 "no slower branch-back in the current chat". Does the first also cover older checkpoints of the same conversation? If yes, the 960 MiB "other Full" pool in §2 is out of scope and R8 is effectively infeasible (§3, 0 MiB). If no, it is the main lever.
2. Is the newest conversation expected to exceed ~28k to 31k tokens? §3 says 50% is infeasible above that, with tails protected.
3. Is the 5 to 30 s branch-back slowdown from restoring a dropped older-chat tail acceptable (§4.5 risk 1), or must every older tail stay resident?
4. Is a copy-write budget at idle acceptable (phase 2), given the 4 GiB quota and 2.36 GB in use?
5. Should the host-pass path (`MemoryGovernor.cpp:490-525`) be allowed to drop older tails at idle when headroom is short? That is already allowed today and is not counted as a change.

---

## 7. What was not done, and limits

- No source edits, no build, no runs, no commits. Only this file was written.
- Measurements in this report are only the task.md snapshot and the reuse-efficiency notes. Every per-class number is derived or estimated, as marked.
- The T_idle value (30 s), the 90 MiB slack release, and the 1,182 MiB floor are estimates. Confirm them with §5 phase 0 before any build.
- The SSD bandwidth (4.25 to 5.5 GB/s) and the 32-token page size are taken from `research.md`. They are not re-measured here.
- Not checked: whether the host-pass deficit fired during the snapshot (not recorded).
