# L27 — Host overhead per cycle (planning, staging, ExpertStore bookkeeping) — stance: archaeologist

**Verdict: ZERO idea records.** I read the engine source at
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (read-only), the shipped config
`~/.kaplumba/bin/splash-chat`, `FACTS.md`, and the W0/F8 dead-list reports. Every
host-side mechanism that is half-built, flag-gated off, or tuned for the 15 GB
config either (a) is already ON at 10.7 GB, (b) was measured and killed, or
(c) is an instrumentation/scheduler sketch that cannot yield a cycle-time win
without growing memory or doing a large rewrite for <2%. No changed condition
at 10.7 GB revives any of them. This agrees with the independent L27-physicist
bound (≤+4% realisable, +100% required).

## 1. Flag archaeology: shipped 10.7 GB state of every host/scheduling flag

Source: `~/.kaplumba/bin/splash-chat:25-45` (all values MEASURED from the file on disk).

```
flag                              value @10.7 GB   source in engine
SPLASH_EXPERT_EXECUTION           overlap          ExpertExecution.hpp:37-51 (Full/Serial/ResidentSplitOverlap)
SPLASH_EXPERT_STAGING_LANES       1                ExpertStore.cpp:353-363
SPLASH_EXPERT_DEFER_AHEAD_WAIT    1                ExpertStore.cpp:1995
SPLASH_EXPERT_EARLY_AHEAD         1                ExpertStore.cpp:3453
SPLASH_SSD_READERS / AHEAD_READERS 8 / 6           SsdReaders.cpp (dead to tune: F8e-c:76,80)
SPLASH_EXPERT_PREFETCH_LIMIT      10               ExpertStore.cpp (dead: F8e-c:80)
SPLASH_EXPERT_CACHE_POLICY        lrfu             ExpertStore.cpp:421-446
SPLASH_PACKED_MERGE               UNSET -> off     PackedMerge.hpp:11-21, ExpertStore.cpp:1752-1753
SPLASH_EXPERT_CACHE_ROWS          UNSET -> off     ExpertStore.cpp:370-384
SPLASH_PREFILL_CARRY_AHEAD        unset -> ON      ExpertStore.cpp:458-464
SPLASH_PREFILL_DEEP_AHEAD         unset -> off     ExpertStore.cpp:467-473
SPLASH_EXPERT_TOKEN_TABLE         UNSET -> off     ExpertStore.cpp:3759 (killed: 11.91 vs 12.19, splash-chat:41)
```

So the "half-built / gated-off" candidates relevant to L27 are only four:
`SPLASH_PACKED_MERGE`, `SPLASH_EXPERT_CACHE_ROWS`, `SPLASH_PREFILL_DEEP_AHEAD`,
and the un-finished pipeline/retention structures in `ExpertStoreStats.hpp`.
Each is dispositioned below.

## 2. Disposition of each archaeologist find (what it would do at 10.7 GB)

### F1 — `SPLASH_PACKED_MERGE` (gated off): WOULD MAKE 10.7 GB SLOWER. DEAD.
`PackedMerge.hpp:44-58` merges an expert's gate/up/down into one `preadv`,
which would cut the per-read staging/host bookkeeping (the L27 mechanism). It is
implemented and wired (`ExpertStore.cpp:869,1752-1753`) but off by default, so it
looks like a free host-overhead win. It is not: ABAB×2 11.95/11.52 vs control
12.09–12.34 (`W0/F8c-a.md:55`), spec variant 10.63 vs 14.57 (−27%) with +7%
MB/token (`W0/F8b-b.md:26`), and −35% (8.72 vs 13.50) with +15% MB/token
(`W0/F8e-c.md:175`). **Changed condition at 10.7 GB?** None: the kills are at or
near the shipped config and the mechanism adds bytes, which FACTS.md:34-38 says
is the wrong direction. Do not re-propose.

### F2 — `SPLASH_EXPERT_CACHE_ROWS` (gated off, "tuned for 4 lanes"): INERT at 10.7 GB.
`ExpertStore.cpp:370-384` lowers the streamed-cache *planning* floor to match a
smaller staging cycle; the shipped config already sets
`SPLASH_EXPERT_STAGING_LANES=1` (8 rows) but leaves `CACHE_ROWS` unset, so the
planner uses `kCycleRows=32` (`ExpertStore.cpp:346`) — a genuine 4-lane/15 GB
default left unadjusted at 10.7 GB. **But** its only use is
`minimumStreamedSlots()` at `ExpertStore.cpp:613-620`, which feeds
`minimumBytesOf()` (`ExpertStore.cpp:624-643`) — the *smallest store the engine
will plan/accept*, not the live arena. The live arena is fixed at 4950M/2362
slots by `--expert-memory 4950M` (`splash-chat:74`) and the floor is anyway
clamped to 128 (`ExpertStore.cpp:615`): `max(32·10,128)=320` → `max(8·10,128)=128`,
but neither changes the 2362 resident slots. Memory delta 0 MB, cycle-time
delta 0. The related "floor 58" slot-table tweak measured +1.6% inside spread
and +0.1 hit-pt (`W0/F8b-c.md:17`), i.e. also dead. No idea.

### F3 — `SPLASH_PREFILL_DEEP_AHEAD` / `carryAhead` (prefill-only): OUT OF LENS.
`ExpertStore.cpp:452-473`: `carryAhead()` is ON by default, `deepAhead()` off;
both are explicitly prefill subset mechanisms (spec 49/52), not decode
host steps. The decode equivalent already ships: `SPLASH_EXPERT_EARLY_AHEAD=1`
(`ExpertStore.cpp:3453`) and one-layer lookahead reuse (`splash-chat:39`).
Deeper chains were killed (`FACTS.md:117`, `W0/F8b-c.md:11`: −8%). No idea.

### F4 — un-finished pipeline / retention structures: DIAGNOSTICS, NOT GAINS.
`ExpertStoreStats.hpp:29-49` declares a `pipeline` block with
`causalReadBytesValid=false`, `schedulerCountersValid=false`,
`physicalReadBytesValid=false`, and `exposedGapNanoseconds=0`, commented "Counters
that require the future overlapped scheduler or device I/O telemetry". A
grep across `runtime/**/*.{cpp,hpp,mm,h}` finds `exposedGapNanoseconds` only at
`ExpertStoreStats.hpp:45` and its `/status` print at `Status.cpp:307` — **no
producer ever sets it**, so `/status` reports a constant 0. `ExpertReadSchedule.hpp:23`
likewise calls itself "CPU-only admission state for a future read pipeline. It
does not perform I/O." `ExpertStoreStats.hpp:29-36` says the L2 tier "stays
disabled/zero until the global pool is integrated" and `GlobalSlotPool.hpp`
is not wired into a second resident tier.
**What they would do at 10.7 GB:** at most give the coordinator the missing
SSD-busy / exposed-gap measurement that `FACTS.md:148-149` asks for (the
`SPLASH_EXPERT_SLOT_TRACE` hook at `ExpertStore.cpp:100` is the live path). They
cannot by themselves change cycle time; an L2 tier would need extra memory,
which the spec forbids (`spec.md:31-32`), and the closest measured two-tier
test was −1–2% (`W0/F8e-a.md:14`). No gain idea.

## 3. The two "still open" L27 items in the dead list — both now resolved kill

`W0/F8b-c.md:41` lists the only unmeasured decode-host ideas as Idea 3 and
Idea 4 from `60-decode-speed-freebuff/ideas.md`:

- **Idea 3 — overlap host read-plan build** (`60…/ideas.md:100-112`): premise is
  that the 10.78 ms/cycle host staging (`FACTS.md:43`) is serial while the disk
  idles. The gpu-step-diet trace refutes this: the ~26.8 ms `issue→finish`
  (early-ahead planning + again-prep) **already runs while reads are in
  flight**, and true pre-read staging is **0.18 ms/cycle**
  (`spec/splash-gpu-step-diet/implementation_notes.md:19-20`; D1 REJECTED at
  `:20`, gate 6.2 ms). So there is no ~10 ms window to overlap. At 10.7 GB the
  same 0.18 ms is 0.11% of the 168.2 ms cycle (`FACTS.md:15`; DERIVED).
- **Idea 4 — finalize→submit gap** (`60…/ideas.md:114-123`): 2.28 ms/cycle
  MEASURED (`FACTS.md:47`); the monolithic-command-buffer test found no clear
  timing gain and the estimate was withdrawn; PARKED, reopen only ≥4 ms/cycle
  (`61-decode-one-command-buffer/tasks.md:14-16`). At 10.7 GB it is 1.36% of the
  cycle (DERIVED) — below any keep gate, and there is no non-overlapped host
  window to hide it in (same D1 result).
- The sibling **Idea 5 — pickup+signal** 3.48 ms/cycle (`FACTS.md:46`) requires
  removing the 48 host steps; "the whole prize is 5.8 ms (5.3%) ... not built"
  (`gpu-step-diet:37`), and the clean one-command-buffer prototype was ~1.5
  ms/cycle (~1%) (`61…/tasks.md:14`). At 10.7 GB, 5.94 ms of genuinely serial
  host work total = 3.5% → ≤12.66 tok/s (DERIVED, cross-checks L27-physicist §2).

`FACTS.md:48` records that no per-bucket ledger exists at 10.7 GB (NOT FOUND),
but a *longer* cycle (168.2 vs 123.4 ms @15 GB; `FACTS.md:15` vs `:41`) makes
a fixed host cost a *smaller* fraction — so the missing measurement can only
lower L27's value, not raise it.

## 4. Conclusion / confidence

Zero idea records. The archaeologist route and the physicist route agree: the
host-overhead family is a closed, ≤+4% bucket, while 2x needs ≤185 MB/token
(`FACTS.md:33`) and L27 changes neither bytes nor τ. **Confidence: high** that
no L27 idea survives; **med** on the exact 10.7 GB host split (unmeasured —
`FACTS.md:48`). The only constructive contribution from this lens is to point
the coordinator at the existing zero-behaviour-change stamps
(`SPLASH_EXPERT_SLOT_TRACE`, `ExpertStore.cpp:100`; LD/RD/BLK/TAIL from
`gpu-step-diet:4-7`) to close that NOT FOUND during implementation, and to record
that `ExpertStoreStats.hpp:45` `exposed_gap_ns` is a dead metric with no
producer so it must not be trusted as an SSD-busy measurement.

No files were edited; no model or build was run.
