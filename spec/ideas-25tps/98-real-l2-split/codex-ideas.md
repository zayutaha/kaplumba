# Codex idea hunt: exact no-footprint decode levers

**Scope:** read-only inspection of the current `agent/93-pen` decode path; proposed changes only. All gains below are **DERIVED** ceilings or the supplied **MEASURED** comparison, not forecasts. Use the supplied ~190 ms/cycle for arithmetic; these ceilings assume the full interval named is on the token critical path, which is not established.

## 1. Admit cache-resident expert reads before SSD-bound reads

- **Mechanism:** classify candidate expert projection ranges by residency, then submit resident ranges first and SSD-backed ranges second (or keep them in separate batches). The reader scheduler currently receives pieces in a batch; `readPiece` calls `readFile`/`readFileGather` and does not distinguish page-cache hits from storage misses. This can let cheap cache copies become staged/repacked while slower SSD reads continue, reducing the final demand join if the current ordering leaves cache work behind SSD work.
- **Where:** `runtime/model/ExpertStore.cpp:1952-1995` (`readPiece`); `:2231-2238` (demand batch construction); `runtime/model/ExpertReadSchedule.hpp:99-135` (request ordering). Read-ahead candidate creation is at `:3223-3259`.
- **Why exact:** classification/order changes no tensor values, arena size, or weights. A residency hint can be stale between classification and `readFile`; retain ordinary reads as the correctness path. `mincore` on a mapped weight file is a candidate hint, not proof of an eventual physical read.
- **Arithmetic:** **MEASURED input:** arena serves ~52%; page cache serves many misses; uncached reads cost −31% throughput; SSD is ~77% busy, leaving ~46 ms of a 190 ms cycle idle. **DERIVED ceiling:** if all 46 ms idle is recoverable critical-path wait, cycle falls to 144 ms, throughput ceiling is `190/144−1 = 31.9%` higher (about 17.7 vs 13.4 tok/s, +4.3 tok/s). Actual gain could be zero: idle time may not overlap a critical wait, and reordering cannot manufacture SSD bandwidth.
- **Cheapest test:** add a temporary flag-gated residency classification/order switch to existing demand-piece batching, with an off default; compare wait time for cache-classified versus SSD-classified bytes and verify output identity. There is no existing exact flag for this ordering.

## 2. Raise ahead-reader parallelism to spend observed SSD idle time

- **Mechanism:** let more already-selected next-block reads be in flight, shortening their completion tail so fewer demand reads remain at the next block boundary. The code already exposes `SPLASH_AHEAD_READERS`; speculative requests are scheduled with speculative priority and bounded/admitted separately, so this is a direct tuning knob rather than new prefetch prediction.
- **Where:** `runtime/model/ExpertStore.cpp:3252-3259` (`SPLASH_AHEAD_READERS` and batch start); `runtime/model/SsdReaders.cpp:193-215, 590-620` (batch scheduling and speculative admission); demand join at `ExpertStore.cpp:2237-2238`.
- **Why exact:** changes timing only; no new cache slots or model changes. More concurrent reads can increase contention, so preserve demand priority and test within existing reader cap (max 32).
- **Arithmetic:** **MEASURED:** read-ahead readers 4→12 yielded +7%. At 13.4 tok/s that is approximately +0.94 tok/s, or a 6.5% cycle reduction (about 190→178 ms if this cycle is the throughput denominator). The 46 ms idle interval gives a loose **DERIVED** upper bound of +31.9% if fully converted to useful overlap; it is not a predicted gain.
- **Cheapest test:** set existing `SPLASH_AHEAD_READERS=12` against 4 in the existing short harness, while holding every other setting fixed; use read-service/queue and boundary-wait counters to see whether idle SSD time falls.

## 3. Remove per-block repack dispatch overhead from the exposed tail

- **Mechanism:** reduce dispatch/host scheduling overhead around the existing expert-load repack, or fuse adjacent small repack jobs where the ABI permits. Preserve the same staged bytes, slot mapping, and repack kernel result. Reads already overlap resident GPU work; the remaining candidate is the repack dispatch/tail after read completion.
- **Where:** `runtime/model/ExpertStore.cpp:4482-4489` (repack dispatch); `runtime/ops/MoE.hpp:549-557` (load job and grid); `runtime/metal/kernels/shared/gguf_repack.metal:220-237` (streamed repack kernel).
- **Why exact:** dispatch/fusion must produce the same destination planes and metadata, with unchanged arena and scratch allocation. Existing `SPLASH_EXPERT_LOAD_REPEAT` is a measurement knob only; it is not a production optimization.
- **Arithmetic:** **MEASURED input:** repack is 0.13 ms/block. Even if all of that is exposed on every 190 ms cycle, the **DERIVED** maximum is `0.13/190 = 0.068%` cycle reduction, approximately +0.009 tok/s from 13.4. Rank below read scheduling because the upper bound is small.
- **Cheapest test:** inspect existing GPU timestamps around the repack and host wait; first confirm that any of the 0.13 ms is on the token critical path. If exposed, a small dispatch-fusion prototype is the cheapest meaningful code test; there is no exact existing flag that removes this cost.

## Arena size / page-cache alternative

**GUESS (not ranked):** shrinking the arena could trade some 52% arena hits for page-cache-served misses and free resident memory for file pages, but the supplied facts do not give free RAM, the marginal hit curve versus arena size, or page-cache bytes added per arena byte removed. It can also turn a fast arena hit into a read/copy. There is therefore no defensible tok/s arithmetic showing that this exact option wins. The current page-cache result supports testing the trade only after measuring those marginal quantities; it does not yet support changing the arena.

## Pipeline / overlap readout

The existing `SPLASH_DECODE_PIPELINE` implementation forms up to 2–4 rounds (`ExpertStore.cpp:1003-1022`) and waits for each round in `pipeWait` (`:2359-2377`); the supplied measurement says pipeline rounds stayed zero with prefetch on, so it is not a present lever. The decode graph already schedules resident expert work alongside the load host step (`Qwen4ExpTarget.cpp:646-657`; `ExpertStore.cpp:4449-4473`), limiting the claim that copy/repack overlap is wholly absent. Lookahead depth >1 is excluded: recorded measurements show it loses ~1.2 tok/s per added depth and increases bytes read.
