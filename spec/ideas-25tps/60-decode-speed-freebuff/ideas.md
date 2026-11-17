# 60 T1 — decode cycle ledger and ranked speed ideas (read-only research)

Scope: splash-chat decode (tokens/s while the answer streams), about 15 tok/s today.
This file is R1 + R2 of `spec.md`. No source was edited, no build was made, no model was run.
Path citations are relative to `/Users/zayaantaha/.kaplumba/dev/wt-60-fb` (branch `agent/decode-60`, base `deaa890`);
the production env is `~/.kaplumba/bin/splash-chat:25-42` (Qwen3.8-Flash-Next IQ3_S, LRFU, packed experts,
`--expert-memory 9200M`, `--verify-rows auto`).

Evidence base: `spec/ideas-25tps/29-cycle-reconcile/evidence/reconcile.md` (runs B and D, per-cycle TSVs
`cycles-run-b.tsv` / `cycles-run-d.tsv`, `stats-run-b.txt`). It is the only complete decode-cycle accounting that
closes to the measured wall (closure −0.03 ms, MEASURED in reconcile.md §1), it was run with the production env
(same sampling, same flags), and its tg/s matches today: 15.24 engine / 15.23 client (MEASURED, reconcile.md §2)
against ~15 tok/s stated in the task. Its binary is commit `2eed4b6` of the engine; the code lines cited below are
today's `wt-60-fb` source, whose decode path is unchanged for every component in the table.

## R1 — decode cycle ledger (run B, 636 steady cycles, mean ms per cycle)

| # | component | ms/cycle | share | mechanism (path:line) | label |
|---|---|---:|---:|---|---|
| 1 | SSD expert read wait (demand) | 65.80 | 53.3% | `stage()` submits each block's demand batch and blocks in `readers->finish`: `runtime/model/ExpertStore.cpp:2092-2148`; per-piece read `runtime/model/ExpertStore.cpp:1842`; batch/finish `runtime/model/SsdReaders.cpp:193` `startScheduled`, `:316` `finish` | MEASURED (`cycles-run-b.tsv` col `rd_read_ms`; reconcile.md §1) |
| 2 | Host staging/plan work, read excluded | 10.78 | 8.7% | per-step plan build `stage()` `runtime/model/ExpertStore.cpp:1913-2090` (`addGroup` `:1714`, job tables `:1919-2084`), `completeStaged` `:1391` | MEASURED (`blk_work_ms` 76.58 − `rd_read_ms` 65.80 = 10.78, `stats-run-b.txt`; reconcile.md §1) |
| 3 | GPU kernels (command span − host window) | 41.03 | 33.2% | one verify graph over all layers, `runtime/model/QwenTarget.cpp:526-572`; MoE routed work `runtime/ops/MoE.cpp:487`; drafter in the same graph `runtime/model/Runtime.cpp:2644`, `runtime/model/DFlashDraft.cpp:248` | MEASURED (`span` 121.085 − (`pick` 1.823 + `work` 76.577 + `sig` 1.657) = 41.03, `stats-run-b.txt`) |
| 3a | — of which MoE / dense / repack | 16.7 / 15.2 / 2.6 | — | as row 3 (kernel split, not this cycle's log) | MEASURED (`spec/splash-gpu-step-diet`, per SESSION-2026-11-15-insights.md "GPU / host") |
| 3b | — of which drafter | 5.5–7.0 | — | `runtime/model/DFlashDraft.cpp:248` `addDecode` in the verify graph | MEASURED (`spec/ideas-25tps/18-ane-drafter/feasibility.md:36`) |
| 4 | GPU idle waiting on host: pickup | 1.82 | 1.5% | host-step timing `runtime/metal/MetalBackend.mm:582-635` (`pickupSeconds = step.pickup − beforeEnd`) | MEASURED (`blk_pickup_ms`, `stats-run-b.txt`) |
| 5 | GPU idle waiting on host: signal | 1.66 | 1.3% | same timing block, `signal` = next step resume | MEASURED (`blk_signal_ms`, `stats-run-b.txt`) |
| 6 | Engine gap: finalize → next submit | 2.28 | 1.8% | `Runtime.cpp:2982` `finalizeDecode` runs only after the command completed (`runtime/model/Runtime.cpp:780`); next cycle gated by `runtime/engine/Scheduler.cpp:97` `startDecodeGap` | MEASURED (TAIL `gap_ms`, `stats-run-b.txt`) |
| 7 | Finalize bookkeeping (CPU) | 0.01 | 0.0% | `finalizeDecode` accept/commit `runtime/model/Runtime.cpp:2982` | MEASURED (`finalize_ms`, `stats-run-b.txt`) |
| | **sum** | **123.38** | 99.9% | | MEASURED |
| | **measured cycle wall** | **123.41** | | mean of `finalize_end` deltas | MEASURED |

Work per cycle and per token (same run):

| quantity | value | label |
|---|---|---|
| decode cycles, steady | 636 (637 with the first) | MEASURED |
| tokens per cycle (tau) | 1.881 mean (median 2) | MEASURED (`tok`, `stats-run-b.txt`) |
| accepted drafts per cycle | 1.412 | MEASURED (`acc`) |
| verify rows per cycle | 2.164 | MEASURED (`ver`) |
| demand expert bytes per cycle | 179.12 MB | DERIVED: 114,099,139,584 B (`rd_demand_bytes`) ÷ 637 decode rows |
| aggregate demand read rate | 2.72 GB/s | DERIVED: 179.12 MB ÷ 65.80 ms |
| host steps per cycle (`blk_steps`) | 49.0 (≈ one per MoE block) | DERIVED: mean of `blk_steps` over 637 rows |
| read window per host step | 1.34 ms for ~3.66 MB | DERIVED: 65.80 ÷ 49, 179.12 ÷ 49; at the measured 4.53 GB/s that is 0.81 ms, so 0.53 ms of the step's read window is queue drain/latency (DERIVED) |
| 704 KB random read, QD4 / QD8 | 4.53 / 4.47 GB/s | MEASURED (`spec/splash-ssd-stall-rootcause/evidence/ssdsweep-20261115.txt:4-5`) |
| 2048 KB random read, QD1 / QD4 | 3.37 / 4.72 GB/s | MEASURED (same file, `:11-12`) |
| per-expert read shape | 3 pieces ≈ 704 KB (one per projection), `kLoadStepBytes` = 4 MiB, merge off by default | MEASURED code: `runtime/model/ExpertStore.cpp:1719-1746`, `runtime/model/PackedMerge.hpp:14-18`, `runtime/model/WeightImages.hpp:19` |
| tokens/s | 15.24 engine, 15.23 client | MEASURED (reconcile.md §2) |

Reading of the ledger: the cycle is read-bound, but not disk-saturated — 65.80 ms of read window moves 179.1 MB at
2.72 GB/s (DERIVED above) while the same pieces at QD4 reach 4.53 GB/s (MEASURED). The disk is idle 46% of the
cycle: 57.6 ms of 123.4 ms = the 41.03 ms GPU phase + 3.48 ms pickup/signal + 10.78 ms planning + 2.28 ms gap
(DERIVED by subtraction, all four MEASURED above). So there are two independent levers: **fewer bytes** (slot
residency) and **a fuller read queue while the host window is open**.

## R2 — ranked ideas (exact only: no quantisation change, no expert skipping, no sampling change)

### Idea 1 — fund more expert slots from the SSD state-cache staging buffer (spec 48 arm C, measured; parked)
- Mechanism: `ExpertStore::lendSlots(bytes, admit, stagingPlaces)` grows the slot arena from memory another owner
  lends (`runtime/model/ExpertStore.cpp:4740-4780`); the donor is the state tier's staging buffer allocated at
  `runtime/model/QwenState.cpp:265-268` (`qwen-state-staging`). Prod runs the SSD cache tier on and
  `SPLASH_EXPERT_SLOTS_BY_LAYER=optimal` (`~/.kaplumba/bin/splash-chat:38, 68`). With the tier off
  (`--max-cache-disk 0`) the 113.2 MB staging buffer is never allocated (MEASURED, spec 48 `implementation_notes.md`
  T0/t0b) and the slot table can hold 4296 instead of 4187 slots (MEASURED, 48 t5g).
- Why exact: slots are a cache of expert weights; the count changes which experts are resident, never which expert a
  route reads or how it is multiplied. Greedy/sampled output is unchanged; no weight changes; no expert is skipped.
  Spec 48's arm C met the coordinator's gate but its identity run was never done (48 `implementation_notes.md` T5g),
  so T2-style greedy identity would be the first check.
- Memory delta: −40 MB steady, −40 MB peak (14.36 → 14.32 GB steady; MEASURED, 48 t5g). Decode memory does not grow.
- Expected: +5.0% median tg/s (16.02 vs 15.25, non-overlapping ranges, MEASURED, 48 t5g) = 123.41 → 117.5 ms/cycle
  (DERIVED: 123.41 ÷ 1.050). Cost: drops the SSD chat-state cache across lane eviction; "parked by user ('leave
  that')" (48 `implementation_notes.md`), so it needs the user's OK. Checked: 43/45/48 — not a dead end, a known win.

### Idea 2 — retire the per-block demand-read barrier (pipelined demand reads)
- Mechanism: each block's reads are submitted as one batch and the host thread waits for **all** of them before it
  plans the next block (`runtime/model/ExpertStore.cpp:2092-2148`, `readers->finish` `runtime/model/SsdReaders.cpp:316`).
  The wait is per block, 49 host steps per cycle (DERIVED: mean `blk_steps` 49.0), each reading only ~3.66 MB
  (DERIVED: 179.1 MB ÷ 49) as about five 704 KB pieces — at most five of the eight demand readers
  (`SPLASH_SSD_READERS=8`, `splash-chat:31`) can ever have work in one step. Waiting for a block's last piece drains
  the queue to zero before the next block's reads are even built, and only then does the 10.78 ms planning work start:
  0.53 ms of dead disk time per step × 49 = 26 ms per cycle (DERIVED, per-step arithmetic in the R1 table). The machinery to wait later already exists in
  narrow form: `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` (`:1963-2000`, on in prod, `splash-chat:32`) defers the *speculative*
  tail; demand has no equivalent.
- Why exact: the same bytes are read into the same staging spans, the same experts are staged and repacked, and no
  residency decision reads a batch's completion; only the point at which the host blocks moves, and it must stay
  before the GPU repack of that block (`runtime/ops/MoE.cpp:389` adds the load to the graph). Output unchanged.
- Memory delta: 0 (same staging places, same bytes in flight at most; see places, `ExpertStore.cpp:4745`).
- Expected: DERIVED ceiling 26.4 ms/cycle — 179.1 MB at the measured 4.53 GB/s QD4 rate for 704 KB pieces is 39.5 ms
  against the measured 65.80 ms read window (or the equivalent 0.53 ms × 49 per-step arithmetic). The attribution of
  the 0.53 ms to the barrier is a GUESS; a realistic recovery is a GUESS of 6-10 ms/cycle (48-80 ms/s), i.e.
  123.41 → ~115 ms and 15.2 → ~16.3 tok/s (DERIVED at −8 ms).
- Checked against: spec 36 measured "deferred wait for in-flight spec reads 9.76 ms/cycle" and set a lever (a)
  ceiling of 8.2 ms for moving the *speculative* submit earlier; spec 39 built that
  (`SPLASH_EARLY_SPEC_SUBMIT=1`) and is still OPEN. This idea is the demand-side version of the same lever and is
  bigger; spec 57 T4's 2-layer-ahead is prefill-only, a different path. The session log claims "disk during waits
  already at its ceiling (~4.3 GB/s)" (SESSION-2026-11-15-insights.md, SSD table) which is in tension with the 2.72
  GB/s derived here — that conflict is exactly what R3/T2 should settle by tracing queue depth and disk idle per host step.

### Idea 3 — overlap the host read-plan build with the SSD window
- Mechanism: all of a step's host work happens strictly after the previous step's reads completed: `stage()` clears
  state, builds groups/pieces (`addGroup` `runtime/model/ExpertStore.cpp:1714`, `splitReadPieces` `:1741`), writes the
  job tables, then dispatches and waits (`:2092-2148`). The resulting per-cycle cost is MEASURED 10.78 ms (row 2) =
  0.22 ms per host step (DERIVED: 10.78 ÷ 49) during which no read is issued — 8.7% of the cycle with the disk idle.
  The piece list for an expert depends only on its route and staging place, not on any read completing, so it can be
  built for block L+1 while L's batch is in flight.
- Why exact: identical reads into identical spans, identical staging/job tables; only the order of host computations
  and their overlap with an already-issued batch changes. No arithmetic, weight, route or sampling change.
- Memory delta: 0 (the same piece/group vectors, built one step earlier; no new buffer).
- Expected: DERIVED ceiling 10.78 ms/cycle (8.7%); the part that must wait for completion (`completeStaged` `:1391`,
  job slots) is a GUESS to be a third of it, so a GUESS of 3-5 ms/cycle → 123.41 → ~119 ms, 15.2 → 15.75 tok/s
  (DERIVED at −4 ms, +3.2%).
- Checked: no spec has tried it; spec 36/39 moved *read submission* order, not the host plan build; spec 48's T0
  showed the staging layout is fixed.

### Idea 4 — move the finalize→submit gap off the critical path
- Mechanism: `finalizeDecode` (accept, commit, bookkeeping) runs only once the cycle's command completed
  (`runtime/model/Runtime.cpp:780`, `:2982`), and the next cycle's encode starts after it; the next decode gap is
  opened by `runtime/engine/Scheduler.cpp:97`. The accept/commit bookkeeping can run while the next cycle's first
  host step builds its read plan, which needs only the accepted prefix.
- Why exact: pure host bookkeeping ordering; no kernel, weight, route or sampling change.
- Memory delta: 0.
- Expected: 2.28 ms/cycle (MEASURED, row 6) = 1.85% → 123.41 → 121.1 ms, 15.2 → 15.5 tok/s (DERIVED).
- Checked: not in 29's list of tried items (29 deliberately left the inter-cycle gap as "TAIL gap_ms", "Not fixed in
  this spec", 29 `implementation_notes.md`); no spec attempted it.

### Idea 5 — keep the GPU fed across host steps (remove pickup+signal idle)
- Mechanism: a decode cycle has 49 host steps (DERIVED: mean `blk_steps` 49.0), each (re)submitting a command segment
  (`graph.hostDeferred(...)` / `graph.resume()`, `runtime/model/ExpertStore.cpp:4046-4085`); each segment costs GPU
  idle pickup 1.82 ms and signal 1.66 ms per cycle (MEASURED rows 4-5; timing `runtime/metal/MetalBackend.mm:582-635`).
  Handing the GPU the next segment's command buffer before it finishes the current one removes that idle.
- Why exact: same kernels, same order, same buffers; only when the command buffer is enqueued changes.
- Memory delta: one extra in-flight command buffer per step — GUESS a few MB; must be measured, and the idea is only
  admissible if footprint does not grow (FREEBUFF-RULES: no memory increase).
- Expected: 3.48 ms/cycle (MEASURED 1.82 + 1.66) = 2.8% → 119.9 ms, 15.7 tok/s (DERIVED).
- Checked: SPIN was added in 29 and the "spin exceeds the host window" anomaly is still open (reconcile.md §4), so the
  spin numbers must be re-read before trusting this row; no spec has tried re-plumbing the host-step segmentation.

Stack-up: ideas 1-3 all shrink the same read-dominated window, so they are **not** additive; 4 and 5 are separate
hand-off costs. Taking 1 (−5.9 ms) + 3 (−4 ms) + 2's conservative half (−8 ms) + 4 (−2.3 ms) + 5 (−3.5 ms) = −23.7 ms
(DERIVED, sum of the per-idea DERIVED/GUESS rows) gives 123.41 → ~99.7 ms and 15.2 → ~18.8 tok/s, +24% over today.

## Considered and rejected (past dead ends, cited)

| idea | why rejected | where |
|---|---|---|
| more verify rows (fixed3 / `all`) | cycle +19% for tau +6% (fixed3); `all` 237 ms vs 112 ms cycle, 9.02 vs 14.63 tok/s | spec 32 V1, spec 30, spec 48 arm D (−6.8%) |
| cap routed experts (k=4, rank tail) | skips experts → not exact | SESSION insights, agy S3 |
| packed merge of an expert's 3 pieces into 1 read | −27% tg/s (10.63 vs 14.57), +7% MB/token | `spec/splash-sampled-tgs/evidence/merge-spec-ab.md` |
| raise SSD read concurrency / prefetch limit | `AHEAD_READERS=8` −4.6%, `PREFETCH_LIMIT 14` +2.0%, spec-read depth +0.3-0.5%: all noise | SESSION insights, SSD table |
| logistic / confidence-ordered prefetch | precision .63→.73 but tg/s flat (−3…+1%) | spec 38 |
| smarter eviction (EWMA, TinyLFU, co-activation, hazard) | sim gains +0.4-0.5 pt at best; sim→live transfer failed once | SESSION insights, spec 37 |
| ANE drafter split | drafter 5.5-7.0 ms → ≥9.0 ms with two device syncs | spec 18 feasibility.md:34-36 |
| direct arena reads (skip the GPU repack, 2.6 ms) | impossible: IQ3_S expert bytes are bit-transformed and tile-ordered by the repack, so a raw read into the slot is wrong | spec 31 T1 |
| residency-biased drafter / token-table prefetch bias | hard bound: ≤8.8% of draft-row misses removable (3 layers), ≤6.5% of bytes, realistically ~2% → under the +3% bar | spec 44 T1 (`evidence/ub_layers.py`), 32 V2 |
| 2-layer-ahead expert prefetch | prefill path only; identity fine, speed effect unknown | spec 57 T4 |
| more slots via prefill scratch / idle buffers | those are peak-only or already needed | spec 48 T0 |

## R3 pointer (T2 done, see "T2 result" below)
The top idea to instrument is **Idea 1** (the only MEASURED win, +5.0%, blocked on the user's OK and with identity
outstanding) or, if the user will not drop the state cache, **Idea 2** (largest DERIVED number, 26.4 ms ceiling). For Idea 2 the measurement is one traced
decode run via gpujob with per-host-step `SsdReaders` timing split into queue vs service nanoseconds plus disk-idle
gaps, which decides whether the 2.72 → 4.53 GB/s gap is real.

## Limitations
- All cycle numbers come from run B of spec 29 (engine `2eed4b6`, 58-token prompt, 1200 tokens, nothink sampling);
  today's binary may differ in the hand-off rows (6, 4, 5) but not in the read path.
- `rd_read_ms` is per-piece elapsed time; if it includes queue time, the derived 2.72 GB/s understates the disk's
  service rate. That is the one assumption Idea 2 rests on, and the reason it is ranked below a measured win.
- Row 3 is an inference (span − host window), flagged in reconcile.md §4; the spin anomaly was never resolved.

## T2 result (keeper-verified; one traced ON run, build-60 with SPLASH_DECODE_SSD_TRACE=1, default OFF)

Question: is the disk idle inside the demand read window (Idea 2's premise)?

```text
per decode cycle (median 127.7 ms):
  read window  [##########################################-----------]  80.5 ms
               disk busy  74.9 ms  = 92% of the window (MEASURED union of read intervals)
  host/GPU     ~47 ms outside the window (not traced)
```

| quantity | value | label |
|---|---|---:|
| steady cycles traced | 135 of 146 (320 new tokens, prompt 210) | MEASURED (`evidence/t2/t2_summary.json`) |
| median cycle | 127.7 ms (18.5 tok/s per-cycle, server 14.9 tok/s, client 15.1) | MEASURED |
| read window per cycle | 80.5 ms | MEASURED (`window_ms`) |
| disk busy inside window | 74.9 ms = 92% | MEASURED (`busy_ms`, `busy_frac`) |
| idle inside window | 80.5 − 74.9 = 5.5 ms per cycle (~0.12 ms per host step, 45 steps) | DERIVED |
| bytes per cycle | 239 MB | MEASURED (`bytes`) |
| service rate while busy | 2.96 GB/s | MEASURED (`gbs_busy`) |
| window rate (bytes ÷ window) | 2.72 GB/s | MEASURED (`gbs_window`) |
| queue delay per piece | mean 0.68 ms, max 4.0 ms; max in flight 4 | MEASURED (`queue_mean_ms`, `queue_max_ms`, `qdepth_max`) |
| queued pieces, max | 80 | MEASURED (`queued_max`) |
| OFF arm (earlier build, same prompt) | server 14.7 / 15.2 tok/s; client 14.96 / 15.39 | MEASURED (`evidence/t2/t2_run.log` run; gpujob `1794921639241-99536-fb60`) |

Reading:
- **Idea 2 is much smaller than ranked.** The disk is busy 92% of the window, so the per-step barrier leaves only
  ~5.5 ms per cycle idle (DERIVED), not the 26.4 ms ceiling in Idea 2. Realistic recovery drops from 6-10 ms to
  ~2-4 ms/cycle (GUESS). Re-rank it below Idea 4 and Idea 5.
- **The real question is the service rate.** While busy, the disk delivers 2.96 GB/s with at most 4 reads in flight
  (`qdepth_max` 4), against 4.53 GB/s for 704 KB at QD4 in `spec/splash-ssd-stall-rootcause/evidence/ssdsweep-20261115.txt:4`.
  That 35% gap is a candidate lever (fewer, larger, or better-aligned reads; deeper in-flight queue), not yet tested.
  Spec 48 notes that AHEAD_READERS=8 was −4.6% (noise), so the deeper queue must be tried as demand-side only.
- Caveats: one run, 320 tokens, different prompt from spec 29 run B (bytes/cycle 239 MB vs 179 MB), so the cycle
  numbers do not transfer to the ledger above. `busy_ms` is the union of task intervals, so it is a lower bound on
  time the drive was reading. The trace adds host work (not measured); OFF vs ON tok/s is within noise (one run each).

## T3 result (read-throughput gap: 2.96 vs 4.53 GB/s)

Question: in decode the demand path moves 2.96 GB/s while busy, but the sweep shows 4.53 GB/s for 704 KB random
reads at QD4. Does the gap have a fix? **No: the drive is shared with read-ahead, not idle or badly fed. No code
fix was written; the stop condition "step 1 shows no fix worth measuring" applies.**

### Step 1, candidate causes (code, no build)

| # | candidate | evidence | label / verdict |
|---|---|---|---|
| 1 | cache-mode difference (F_NOCACHE / F_RDAHEAD) | engine opens weights with `F_NOCACHE` when `SPLASH_WEIGHT_NOCACHE` ≠ 0 (`runtime/model/WeightSource.cpp:78-91`) and production sets it to 1 (`~/.kaplumba/bin/splash-chat:26`); `F_RDAHEAD` stays 0, as the sweep sets it | MEASURED (code + env): ruled out, same method |
| 2 | packed experts file is fragmented/slow | the sweep binary on the **production** file: 704 KB QD4 **4.49 GB/s**, QD8 4.50, QD2 3.72, QD1 2.36, 2000 KB QD4 4.73 (gpujob `1794924485364-35659-fb60`, `evidence/t3/sweep_output.txt`) | MEASURED: ruled out |
| 3 | read size (~600-900 KB per piece, 3 pieces per expert, no merge) | trace: 41,313 tasks / 6.18 MB per step → 600 KB mean (`evidence/t2/on/server.log`) | MEASURED; 704 KB at QD4 is already 4.49, so size is not the handicap |
| 4 | file/memory alignment forcing the buffer-cache path | pieces are page-aligned by construction (`runtime/model/ExpertStore.cpp:296-301`, `Places` widen to `kPageBytes` 16 KiB) | MEASURED (code): ruled out |
| 5 | too few reads in flight: demand may hold `readers()` = 8 (`ExpertStore.cpp:2095`) but a read-ahead batch may hold `SPLASH_AHEAD_READERS` = 4 of the same 8 threads (`ExpertStore.cpp:2958`, taken from `~/.kaplumba/bin/splash-chat:31`) plus one caller-assist worker (`runtime/model/SsdReaders.cpp:648-650`) | production env has 8 readers and 4 ahead readers | MEASURED (code + env): **the cause** |
| 6 | issue gap / wakeup latency per host step | first byte 0.005-0.03 ms after submit, queue delay mean 0.68 ms per piece, disk busy 92% of the window | MEASURED (trace): ruled out |
| 7 | per-piece service is slower than the sweep at the same depth | 1.0 ms per 600 KB task = 0.6 GB/s per read, which is the sweep's QD8 rate per read (4.50 ÷ 8) | DERIVED: the drive behaves as if ~8 requests are queued, i.e. demand + read-ahead |

### Step 2, the one traced run: read-ahead competes for the same readers

Same prompt, 320 tokens, trace ON, one env change (gpujob `1794925019769-40591-fb60`, log `evidence/t3/ahead2_run.log`):

| quantity | baseline (`AHEAD_READERS` 4, gpujob `1794923533525-27435-fb60`) | `AHEAD_READERS`=2 | label |
|---|---:|---:|---|
| demand service rate while busy (`gbs_busy`) | 2.96 GB/s | 3.30 GB/s (+11%) | MEASURED (trace) |
| demand busy fraction of the window | 0.92 | 0.94 | MEASURED |
| demand bytes per cycle | 239.0 MB | 286.9 MB (+20%) | MEASURED |
| read window per cycle | 80.5 ms | 85.6 ms | MEASURED |
| max in-flight scheduled tasks at submit | 4 | 2 | MEASURED (`qdepth_max`) |
| server tok/s | 14.90 | 14.30 | MEASURED (`Done` line) |
| client tok/s | 15.13 | 14.49 | MEASURED (SSE) |
| cycles / steady cycles | 146 / 135 | 143 / 128 | MEASURED |

Reading: giving demand a larger share of the drive does raise its own rate (+11%, MEASURED) but it must then read
20% more bytes per cycle, because the read-ahead it displaced was feeding the next blocks (MEASURED above, and
consistent with spec 36's spec-depth caps being noise). Net effect is slightly negative, 14.90 → 14.30 tok/s.
DERIVED: demand's 2.96 GB/s is a *share* of a drive already near its 4.49-4.73 GB/s ceiling, so the "35% gap" is
not recoverable by scheduling; only fewer total bytes (slot residency, Idea 1) or less speculative waste (specs
36/38, dead) would move it.

### Step 3, the two fixes I did not build (and why)

- **A. Strict demand-first priority** (no background task starts while a demand piece is queued,
  `runtime/model/SsdReaders.cpp:584-600`): the `AHEAD_READERS`=2 run is the same experiment in aggregate — demand's
  rate rises, demand's bytes rise more, tok/s falls. MEASURED.
- **B. Reserve N readers for demand** (`runtime/model/SsdReaders.cpp:648-650`): the same arithmetic as A; and step 1
  row 6 shows there is no queueing left to remove (0.03 ms dispatch, 0.68 ms per piece including service).
  Spec 36 measured exactly this family as noise (+0.3/+0.5%).

### Caveats
- One run per arm; run-to-run spread on this stack is ±0.2-0.4 tok/s (spec 30/48 notes), so the tok/s difference is
  at the noise edge, but the byte increase is a mechanism-level effect, not noise.
- Trace "qdepth" is the in-flight scheduled count sampled at submit (it excludes the submitting batch's own tasks),
  so it is a lower bound on true depth; the T2 section's "max in flight 4" should be read that way.
- No code was changed for T3, so there is no build, no ABAB and no identity run; `git status` in wt-60-fb shows only
  the untracked task files.

## T4 result (SSD state-cache tier off + freed staging to slots; keeper-verified)

Arm A = production env (`SPLASH_EXPERT_SLOTS_BY_LAYER=optimal`, cache tier auto). Arm C = tableC58 slot list, `--max-cache-disk 0`. Same build-60 binary. Gpujobs: ident `1794926004701-48447-fb60`; ABAB x5 `1794926285940-50545-fb60` (all five pairs in that one log). Raw: `evidence/t4/`.

| gate | result | label |
|---|---|---|
| 1. greedy identity x3, A vs C | 3 of 3 identical (`evidence/t4/ident/ident_summary.json`) | MEASURED |
| 2. sampled tok/s, ABAB x5, C above A's range | **FAIL**. Server tg/s A median 14.20 [13.50-14.70], C 14.00 [13.10-14.80], C/A 0.986. Client A 14.74 [13.89-15.23], C 14.40 [13.76-15.43], C/A 0.977. Ranges overlap. Spec 48's +5% (16.02 vs 15.25) did not reproduce on this box. | MEASURED |
| 3. footprint not higher | **PASS**. Steady A 14.557 GB, C 14.519 GB (−38 MB). Peak A 15.083 GB, C 15.061 GB (−22 MB). | MEASURED (`fp_steady`, `fp_peak`) |
| 4a. same-chat turn-2 TTFT not slower | **PASS**. A median 3144 ms [3079-3155], C 3112 ms [3052-3212]. | MEASURED |
| 4b. cross-chat TTFT (accepted cost) | +11%: A 6091 ms [6035-6192], C 6790 ms [6649-6842]. This is the re-prefill the user accepted. | MEASURED |

Verdict: gates 1, 3, 4a pass; gate 2 (the speed gain that justified the trade) fails. Keeper does NOT recommend the
splash-chat change. Cost paid (cross-chat +11% TTFT, returning to an older chat) buys about 38 MB and no measurable tok/s.
Box state note: A's server tok/s here (14.2) is about 7% below the spec 48 measurement (15.25), so the box was
slower across the board; the C/A ratio is the comparison, and it is ~1.0 to 0.98.

Exact change if the user still wants the memory-only trade (NOT applied; coordinator decision):
- SPLASH_EXPERT_SLOTS_BY_LAYER = `148,146,136,88,90,106,130,116,102,70,100,80,146,112,76,58,58,64,110,96,86,114,122,60,80,58,94,64,114,80,70,58,66,78,112,60,90,96,128,58,58,62,96,68,70,64,84,74` (evidence/tableC58.txt)
- start_server args: add `"--max-cache-disk", "0"`
