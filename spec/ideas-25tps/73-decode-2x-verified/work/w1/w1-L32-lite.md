# w1-L32-lite — SSD parallelism model, literature stance

Read-only. No model, no build, no files written except this report. Literature named from knowledge (no web, per stance); all numeric claims cite `path:line` or are labelled DERIVED/GUESS.

## What the literature actually says about "why 4.4 when the ceiling is 6.7"

The 4.4 number is stale (pre-flag); the shipped config runs 5.77 GB/s logical = 86% of the 6.69 fresh-disk rand2m ceiling (`FACTS.md:16,86`). Physical rate ~4.0 GB/s (DERIVED: 650.76 GB × 0.699 / 112.7 s, `FACTS.md:13,16`). The device is ~91.7% busy with max queue depth 4 inside the @15 GB read window (`w0-F7-c.md:24`), and 8→16 threads buys only 6.47→6.70 GB/s (`FACTS.md:86`). In the offloaded-inference literature the gap between an achieved rate and the device ceiling is never attributed to "not enough reader threads" — it is attributed to four things, each of which is already covered or forbidden here:

| paper / engine | method (from knowledge) | exact? | status here |
|---|---|---|---|
| **LLM in a Flash** (Apple, arXiv:2312.11514, 2023) | row-column bundling + **windowing** (over-fetch consecutive FC rows so reads become large/sequential); **cooperative paging** (persistent kernel stages next window into a DRAM buffer while compute consumes current) | yes — layout + I/O scheduling only | windowing = L30 co-activation; cooperative paging = overlap (h, L17/18/20). The **over-fetch half is harmful here** (Idea 1). |
| **FlexGen** (SOSP 2023) | zig-zag tier schedule (GPU/CPU/NVMe) to keep all levels busy; block-pipelined I/O | yes — scheduling only | batch-throughput oriented (single-user chat is a non-goal, spec §28); the overlap idea is already in the frame. |
| **PowerInfer / PowerInfer-2** (SOSP 2023/2024) | hot-neuron residency; cold neurons loaded in contiguous clusters; DMA-based tiered loading | yes — layout/placement only | cluster layout = L30; resident hot set = cache family. |
| **ZeRO-Infinity** (SC 2021) | bandwidth-centric partitioning; contiguous per-tensor NVMe ranges; multi-threaded sequential reads | yes | the packed `experts.bin` + shipped defrag is exactly this (`w0-F8e-c.md:109`). |
| **MoE-Lightning / Fiddler / MoE-Infinity / ExpertFlow / DAOP / Klotski / ProMoE** (2023-2024) | expert prediction + prefetch, iFIFO / locality buffers, pipelined overlap | exact only if prefetch is a pure hint (fallback on demand) | prediction/prefetch family dead (`FACTS.md:114`, D30 `FACTS.md:26`); iFIFO is a replacement policy, also dead (`FACTS.md:115`). |
| systems literature: io_uring SQPOLL, registered buffers, SPDK | raise queue depth without a thread per request; kernel bypass | yes — transport only | QD4 already saturates; registered pages must be pinned → forbidden (`WORKER-RULES.md:5`). See Idea 3. |

Convergence: literature's four levers are (a) big sequential reads — shipped, (b) overlap I/O with compute — the `h` lens, (c) prefetch — dead, (d) pinned-buffer async I/O — forbidden and pointless. The 6.69 ceiling is a device property (`FACTS.md:86`); rate alone tops out at 15.3 tok/s (`FACTS.md:139`). **No new SSD-parallelism mechanism survives from the literature.** The only literature-derived contribution worth banking is a guard against importing the over-fetch variant of windowing.

---

### IDEA 1 — Bar byte-increasing "windowing / over-fetch" (LLM in a Flash, PowerInfer) from L30/L32
- lens / stance: L32 / literature — translate the Apple/PowerInfer lesson and exclude the harmful half.
- mechanism: No engine change. A planning rule for R5/R6: any SSD-layout or read-bundling idea that raises bytes/token (reads rows/experts that are not used, even if it raises effective GB/s) is barred at 10.7 GB. The papers bundle contiguous FC rows/neurons into windows or clusters and read the whole window, trading extra bytes for fewer, larger sequential reads; that trade is only profitable when flash bandwidth, not bytes, is the scarce resource. Here bytes are the scarce resource: the byte budget for 24.4 is ≤185 MB/token, a ÷2.56 cut from 472.6 (`FACTS.md:33`). Byte-neutral co-activation (same union, better placement, `spec.md:21`) stays allowed; over-fetch does not.
- exact because: a planning constraint only; no code touches routing, quantisation, expert math, verify rows or sampler. (The papers' own methods are exact too — they change only layout/scheduling — but exactness is not the problem; bytes are.)
- memory delta: 0 MB (no structure change). It also protects the ≤10.7 GB rule indirectly: over-fetch would raise staging traffic, not steady footprint.
- gain arithmetic: DERIVED from the BASE-effective relation `14.76 + 0.142·MB/token` (`FACTS.md:20-24,33`). Today: 14.76 + 0.142×472.6 = 81.9 ms/token → 12.21 tok/s. Hypothetical +10% over-fetch (520 MB/token): 14.76 + 73.8 = 88.6 ms → 11.29 tok/s. At the 185 MB/token target: 41.0 ms → 24.4 tok/s. So a 10% byte increase costs ≈0.9 tok/s and moves directly away from the target; no GB/s gain credited by the frame can compensate, since the frame charges every byte at R (`FACTS.md:131-133`).
- dead-list check: closest = R08 hot-core-layout PARTIAL (microbench gate never run, `README.md:12`) and the byte-neutral co-activation idea (`work/w1/w1-L32-inte.md:37-45`; allowed by `spec.md:21`). Changed condition: none — this is a guard, not a revival; the over-fetch form has never been tested here and is excluded by the measured byte budget (`FACTS.md:33`), not by a新技术 kill.
- cheapest offline test: on `69…/t3/oracle/routes.jsonl` (`FACTS.md:101`), for each cycle×layer take the union of expert slots over active verify rows; compute `rows_read / rows_used` for a windowed layout (window = adjacent slots in physical order). If the ratio >1.05, compute ΔMB/token and feed it to `model/speed_model.py`. Sabotage: set window = 1 (byte-neutral) and confirm the over-fetch delta vanishes. KILL the layout idea if ΔMB/token > 0; no model load.
- confidence: **high** — bytes are the binding constraint by `FACTS.md:33`, and the frame charges them linearly.

### IDEA 2 — Credit literature "cooperative paging / zig-zag" as the overlap lever `h`, never as L32 parallelism
- lens / stance: L32 / literature — cross-map Apple's cooperative paging, FlexGen zig-zag and MoE-Lightning's pipeline to the existing frame.
- mechanism: No engine change. When R6/R7 books a stage that overlaps the fixed GPU/host work with SSD reads (per-arrival expert compute, cross-layer start, command-buffer sync audit — L18/L20/L22), list its literature provenance and credit it **only** under `h`, not as a new SSD-rate gain. Note for implementers: literature cooperative paging uses a *persistent GPU kernel* polling a shared DRAM staging buffer, so realising `h` here is a kernel/scheduling change, not a free re-order — `h` is explicitly "NOT calibrated" (`FACTS.md:136`).
- exact because: same expert bytes, same matvec, same fixed combine order, same sampler; only execution timing changes.
- memory delta: 0 MB (same buffers).
- gain arithmetic: all DERIVED from `FACTS.md:136-145`: `h=1` alone 14.7 tok/s (+2.5); `R=6.69` alone 15.3 (+3.1); both 20.3 (+8.1, +2.5 superadditive); triple with −12.4% unused-prefetch bytes 23.1 (`FACTS.md:13,142`) — still 1.3 short of 24.4. Thus the literature overlap method cannot be a 2x driver either.
- dead-list check: closest = "retire per-block demand-read barrier" KILL (`w0-F8b-a.md:36`: disk 92% busy, 5.5 ms idle @15 GB) and "early next-layer submit −0.5%" / reader-count KILL (`w0-F8a-a.md:102`, `w0-F8c-b.md:28`). Changed condition: those filled *SSD idle* with more reads; this overlaps the *fixed GPU work* with already-saturated reads (o ≈ 0 at 10.7 GB, `FACTS.md:133`) — a different resource pair, already claimed by `work/w1/w1-L32-inte.md:27-35`. I add only the literature provenance and the double-credit warning.
- cheapest offline test: run `model/frame.py` with h=0 and h=1 at R=6.69; sabotage by forcing serial ordering and confirm the +2.5 term disappears. No model load.
- confidence: **high** on arithmetic / cross-map; the realisability of `h` remains uncalibrated (`FACTS.md:136`).

### IDEA 3 — io_uring polled I/O with registered buffers: exact, but blocked and near-worthless (report, do not propose)
- lens / stance: L32 / literature — the one transport-level parallelism technique not yet named in this spec's dead list.
- mechanism: Replace the 8-demand + 6-ahead `pread`/`preadv` reader pool (`FACTS.md:10`, `w0-F8e-c.md:112`) with io_uring SQPOLL + fixed/registered buffers to raise effective queue depth without a thread per request. Would only matter if queue depth were the limiter.
- exact because: I/O transport only — same bytes, same offsets, same order, same repack, same sampler.
- memory delta: blocked — registered buffers require pinned/wired pages; pinning the existing staging buffer still violates the no-mlock / no-file-backed-Metal-buffer rule (`WORKER-RULES.md:5`, `FACTS.md:31`, `w0-F8c-b.md:24`). Cannot be made legal under the standing rules.
- gain arithmetic: upper bound GUESS from the only parallelism sweep available: 8→16 threads 6.47→6.70 GB/s = +3.6% (`FACTS.md:86`). Taking R 4.84→5.01: 678.9/5.01 = 135.5 ms + 32.73 = 168.2 ms/cycle → 12.22 vs 11.9 tok/s (DERIVED), i.e. ≈+0.3 tok/s, inside the ±0.2–1.0 cross-run spread (`FACTS.md:12`). Device is already ~91.7% busy at QD4 (`w0-F7-c.md:24`).
- dead-list check: closest = `aio_read`, QD>4, fd-per-thread, alignment, mmap all KILL (`w0-F8e-c.md:102-104`), reader counts 4/8/16 KILL (`w0-F8e-c.md:112`, `w0-F8c-b.md:28`). Changed condition: none — this is a new *transport*, but the resource it would relieve is measurably not saturated, so it inherits the kills.
- cheapest offline test: re-parse the saved @15 GB `t2_summary.json` depth stats (`w0-F7-c.md:24`); p50/max queue depth already 4 / 4. KILL if depth ≥4 for >90% of the read window, which the cited summary already shows. No model load.
- confidence: **low** (legally blocked and bounded near zero) — included for literature completeness, not as a candidate stage.

## Bottom line for the coordinator
Literature adds **one** real guard (Idea 1) and confirms the other four L32 stances: parallelism, queue depth, read size, pinning and layout are all saturated, dead or forbidden. Book L32 at cap **+3.1 tok/s (R=6.69)** plus whatever the overlap lens independently proves for `h`; do not fund an SSD-parallelism stage.
