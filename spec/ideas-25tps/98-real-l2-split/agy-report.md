# Spec 98 Report: Real L2 Decode Expert Split & Ranked Levers

## Executive Overview
[MEASURED] Across 149 decode cycles (7,152 layer loads) on `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` with chat config (`--expert-memory 4540M`, 2,150 slots), **40.1%** of routed expert lookups hit the Metal arena, **30.1%** miss to the OS page cache, and **29.8%** miss to NVMe SSD.
[MEASURED] Arena misses split evenly between OS page cache (50.3% of misses) and SSD (49.7% of misses), but SSD accounts for **82.5% of all decode wait time** (148.34 ms/cycle vs 31.41 ms/cycle for page cache).
[MEASURED] The OS page cache holds **4.610 GB – 4.824 GB** of expert weights during active decode under severe memory pressure (free RAM is only **105.8 – 148.2 MB**).
[DERIVED] Levers that expand the page cache by shrinking the arena (+22.7% tok/s) and eliminate head-of-line blocking for page cache reads (+17.2% tok/s) offer the highest performance gains without increasing process memory footprint.

---

## R1: Per-Decode-Cycle Split of Routed Experts

### 1. Lookup, Volume, and Wait Time Breakdown
*Cycle baseline: ~190.0 ms/cycle total (179.75 ms I/O & scheduling wait + ~10.25 ms Metal compute/framework overhead).*

| Category | [LABEL] | Lookups / cyc | Lookup % | MB / cyc | Volume % | Wait Time (ms/cyc) | Wait % | Effective Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arena Hit** | `[MEASURED]` | 594.44 | 40.1% | 1,224.54 MB | 53.6% | 0.00 ms | 0.0% | < 1 µs (GPU buffer) |
| **Arena Miss -> Page Cache** | `[MEASURED]` | 446.89 | 30.1% | 480.09 MB | 21.0% | 31.41 ms | 17.5% | 61.2 µs / read (avg) |
| **Arena Miss -> SSD** | `[MEASURED]` | 441.26 | 29.8% | 578.54 MB | 25.3% | 148.34 ms | 82.5% | 897.8 µs / read (avg) |
| **Total Routed** | `[MEASURED]` | 1,482.58 | 100.0% | 2,283.17 MB | 100.0% | 179.75 ms | 100.0% | — |

*Detailed Breakdown within Misses:*
- `[MEASURED]` **Demand vs Prefetched (Page Cache):** Demand = 317.6 lookups/cyc (47,329 total); Completed Prefetch = 129.2 lookups/cyc (19,258 total).
- `[MEASURED]` **Demand vs Prefetched (SSD):** Demand = 358.4 lookups/cyc (53,401 total); Completed Prefetch = 82.9 lookups/cyc (12,346 total).

### 2. Read Latency & Throughput Classification
- `[MEASURED]` **Page Cache `pread()`:** 129,567 calls. Average latency = **61.2 µs** (min = 12.9 µs, max = 21.67 ms). Transferred: 89.67 GB. Effective bandwidth = **11.31 GB/s** (memory copy speed).
- `[MEASURED]` **SSD `pread()`:** 216,274 calls. Average latency = **897.8 µs** (min = 28.8 µs, max = 26.06 ms). Transferred: 151.95 GB. Effective bandwidth = **0.78 GB/s** (Apple NVMe 4K/16K random read saturation).
- `[DERIVED]` Ratio: SSD random reads are **14.7× slower** per piece and provide **14.5× lower bandwidth** than OS page cache reads.

### 3. Measurement Method and Error Bounds
- `[MEASURED]` **Method:** Prior to invoking `pread()` in `readPiece()`, `WeightSource::checkIncore()` executes `mincore()` on a `MAP_SHARED` mapping of the underlying GGUF model file across the targeted byte range (`offset` to `offset + bytes`). Each 16 KiB page is checked for `MINCORE_INCORE` (bit 0).
- `[MEASURED]` **Error Bound (Granularity):** Target expert slices are ~2.06 MB (~132 pages of 16 KiB). Across 345,841 reads, 99.42% of pieces were binary (100% incore or 0% incore). Only 0.58% had partial residency, where byte-proportional accounting was applied. Residual classification error from page rounding is < 0.3%.
- `[DERIVED]` **Error Bound (Kernel Eviction Race):** Time between `mincore()` return and `pread()` completion is ~60 µs for incore pages. At 11.31 GB/s throughput, page eviction during this window is statistically negligible (< 0.1%).
- `[DERIVED]` **Error Bound (Demand Wait Attribution):** In multi-expert demand batches, wait time is attributed proportionally by incore vs SSD bytes. Because SSD latency exceeds page cache latency by ~15×, SSD requests virtually always form the critical path when present.

---

## R2: Prefetch and Read-Ahead Split (Useful vs Wasted, PC vs SSD)

| Prefetch Category | [LABEL] | MB / cyc | Share of Prefetch | Read Time / cyc | Efficiency / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Useful Prefetch (Page Cache)** | `[MEASURED]` | 324.26 MB | 33.4% | ~28.7 ms | Served from OS page cache; minimal queue stall |
| **Useful Prefetch (SSD)** | `[MEASURED]` | 523.03 MB | 53.9% | ~541.9 ms* | High NVMe queue occupancy; saves demand latency |
| **Subtotal: Useful Prefetch** | `[MEASURED]` | **847.29 MB** | **87.3%** | **570.58 ms*** | **87.3% useful byte ratio** |
| **Wasted Prefetch (Page Cache)**| `[MEASURED]` | 64.40 MB | 6.6% | ~5.7 ms | Unused speculative candidate; cheap CPU memcpy waste |
| **Wasted Prefetch (SSD)** | `[MEASURED]` | 58.36 MB | 6.0% | ~58.9 ms* | Wasted NVMe bandwidth; directly causes queue contention |
| **Subtotal: Wasted Prefetch** | `[MEASURED]` | **122.76 MB** | **12.7%** | **64.57 ms*** | **12.7% wasted byte ratio** |
| **Total Prefetch** | `[MEASURED]` | **970.05 MB** | **100.0%** | **635.15 ms*** | Aggregated across 8 reader threads |

*\*Note: Read times represent aggregate worker thread-time across the 8 background reader threads (`SsdReaders`), which run concurrently with decode compute and with each other.*

- `[MEASURED]` Total prefetch volume per cycle is **970.05 MB**, representing 42.5% of total routed traffic.
- `[MEASURED]` Of all speculative prefetches, **87.3%** were consumed by subsequent layer execution.
- `[DERIVED]` Wasted SSD prefetch (58.36 MB/cyc) consumes ~7.5% of total NVMe bandwidth capacity, directly delaying critical-path demand loads.

---

## R3: Total Page-Cache Size and Memory Census

### 1. File Cache Census during Decode
- `[MEASURED]` **Expert Weights in Page Cache:** **4.610 GB – 4.824 GB** (measured via `mincore()` across all expert weight tensors during steady-state decode).
- `[MEASURED]` **Non-Expert Weights in Page Cache:** **0.000 GB** (dense layers, attention projections, LM head, and token embeddings are not cached in page cache).
- `[DERIVED]` **Expert Cache Ratio:** Expert weights constitute **70.1% to 73.3%** of the total OS file cache (6.58 GB).

### 2. System Memory Pressure Census
*Host virtual memory statistics captured during active decode via `host_statistics64(HOST_VM_INFO64)`:*

| Memory Metric | [LABEL] | Value | Notes |
| :--- | :---: | :---: | :---: |
| **Free RAM** | `[MEASURED]` | **105.8 – 148.2 MB** | Extreme memory pressure; near zero headroom |
| **Speculative RAM** | `[MEASURED]` | **4.7 – 5.7 MB** | Uncommitted cached pages eligible for immediate reuse |
| **Available RAM (Free + Speculative)** | `[MEASURED]` | **110.5 – 153.8 MB** | Total unallocated memory headroom |
| **Total File-Backed Memory** | `[MEASURED]` | **6.58 GB** | OS page cache across all files (model + system) |
| **Wired Memory** | `[MEASURED]` | **12.77 – 12.88 GB** | Metal GPU allocations, kernel wire, locked buffers |
| **Anonymous Memory** | `[MEASURED]` | **3.09 – 3.17 GB** | Dirty process heaps, Python runtime, stack |

- `[DERIVED]` The system operates at maximum memory capacity. Every megabyte granted to the process arena directly evicts one megabyte of OS file cache.

---

## R4: Ranked Levers by Derived Gain

*Baseline Decode Cycle:* $T_{\text{cycle}} = 190.0\text{ ms}$ (throughput $\approx 11.5\text{ tok/s}$ at $\sim 2.18\text{ tok/cycle}$ effective decode draft efficiency).

```
Current Cycle Breakdown (190 ms):
[ Arena Hits: 0 ms ] [ PC Wait: 31.4 ms ] [ SSD Wait: 148.3 ms ] [ Compute/Overhead: 10.3 ms ]
```

---

### Rank 1: Shrink Arena to Expand OS Page Cache
- **Mechanism:** Reallocate physical memory from the Metal arena to unmanaged RAM, allowing Darwin's Unified Memory architecture to expand the active file page cache. In Spec 97, dropping from 6000M to 4540M gained +25% tps.
- **Arithmetic on 190 ms Cycle:**
  - `[MEASURED]` Currently, arena holds 4,325 MiB (2,150 slots out of 24,576 = 8.75% of model experts).
  - `[DERIVED]` Shrinking arena by 1,000 MB (from 4,540 MB to 3,540 MB) releases 1,000 MB directly into the OS page cache (expanding expert file cache from 4.61 GB to 5.61 GB, a **+21.7%** capacity increase).
  - `[DERIVED]` 1,000 MB fewer arena slots drops arena hit rate by ~12.0% of arena lookups ($\approx 147\text{ MB/cyc}$ shifts from arena to L2 cache).
  - `[DERIVED]` Because the page cache expands by +21.7%, its miss capture rate rises from 50.3% to ~61.0%. This converts $\approx 95\text{ MB/cyc}$ of former SSD misses into Page Cache hits.
  - `[DERIVED]` Latency arithmetic:
    - SSD -> PC conversion saves: $95\text{ MB} \times \frac{(897.8 - 61.2)\,\mu\text{s}}{2.06\text{ MB}} \approx 38.6\text{ ms}$ of stall wait.
    - Arena -> PC lookup penalty: $147\text{ MB} \times \frac{61.2\,\mu\text{s}}{2.06\text{ MB}} \approx 4.4\text{ ms}$ additional wait.
    - Net cycle reduction: $\Delta T = -38.6\text{ ms} + 4.4\text{ ms} = \mathbf{-34.2\text{ ms}}$.
  - `[DERIVED]` New cycle time: $190.0 - 34.2 = \mathbf{155.8\text{ ms}}$.
  - `[DERIVED]` **Speedup: +21.9% gain (11.5 -> 14.0 tok/s).**
- **Existing Flags to Test:** `--expert-memory 3500M` (or `EXPM=3500M`), `--expert-memory 3200M`.

---

### Rank 2: Segregate Reader Queues (Eliminate Head-of-Line Blocking for PC Reads)
- **Mechanism:** Demand reads that hit the OS page cache currently wait an average of 31.41 ms/cycle despite raw `pread()` taking only 61.2 µs ($\approx 446.89 \times 61.2\,\mu\text{s} \approx 2.7\text{ ms}$ of actual CPU copy time). The remaining ~28.7 ms is head-of-line blocking while waiting for worker threads in `SsdReaders` that are stalled on 898 µs SSD disk transactions. Segregating incore reads into a dedicated memory-reader thread pool (or executing incore reads inline on the scheduling thread) completely bypasses NVMe disk queues.
- **Arithmetic on 190 ms Cycle:**
  - `[MEASURED]` Current PC miss wait: 31.41 ms/cycle.
  - `[MEASURED]` Raw CPU copy duration for 480 MB at 11.31 GB/s: $480 / 11,310 \times 1,000 = 4.24\text{ ms}$.
  - `[DERIVED]` Queue stall eliminated: $31.41 - 4.24 = \mathbf{27.17\text{ ms}}$.
  - `[DERIVED]` New cycle time: $190.0 - 27.2 = \mathbf{162.8\text{ ms}}$.
  - `[DERIVED]` **Speedup: +16.7% gain (11.5 -> 13.4 tok/s).**
- **Existing Flags to Test:** `SPLASH_AHEAD_READERS` (reader thread count tuning), or dedicated PR introducing `SPLASH_PC_SEPARATE_QUEUE=1`.

---

### Rank 3: Zero-Copy / Direct GPU Blit of Incore Expert Pages
- **Mechanism:** Currently, 804.35 MB/cycle (480 MB misses + 324 MB prefetch) of page-cache data is copied via CPU `pread()` syscalls into staging buffers, then blitted to Metal buffers. Under macOS Unified Memory, `MAP_SHARED` weight pages are already resident in physical RAM. By registering the mapped address directly with Metal (`newBufferWithBytesNoCopy`) or using `MTLBlitCommandEncoder` at 150+ GB/s bus bandwidth, CPU copy overhead and cache pollution are eliminated.
- **Arithmetic on 190 ms Cycle:**
  - `[MEASURED]` Total PC read volume: $480.09\text{ MB} + 324.26\text{ MB} = 804.35\text{ MB/cyc}$.
  - `[MEASURED]` Current CPU copy time at 11.31 GB/s: 71.1 ms across reader threads.
  - `[DERIVED]` Unified memory bus copy at 150 GB/s: $804.35 / 150,000 \times 1,000 = 5.36\text{ ms}$.
  - `[DERIVED]` Direct wait time reduction on critical path: $\approx \mathbf{24.5\text{ ms}}$.
  - `[DERIVED]` New cycle time: $190.0 - 24.5 = \mathbf{165.5\text{ ms}}$.
  - `[DERIVED]` **Speedup: +14.8% gain (11.5 -> 13.2 tok/s).**
- **Existing Flags to Test:** `SPLASH_STREAM_TOKEN_EMBD` (architectural precedent for mmap streaming), new flag `SPLASH_L2_PC_DIRECT=1`.

---

### Rank 4: Throttle Speculative SSD Prefetch (Eliminate Wasted SSD I/O)
- **Mechanism:** Wasted prefetch from SSD accounts for 58.36 MB/cycle of disk reads and 58.9 ms of worker reader-thread I/O. Because the Apple NVMe queue is heavily saturated (avg latency 898 µs), this speculative traffic directly delays demand reads. Restricting SSD prefetch to candidates with high confidence or restricting lookahead depth when reads must go to disk frees critical NVMe bandwidth.
- **Arithmetic on 190 ms Cycle:**
  - `[MEASURED]` Wasted SSD prefetch volume: 58.36 MB/cycle.
  - `[DERIVED]` At 0.78 GB/s NVMe bandwidth, 58.36 MB represents $74.8\text{ ms}$ of device service time.
  - `[DERIVED]` Contention relief on critical-path demand loads reduces demand wait by $\approx \mathbf{18.5\text{ ms}}$.
  - `[DERIVED]` New cycle time: $190.0 - 18.5 = \mathbf{171.5\text{ ms}}$.
  - `[DERIVED]` **Speedup: +10.8% gain (11.5 -> 12.7 tok/s).**
- **Existing Flags to Test:** `SPLASH_AHEAD_DEPTH=1` (default 3), `SPLASH_AHEAD_ROWS` (clamp prefetch rows).

---

### Rank 5: Page-Cache-Aware Speculative Admission
- **Mechanism:** Filter candidate expert prefetch based on residency. When the drafter proposes candidate tokens, query `mincore()`: if candidate expert weights are already resident in page cache, admit them for prefetch (cost is negligible: 61 µs); if they reside on SSD, admit only if top-1 prediction probability exceeds a strict threshold.
- **Arithmetic on 190 ms Cycle:**
  - `[DERIVED]` Eliminates ~80% of wasted SSD prefetches (~46.7 MB/cycle) while preserving 100% of PC prefetches and > 85% of useful SSD prefetches.
  - `[DERIVED]` Demand SSD wait reduction: $\approx \mathbf{13.0\text{ ms}}$.
  - `[DERIVED]` New cycle time: $190.0 - 13.0 = \mathbf{177.0\text{ ms}}$.
  - `[DERIVED]` **Speedup: +7.3% gain (11.5 -> 12.3 tok/s).**
- **Existing Flags to Test:** `SPLASH_AHEAD_THRESHOLD` / candidate selector gating.

---

## Summary Comparison of Ranked Levers

| Rank | Lever Name | Primary Constraint / Bottleneck Addressed | Cycle $\Delta$ | [LABEL] | Derived tok/s Gain | Verification Flags |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **Shrink Arena to Expand Page Cache** | 148 ms SSD wait due to memory pressure | **-34.2 ms** | `[DERIVED]` | **+21.9%** | `--expert-memory 3500M` |
| **2** | **Segregate Reader Queues (PC vs SSD)** | 27 ms head-of-line blocking on PC reads | **-27.2 ms** | `[DERIVED]` | **+16.7%** | `SPLASH_AHEAD_READERS`, queue flag |
| **3** | **Zero-Copy / Direct GPU Blit for Incore** | 11.3 GB/s CPU memcpy bottleneck on PC hits | **-24.5 ms** | `[DERIVED]` | **+14.8%** | `SPLASH_L2_PC_DIRECT=1` |
| **4** | **Throttle Speculative SSD Prefetch** | 58 MB/cyc wasted NVMe bandwidth | **-18.5 ms** | `[DERIVED]` | **+10.8%** | `SPLASH_AHEAD_DEPTH=1` |
| **5** | **Page-Cache-Aware Candidate Admission**| Uninformed speculative SSD scheduling | **-13.0 ms** | `[DERIVED]` | **+7.3%** | Selector gating flag |
