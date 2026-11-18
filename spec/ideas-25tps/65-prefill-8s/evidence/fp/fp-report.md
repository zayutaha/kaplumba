# Peak Memory Footprint & Decode Tok/s Report

- **Date**: 2026-11-19 03:39:21
- **Metric**: OS `phys_footprint` (`/usr/bin/time -l` peak memory footprint on the native engine process; see `AGENTS.md §10.3`, NOT `ru_maxrss`).
- **Schedule**: Interleaved ABAB x3 (3 pairs OFF/ON per scenario, fresh server process per run to prevent memory state contamination).
- **Workloads**:
  1. `paste5k` (5,000 prompt tokens)
  2. `paste8k` (8,000 prompt tokens)
  3. `decode` (sampled preset `nothink`, 128 output tokens)
- **Budget**: +500 MB maximum permitted physical memory delta (ON - OFF).

---

## 1. Target: wt-64b (`SPLASH_PREFILL_MERGE_CHUNKS`)

- **Binary**: `/Users/zayaantaha/.kaplumba/dev/wt-64b/build-wt-64b/splash`
- **Flag**: `SPLASH_PREFILL_MERGE_CHUNKS=1` (ON) vs unset/`0` (OFF)

### 1.1 Peak Physical Memory Footprint (`/usr/bin/time -l`)
| Scenario | OFF Median [MEASURED] | OFF Spread [MEASURED] | ON Median [MEASURED] | ON Spread [MEASURED] | Delta (ON - OFF) [DERIVED] | Delta vs +500 MB Budget [DERIVED] | Verdict ($\le +500\text{ MB}$) |
|---|---|---|---|---|---|---|---|
| **paste5k** | 14,438.69 MB | 93.67 MB | 14,833.50 MB | 37.09 MB | **+394.81 MB** | **-105.19 MB** (margin: 105.19 MB) | **PASS** |
| **paste8k** | 14,519.04 MB | 15.19 MB | 14,865.55 MB | 27.83 MB | **+346.52 MB** | **-153.48 MB** (margin: 153.48 MB) | **PASS** |

### 1.2 Decode Throughput (Sampled Preset `nothink`, 128 Tokens)
| Target | OFF Median [MEASURED] | OFF Spread [MEASURED] | ON Median [MEASURED] | ON Spread [MEASURED] | Delta [DERIVED] | Delta % [DERIVED] |
|---|---|---|---|---|---|---|
| **wt-64b** | 13.12 tok/s | 1.10 tok/s | 13.20 tok/s | 1.14 tok/s | **+0.08 tok/s** | **+0.64%** (within spread) |

### 1.3 TTFT Reference Timings
| Scenario | OFF Median TTFT [MEASURED] | OFF Spread [MEASURED] | ON Median TTFT [MEASURED] | ON Spread [MEASURED] | Delta [DERIVED] |
|---|---|---|---|---|---|
| **paste5k** | 12.29 s | 0.79 s | 12.10 s | 0.44 s | -0.19 s |
| **paste8k** | 18.91 s | 0.86 s | 18.58 s | 0.81 s | -0.32 s |

### 1.4 Raw Repetition Data (wt-64b)
| Scenario | Arm | Rep | Footprint (MB) [MEASURED] | Footprint (Bytes) [MEASURED] | MaxRSS (MB) [MEASURED] | TTFT (s) [MEASURED] | Decode tok/s [MEASURED] | Tokens [MEASURED] | MD5 Hash |
|---|---|---|---|---|---|---|---|---|---|
| paste5k | OFF | 1 | 14,374.05 | 15,072,285,064 | 1,432.55 | 12.21 | 10.78 | 48 | `58cd3b0919...` |
| paste5k | ON | 1 | 14,824.00 | 15,544,095,184 | 1,411.78 | 12.10 | 9.71 | 48 | `27befdaf10...` |
| paste5k | OFF | 2 | 14,467.72 | 15,170,507,192 | 1,416.61 | 12.29 | 8.28 | 48 | `d0b98f5d76...` |
| paste5k | ON | 2 | 14,833.50 | 15,554,056,704 | 1,403.81 | 12.16 | 8.26 | 48 | `d0b98f5d76...` |
| paste5k | OFF | 3 | 14,438.69 | 15,140,066,368 | 1,416.25 | 12.99 | 10.23 | 48 | `bb657250ee...` |
| paste5k | ON | 3 | 14,861.10 | 15,582,990,848 | 1,406.80 | 11.72 | 11.41 | 48 | `8e98b836b5...` |
| paste8k | OFF | 1 | 14,519.04 | 15,224,312,296 | 1,431.56 | 18.21 | 1.24 | 2 | `bafd7322c6...` |
| paste8k | ON | 1 | 14,865.55 | 15,587,660,192 | 1,437.02 | 17.95 | 1.23 | 2 | `bafd7322c6...` |
| paste8k | OFF | 2 | 14,506.43 | 15,211,090,312 | 1,428.73 | 19.07 | 1.20 | 2 | `bafd7322c6...` |
| paste8k | ON | 2 | 14,868.83 | 15,591,100,808 | 1,429.20 | 18.76 | 1.23 | 2 | `bafd7322c6...` |
| paste8k | OFF | 3 | 14,521.61 | 15,227,015,680 | 1,433.42 | 18.91 | 12.20 | 48 | `731ae4cb02...` |
| paste8k | ON | 3 | 14,841.00 | 15,561,920,904 | 1,495.73 | 18.58 | 12.13 | 48 | `731ae4cb02...` |
| decode | OFF | 1 | 14,313.96 | 15,009,272,368 | 923.50 | 4.55 | 13.12 | 128 | `02982d94da...` |
| decode | ON | 1 | 14,552.79 | 15,259,701,232 | 970.09 | 4.55 | 13.20 | 128 | `02982d94da...` |
| decode | OFF | 2 | 14,313.66 | 15,008,961,096 | 915.52 | 4.50 | 13.98 | 128 | `f275deac1b...` |
| decode | ON | 2 | 14,532.64 | 15,238,582,280 | 915.30 | 4.54 | 13.96 | 128 | `f275deac1b...` |
| decode | OFF | 3 | 14,314.25 | 15,009,583,640 | 902.95 | 4.48 | 12.89 | 128 | `b49e2679f2...` |
| decode | ON | 3 | 14,544.52 | 15,251,034,168 | 923.94 | 4.56 | 12.82 | 128 | `b49e2679f2...` |

---

## 2. Target: wt-65s2 (`SPLASH_CPU_SHARED_EXPERT`)

- **Binary**: `/Users/zayaantaha/.kaplumba/dev/wt-65s2/build-wt-65s2/splash`
- **Flag**: `SPLASH_CPU_SHARED_EXPERT=1` (ON) vs unset/`0` (OFF)

### 2.1 Peak Physical Memory Footprint (`/usr/bin/time -l`)
| Scenario | OFF Median [MEASURED] | OFF Spread [MEASURED] | ON Median [MEASURED] | ON Spread [MEASURED] | Delta (ON - OFF) [DERIVED] | Delta vs +500 MB Budget [DERIVED] | Verdict ($\le +500\text{ MB}$) |
|---|---|---|---|---|---|---|---|
| **paste5k** | 14,467.07 MB | 87.72 MB | 14,387.46 MB | 62.67 MB | **-79.61 MB** | **-579.61 MB** (margin: 579.61 MB) | **PASS** |
| **paste8k** | 14,487.16 MB | 16.31 MB | 14,415.33 MB | 31.56 MB | **-71.83 MB** | **-571.83 MB** (margin: 571.83 MB) | **PASS** |

### 2.2 Decode Throughput (Sampled Preset `nothink`, 128 Tokens)
| Target | OFF Median [MEASURED] | OFF Spread [MEASURED] | ON Median [MEASURED] | ON Spread [MEASURED] | Delta [DERIVED] | Delta % [DERIVED] |
|---|---|---|---|---|---|---|
| **wt-65s2** | 14.52 tok/s | 1.31 tok/s | 14.55 tok/s | 1.00 tok/s | **+0.03 tok/s** | **+0.20%** (within spread) |

### 2.3 TTFT Reference Timings
| Scenario | OFF Median TTFT [MEASURED] | OFF Spread [MEASURED] | ON Median TTFT [MEASURED] | ON Spread [MEASURED] | Delta [DERIVED] |
|---|---|---|---|---|---|
| **paste5k** | 11.90 s | 0.58 s | 11.63 s | 0.67 s | -0.27 s |
| **paste8k** | 18.85 s | 0.76 s | 18.47 s | 0.86 s | -0.38 s |

### 2.4 Raw Repetition Data (wt-65s2)
| Scenario | Arm | Rep | Footprint (MB) [MEASURED] | Footprint (Bytes) [MEASURED] | MaxRSS (MB) [MEASURED] | TTFT (s) [MEASURED] | Decode tok/s [MEASURED] | Tokens [MEASURED] | MD5 Hash |
|---|---|---|---|---|---|---|---|---|---|
| paste5k | OFF | 1 | 14,467.07 | 15,169,819,088 | 1,557.47 | 11.90 | 11.24 | 48 | `27befdaf10...` |
| paste5k | ON | 1 | 14,387.46 | 15,086,342,848 | 1,886.59 | 11.63 | 11.70 | 48 | `27befdaf10...` |
| paste5k | OFF | 2 | 14,470.61 | 15,173,538,280 | 1,544.55 | 12.10 | 10.55 | 48 | `4743be1e42...` |
| paste5k | ON | 2 | 14,391.91 | 15,091,012,264 | 1,833.98 | 11.88 | 10.69 | 48 | `4743be1e42...` |
| paste5k | OFF | 3 | 14,382.90 | 15,081,559,104 | 1,525.62 | 11.52 | 11.85 | 48 | `bb657250ee...` |
| paste5k | ON | 3 | 14,329.24 | 15,025,295,896 | 1,883.84 | 11.21 | 12.04 | 48 | `bb657250ee...` |
| paste8k | OFF | 1 | 14,479.24 | 15,182,582,248 | 1,552.06 | 18.26 | 1.17 | 2 | `bafd7322c6...` |
| paste8k | ON | 1 | 14,418.00 | 15,118,373,760 | 1,877.86 | 17.76 | 1.16 | 2 | `bafd7322c6...` |
| paste8k | OFF | 2 | 14,487.16 | 15,190,888,984 | 1,571.80 | 19.02 | 0.94 | 2 | `bafd7322c6...` |
| paste8k | ON | 2 | 14,386.44 | 15,085,278,032 | 1,920.72 | 18.62 | 1.01 | 2 | `bafd7322c6...` |
| paste8k | OFF | 3 | 14,495.55 | 15,199,687,144 | 1,578.20 | 18.85 | 11.13 | 48 | `84238380f2...` |
| paste8k | ON | 3 | 14,415.33 | 15,115,572,048 | 1,944.91 | 18.47 | 10.95 | 48 | `43b41f2e0d...` |
| decode | OFF | 1 | 14,314.69 | 15,010,042,392 | 1,495.33 | 4.04 | 13.78 | 128 | `3ca4375b5f...` |
| decode | ON | 1 | 14,331.65 | 15,027,819,200 | 1,700.36 | 4.12 | 13.98 | 128 | `3ca4375b5f...` |
| decode | OFF | 2 | 14,338.89 | 15,035,420,848 | 1,433.14 | 4.05 | 15.08 | 128 | `2d1504bc6f...` |
| decode | ON | 2 | 14,329.58 | 15,025,656,488 | 1,707.09 | 4.08 | 14.98 | 128 | `a7b054e545...` |
| decode | OFF | 3 | 14,338.66 | 15,035,175,040 | 1,509.17 | 4.03 | 14.52 | 128 | `db749a34d2...` |
| decode | ON | 3 | 14,331.00 | 15,027,147,312 | 1,761.89 | 4.10 | 14.55 | 128 | `db749a34d2...` |

---

## 3. Analysis & Comparison vs Budget

1. **wt-64b (`SPLASH_PREFILL_MERGE_CHUNKS=1`)**:
   - `paste5k`: +394.81 MB delta vs baseline, leaving a **105.19 MB margin** below the +500 MB budget.
   - `paste8k`: +346.52 MB delta vs baseline, leaving a **153.48 MB margin** below the +500 MB budget.
   - **Decode throughput**: 13.12 tok/s OFF vs 13.20 tok/s ON (+0.64%), well within the 1.14 tok/s run-to-run spread.
   - **Conclusion**: **PASSES** the +500 MB budget gate; decode performance is unaffected.

2. **wt-65s2 (`SPLASH_CPU_SHARED_EXPERT=1`)**:
   - `paste5k`: -79.61 MB delta (net memory reduction on GPU/engine side). Leaves **579.61 MB margin** vs budget.
   - `paste8k`: -71.83 MB delta (net memory reduction). Leaves **571.83 MB margin** vs budget.
   - **Decode throughput**: 14.52 tok/s OFF vs 14.55 tok/s ON (+0.20%), well within the 1.00 tok/s run-to-run spread.
   - **Conclusion**: **PASSES** the +500 MB budget gate with negative footprint delta; decode performance is unaffected.

3. **`phys_footprint` vs `ru_maxrss` Note**:
   - As documented in `AGENTS.md §10.3`, `ru_maxrss` (maximum resident set size) only tracks resident page tables and completely omits Metal unified buffer pages (reporting ~1.4–1.9 GB), while the true OS physical memory footprint (`phys_footprint` reported by `/usr/bin/time -l`) is ~14.3–14.8 GB. Both metrics were captured and recorded in the raw data table above.
