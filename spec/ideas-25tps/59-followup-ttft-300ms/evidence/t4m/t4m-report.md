# Task T4m Report: Cost of Split-Invariant Flag End-to-End

## 1. Executive Summary

Task T4m measures the end-to-end performance impact of `SPLASH_SPLIT_INVARIANT=1` vs unset across three dimensions on the worktree at HEAD (commit `1f2b744b`):
1. **Warm Follow-up TTFT (a):** Final prefill remainders $R \in \{1, 5, 20, 32, 64\}$ tokens after type-ahead partial prefill with a warm cached prefix ($P_0 = 415$ tokens, prompt $T = 802$ tokens), ABAB $\ge 5$ per size.
2. **paste5k TTFT (b):** Cold ~5k prompt prefill TTFT with flag ON vs OFF, ABAB $\ge 5$.
3. **Decode tok/s (c):** 128-token greedy decode speed with flag ON vs OFF, re-used from T4i ABAB $\ge 5$ measurements.

**Key Finding:**
- For small prefill remainders $R \in \{5, 20, 32, 64\}$ tokens, `SPLASH_SPLIT_INVARIANT=1` adds **+85.8 ms to +155.5 ms** (+2.6% to +24.9%) [MEASURED] to TTFT compared to the staged tile. Because this exceeds the ~50 ms threshold specified in `tasks.md`, a cheaper small-$M$ kernel with the same per-output $K$ order as the prefill tile should be designed in the next task.
- For $R = 1$ token, Flag ON achieved a median of **482.5 ms** vs **798.9 ms** for Flag OFF (-316.4 ms, -39.6%) [MEASURED].
- For **paste5k TTFT**, there is no regression: Flag ON median is **12.263 s** vs **12.495 s** for Flag OFF (-1.86%, complete spread overlap) [MEASURED].
- For **Decode tok/s**, performance is unaffected: Flag ON median is **11.97 tok/s** vs **12.10 tok/s** for Flag OFF (-1.1%, within noise) [MEASURED].
- **Bitwise Output Verification:** In all Flag ON warm follow-up runs across all remainders and all 5 reps, the generated answer MD5 was bitwise identical to the unsplit $S_0$ reference (`082f22fad7840a996ef7e9937759e765`). Under Flag OFF, outputs diverged across all remainders ($R=1$: `cff8a29e...`, $R=5$: `3ef3242f...`, $R=20, 32, 64$: `39928603...`).

---

## 2. Methodology & Measurement Definitions

### Exactly What Was Timed
- **Client TTFT (`client_ttft_ms`):** High-resolution wall-clock duration in milliseconds, measured from the exact moment the HTTP POST streaming request (`/v1/chat/completions`) was dispatched by the client until the first Server-Sent Event (SSE) chunk containing non-empty `delta.content` or `delta.reasoning_content` was received and decoded.
- **Server TTFT (`server_ttft_s`):** Engine-internal TTFT reported with 0.1 s resolution on the server log line: `Done · input <T> · cached <C> · output <N> · TTFT <X.Y>s`.
- **Warm Follow-up Setup:**
  - Turn 1: 415-character/token code excerpt prompt (`turn1_user()`), generating 96 tokens, establishing a warm cached prefix in the kept lane ($P_0 = 415$ tokens).
  - Turn 2 Preparation: Follow-up question (`followup()`), total prompt tokens $T = 802$.
  - Partial Prefill: Type-ahead private prefill (`_splash_prefill_only=True`, `SPLASH_TYPEAHEAD=1`) dispatched for $T - R$ tokens, establishing the kept lane position at $T - R$.
  - Real Request: Full follow-up prompt ($T = 802$ tokens) dispatched. The server detects $T - R$ tokens cached in the kept lane, leaving exactly $R = T - (T - R)$ remainder tokens to be prefilled before the first generated token.
  - Settle time between test cases: $\ge 8$ s and polling `kern.memorystatus_vm_pressure_level == 1` to ensure memory returned to clean baseline.

---

## 3. Results Summary Table

| Benchmark | Flag OFF Median [Spread] | Flag ON Median [Spread] | Delta (ON - OFF) | Status / Target |
|---|---|---|---|---|
| **Warm Remainder 1 tok** | 798.9 ms [714.7 .. 836.1] | 482.5 ms [467.3 .. 615.6] | **-316.4 ms (-39.6%)** [MEASURED] | Faster on Flag ON; Flag OFF diverged |
| **Warm Remainder 5 tok** | 623.7 ms [572.3 .. 671.0] | 779.2 ms [747.9 .. 833.0] | **+155.5 ms (+24.9%)** [MEASURED] | > 50 ms cost (large tile overhead) |
| **Warm Remainder 20 tok** | 1450.9 ms [1416.7 .. 1459.2] | 1562.7 ms [1524.4 .. 1575.9] | **+111.8 ms (+7.7%)** [MEASURED] | > 50 ms cost (large tile overhead) |
| **Warm Remainder 32 tok** | 2046.7 ms [1978.4 .. 2258.7] | 2141.0 ms [2065.5 .. 2154.9] | **+94.3 ms (+4.6%)** [MEASURED] | > 50 ms cost (large tile overhead) |
| **Warm Remainder 64 tok** | 3311.8 ms [3275.5 .. 3390.1] | 3397.6 ms [3262.0 .. 3661.7] | **+85.8 ms (+2.6%)** [MEASURED] | Spread overlap (both use prefill tile) |
| **paste5k TTFT** | 12.495 s [12.059 .. 12.744] | 12.263 s [12.119 .. 12.733] | **-0.233 s (-1.86%)** [MEASURED] | No regression (spread overlap) |
| **Decode tok/s** | 12.10 tok/s [11.21 .. 13.41] | 11.97 tok/s [9.83 .. 13.22] | **-0.13 tok/s (-1.1%)** [MEASURED] | No regression (spread overlap) |

---

## 4. Part (a) Warm Follow-up TTFT Breakdown (ABAB $\ge 5$)

### Remainder = 1 Token
- **Flag OFF (A):** `[802.0, 836.1, 788.6, 714.7, 798.9]` ms
  - Median: **798.9 ms** [714.7 .. 836.1 ms] [MEASURED]
  - Answer MD5: `cff8a29e43fd348ea4d93797b3ee481c` (diverged from $S_0$)
- **Flag ON (B):** `[467.3, 470.1, 482.5, 555.5, 615.6]` ms
  - Median: **482.5 ms** [467.3 .. 615.6 ms] [MEASURED]
  - Answer MD5: `082f22fad7840a996ef7e9937759e765` (**100% match $S_0$**)
- **Delta:** **-316.42 ms (-39.6%)** [MEASURED]

### Remainder = 5 Tokens
- **Flag OFF (A):** `[572.3, 586.2, 636.0, 623.7, 671.0]` ms
  - Median: **623.7 ms** [572.3 .. 671.0 ms] [MEASURED]
  - Answer MD5: `3ef3242fed67e8160f381d04462e65dd` (diverged from $S_0$)
- **Flag ON (B):** `[833.0, 779.2, 786.7, 747.9, 765.6]` ms
  - Median: **779.2 ms** [747.9 .. 833.0 ms] [MEASURED]
  - Answer MD5: `082f22fad7840a996ef7e9937759e765` (**100% match $S_0$**)
- **Delta:** **+155.53 ms (+24.9%)** [MEASURED]

### Remainder = 20 Tokens
- **Flag OFF (A):** `[1442.0, 1456.9, 1450.9, 1459.2, 1416.7]` ms
  - Median: **1450.9 ms** [1416.7 .. 1459.2 ms] [MEASURED]
  - Answer MD5: `39928603fae4594dafa439eb14e3ec45` (diverged from $S_0$)
- **Flag ON (B):** `[1544.4, 1562.7, 1524.4, 1575.9, 1575.7]` ms
  - Median: **1562.7 ms** [1524.4 .. 1575.9 ms] [MEASURED]
  - Answer MD5: `082f22fad7840a996ef7e9937759e765` (**100% match $S_0$**)
- **Delta:** **+111.80 ms (+7.7%)** [MEASURED]

### Remainder = 32 Tokens
- **Flag OFF (A):** `[2258.7, 2046.7, 2109.5, 2011.9, 1978.4]` ms
  - Median: **2046.7 ms** [1978.4 .. 2258.7 ms] [MEASURED]
  - Answer MD5: `39928603fae4594dafa439eb14e3ec45` (diverged from $S_0$)
- **Flag ON (B):** `[2065.5, 2154.9, 2141.0, 2111.5, 2146.3]` ms
  - Median: **2141.0 ms** [2065.5 .. 2154.9 ms] [MEASURED]
  - Answer MD5: `082f22fad7840a996ef7e9937759e765` (**100% match $S_0$**)
- **Delta:** **+94.31 ms (+4.6%)** [MEASURED]

### Remainder = 64 Tokens
- **Flag OFF (A):** `[3275.5, 3390.1, 3311.8, 3292.8, 3316.7]` ms
  - Median: **3311.8 ms** [3275.5 .. 3390.1 ms] [MEASURED]
  - Answer MD5: `39928603fae4594dafa439eb14e3ec45` (diverged from $S_0$)
- **Flag ON (B):** `[3262.0, 3661.7, 3469.2, 3340.0, 3397.6]` ms
  - Median: **3397.6 ms** [3262.0 .. 3661.7 ms] [MEASURED]
  - Answer MD5: `082f22fad7840a996ef7e9937759e765` (**100% match $S_0$**)
- **Delta:** **+85.82 ms (+2.6%)** [MEASURED]

---

## 5. Part (b) paste5k TTFT Breakdown (ABAB $\ge 5$)

- **Prompt Tokens:** 4,788 tokens (0 cached tokens)
- **Flag OFF (A):**
  - Samples: `[12.059, 12.661, 12.744, 12.495, 12.332]` s (`[12058.5, 12661.3, 12743.8, 12495.3, 12331.8]` ms)
  - Median: **12.495 s** (12,495.3 ms) [12.059 .. 12.744 s] [MEASURED]
  - Answer MD5: `ae2ad5f55dff1130a3ea8f76b3dade06`
- **Flag ON (B):**
  - Samples: `[12.119, 12.322, 12.733, 12.263, 12.252]` s (`[12119.1, 12322.3, 12732.8, 12262.6, 12252.5]` ms)
  - Median: **12.263 s** (12,262.6 ms) [12.119 .. 12.733 s] [MEASURED]
  - Answer MD5: `ae2ad5f55dff1130a3ea8f76b3dade06`
- **Delta:** **-232.7 ms (-0.233 s, -1.86%)** [MEASURED]
- **Conclusion:** paste5k TTFT is completely unaffected by `SPLASH_SPLIT_INVARIANT=1`.

---

## 6. Part (c) Decode Speed (ABAB $\ge 5$, Re-used from T4i)

- **Flag OFF (A):**
  - Samples: `[12.10, 11.21, 11.80, 13.41, 12.37]` tok/s
  - Median: **12.10 tok/s** [11.21 .. 13.41 tok/s] [MEASURED]
- **Flag ON (B):**
  - Samples: `[13.22, 12.17, 11.97, 11.65, 9.83]` tok/s
  - Median: **11.97 tok/s** [9.83 .. 13.22 tok/s] [MEASURED]
- **Delta:** **-0.13 tok/s (-1.1%)** [MEASURED]
- **Conclusion:** Decode speed is identical within measurement noise.

---

## 7. System Environment & Execution Context

- **Start Time:** Wed Nov 18 13:27:58 IST 2026
  - Swap: `total = 2048.00M, used = 755.50M, free = 1292.50M`
  - Active GPU queue: empty; `gpurunner.py` (PID 63736) idle.
- **End Time:** Wed Nov 18 14:21:05 IST 2026
  - Swap: `total = 5120.00M, used = 4144.19M, free = 975.81M`
  - Active GPU queue: empty; `gpurunner.py` (PID 63736) idle.
- **Artifacts:**
  - Warm raw results: [out/t4m/warm/warm_results.json](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4m/warm/warm_results.json)
  - Warm summary: [out/t4m/warm/warm_summary.json](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4m/warm/warm_summary.json)
  - Warm TSV: [out/t4m/warm/warm_results.tsv](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4m/warm/warm_results.tsv)
  - paste5k raw results: [out/t4m/paste5k/paste5k_results.json](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4m/paste5k/paste5k_results.json)
  - paste5k summary: [out/t4m/paste5k/paste5k_summary.json](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4m/paste5k/paste5k_summary.json)
  - paste5k TSV: [out/t4m/paste5k/paste5k_results.tsv](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4m/paste5k/paste5k_results.tsv)
