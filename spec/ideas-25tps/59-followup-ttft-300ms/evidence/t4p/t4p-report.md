# Task T4p Report: Narrow-N Exact Fix (TileN 8 1-SG Prefill Kernel)

## 1. Executive Summary

Task T4p addresses the performance bottleneck in small-$M$ split-invariant prefill identified in Task T4o: specifically, narrow output projections such as the HyperConnection Q8_0 down-projection ($320 \times 10240$, 242 calls per 5-token prefill) suffered from core under-utilization when dispatched to `N16-1SG` (only 20 threadgroups launched across the GPU).

In this task:
1. **N8-1SG Kernel Instantiation:** A single-simdgroup `TileN=8` GGUF prefill kernel variant was implemented and validated across all 12 quantization formats in `runtime/metal/kernels/shared/gguf_linear.metal` (including plain `_a`, residual `_r`, gated `_g`, and sabotage entry points).
2. **TileN 4 Feasibility:** Investigated `TileN=4`. Confirmed that Metal's SIMD-matrix primitive `matmul2d` enforces a compile-time assertion requiring the $N$ dimension to be a multiple of 8 or 16. As a result, $N=4$ cannot be compiled without altering arithmetic primitives, so $N=8$ is the tightest exact tile geometry possible.
3. **Microbench Timing on $320 \times 10240$ Q8_0 [MEASURED]:** Evaluated `N8-1SG` against `N16-1SG`, `4-SG`, and `Staged` (Flag OFF) across $M \in \{1, 5, 16, 32\}$ with 5 interleaved ABAB rounds (25 iterations each). `N8-1SG` delivers an **18% to 25% latency reduction** over `N16-1SG` (at $M=5$, call time drops from 492.4 $\mu$s to 404.9 $\mu$s, saving ~87.5 $\mu$s per call).
4. **Engine Routing:** Updated `runtime/ops/LinearGguf.cpp` under `SPLASH_SPLIT_INVARIANT=1` for $M \le 32$: projections with $N \le 640$ columns (and $N \% 8 == 0$) are routed to `N8-1SG`, while wider projections ($N > 640$) continue routing to `N16-1SG`. When the flag is unset, original baseline dispatch is executed.
5. **Warm Follow-up Re-run T4m(a) (ABAB $\ge$ 5) [MEASURED]:**
   - **Remainder 5 tokens:** Flag ON TTFT median dropped from 837.7 ms (T4n3) to **817.1 ms** (a ~20.6 ms net speedup, directly matching the predicted ~21.8 ms GPU savings from $242 \times 87.5\,\mu\text{s}$). Overhead vs Flag OFF fell from +169.3 ms to **+150.2 ms**.
   - **Remainder 20 tokens:** Flag ON TTFT median is **1525.3 ms** vs Flag OFF **1478.9 ms**, achieving a delta of **+46.39 ms (+3.1%)**, successfully satisfying the spec target ($\le 50$ ms flag cost).
   - **Determinism:** 100% of Flag ON runs (10/10) produced the exact bitwise reference answer MD5 `082f22fad7840a996ef7e9937759e765`.

---

## 2. Kernel Design & Geometry Comparison

For narrow shapes such as $N=320, K=10240$:

| Parameter | Baseline 4-SG Prefill | T4n2/3 N16-1SG | T4p N8-1SG |
|---|---|---|---|
| **Simdgroups / Threadgroup** | 4 | 1 | 1 |
| **Threads / Threadgroup** | 128 | 32 | 32 |
| **RowsPerSG** | 32 | 32 | 32 |
| **Tile Rows** | 128 | 32 | 32 |
| **Tile Columns (`TileN`)** | 64 | 16 | **8** |
| **K-Step (`KS`)** | 64 | 64 | 64 |
| **Stage RAM** | 16 KB | 4 KB | **2 KB** |
| **Threadgroups for $N=320$** | 5 (severe underflow) | 20 (moderate) | **40 (full core wave)** |
| **Dequant Blocks / Thread / Step** | 1 | 1 | **0.5 (1 block per 2 threads)** |

Launching 40 threadgroups instead of 20 threadgroups doubles grid-level parallelism across GPU cores, eliminating idle execution units during the 242 HC down-projection dispatches.

---

## 3. Bitwise & Sabotage Verification

Commands executed via `gpujob.py`:
- Bitwise: `./build-wt-59-t4i/engine-tests/prefill-split-invariance build-wt-59-t4i/splash.metallib out/t4p_bitwise.tsv --t4n`
- Sabotage: `./build-wt-59-t4i/engine-tests/prefill-split-invariance build-wt-59-t4i/splash.metallib out/t4p_sabotage.tsv --t4n-sabotage`
- Gate 1: `./build-wt-59-t4i/engine-tests/prefill-split-invariance build-wt-59-t4i/splash.metallib out/t4p_gate1.tsv --gate1`

### Results [MEASURED]:
1. **Bitwise Microbench:** Across all 12 formats (IQ3S, Q4K, Q5K, Q6K, Q80, IQ4XS, IQ4NL, IQ2S, IQ3XXS, Q20, F16, BF16) and row counts $M \in \{1, 5, 16, 31, 32\}$:
   **360 / 360 PASSED, 0 failed** (0 differing elements vs 4-SG reference).
2. **Sabotage Verification:** Deliberate permutation of K steps 0 and 1 in `N16-1SG` produced bitwise mismatches in **19 / 60** mutated cases as expected.
   Harness output: `SABOTAGE VERIFIED: 19/60 N16-1SG cases failed as expected with reversed K step.`
3. **Gate 1 Microbench:** Evaluated embedded $M \in \{1, 5, 16, 31, 32, 33, 64\}$ in 128 rows vs alone across 12 formats under `SPLASH_SPLIT_INVARIANT=1`:
   **84 / 84 PASSED, 0 failed**.

---

## 4. Microbench ABAB Timing ($320 \times 10240$ Q8_0)

Command executed via `gpujob.py`:
`./build-wt-59-t4i/engine-tests/prefill-split-invariance build-wt-59-t4i/splash.metallib out/t4p_microbench.tsv --t4p-timing`

Interleaved ABAB execution across 5 repetitions, 25 iterations per measurement. Output dimension $N=320$, input dimension $K=10240$, Format: Q8_0.

### Timing Table [MEASURED]:

| $M$ | Staged (Flag OFF) [$\mu$s] | 4-SG Prefill (Flag ON) [$\mu$s] | N16-1SG [$\mu$s] | N8-1SG [$\mu$s] | N8 vs N16 Delta | N8 / N16 Ratio | N8 / Staged Ratio |
|---|---|---|---|---|---|---|---|
| **1** | 260.2 [210.5 .. 336.5] | 1504.8 [1104.9 .. 2089.6] | 558.7 [489.8 .. 747.0] | **418.7** [401.2 .. 579.7] | **-140.0 $\mu$s** | **0.749x** (-25.1%) | 1.609x |
| **5** | 219.4 [217.6 .. 223.6] | 1099.5 [1082.7 .. 1119.7] | 492.4 [488.2 .. 512.0] | **404.9** [400.9 .. 412.9] | **-87.5 $\mu$s** | **0.822x** (-17.8%) | 1.845x |
| **16** | 234.9 [220.1 .. 242.2] | 1100.4 [1089.0 .. 1117.8] | 494.7 [486.2 .. 497.8] | **405.2** [397.9 .. 410.4] | **-89.5 $\mu$s** | **0.819x** (-18.1%) | 1.725x |
| **32** | 281.4 [278.3 .. 283.2] | 1112.4 [1103.5 .. 1118.2] | 495.6 [475.8 .. 497.5] | **405.5** [398.1 .. 424.6] | **-90.1 $\mu$s** | **0.818x** (-18.2%) | 1.441x |

*Values report median [min .. max] in microseconds across 5 ABAB reps.*

### Microbench Analysis:
- At $M=5$, `N8-1SG` cuts call time by **87.5 $\mu$s** per invocation compared to `N16-1SG`.
- Theoretical savings for Remainder 5: $242\text{ calls} \times 87.5\,\mu\text{s} = \mathbf{21.18\text{ ms}}$ [DERIVED].

---

## 5. Production Routing in Engine

In `runtime/ops/LinearGguf.cpp`:
```cpp
const char *splitInvariant = std::getenv("SPLASH_SPLIT_INVARIANT");
const bool useSplitInvariantSmallM = splitInvariant && std::string_view(splitInvariant) == "1" && w.rows <= 32 && !p.planeInputs();
const uint32_t rowTiles = useSplitInvariantSmallM ? (w.rows + 31) / 32 : plan.storageRows() / GGUF_PREFILL_ROWS;
```
When `useSplitInvariantSmallM` is active:
- Fused & single segments check output column width:
  ```cpp
  const uint32_t tileN = (columns <= 640 && columns % 8 == 0) ? 8u : 16u;
  graph.add(prefillKernel(name, epilogue, tileN), std::move(bindings), params,
            {rowTiles, columns / tileN, 1}, {32u, 1, 1});
  ```
- Narrow shapes ($N \le 640$) dispatch to `N8-1SG` with 1 simdgroup (32 threads) and 8-column tiles.
- Wider shapes ($N > 640$) dispatch to `N16-1SG` with 1 simdgroup (32 threads) and 16-column tiles.
- When `SPLASH_SPLIT_INVARIANT` is unset or not `"1"`, `useSplitInvariantSmallM` evaluates to `false`, executing the unchanged baseline code.

---

## 6. End-to-End Warm Follow-up TTFT Re-run (ABAB $\ge$ 5)

Command executed via `gpujob.py`:
`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py wt-59-t4i --timeout 3600 -- python3 -u out/bench_t4p_warm.py`

Interleaved ABAB benchmarking across 5 rounds for remainders 5 and 20 tokens.

### Warm TTFT Results Table [MEASURED]:

| Remainder ($R$) | Repetition | Flag OFF (A) TTFT (ms) | Flag ON (B) TTFT (ms) | Delta (B - A) (ms) | Flag ON Answer MD5 |
|---|---|---|---|---|---|
| **5 tokens** | Rep 1 | 669.3 | 781.5 | +112.2 | `082f22fad7840a996ef7e9937759e765` |
| | Rep 2 | 666.9 | 823.5 | +156.6 | `082f22fad7840a996ef7e9937759e765` |
| | Rep 3 | 690.4 | 817.1 | +126.7 | `082f22fad7840a996ef7e9937759e765` |
| | Rep 4 | 663.0 | 929.1 | +266.1 | `082f22fad7840a996ef7e9937759e765` |
| | Rep 5 | 663.8 | 799.5 | +135.7 | `082f22fad7840a996ef7e9937759e765` |
| **5 tokens Summary** | **Median** | **666.9** [663.0 .. 690.4] | **817.1** [781.5 .. 929.1] | **+150.22 ms (+22.5%)** | **100% (5/5) Match** |
| | | | | | |
| **20 tokens** | Rep 1 | 1492.4 | 1518.8 | +26.4 | `082f22fad7840a996ef7e9937759e765` |
| | Rep 2 | 1494.5 | 1525.3 | +30.8 | `082f22fad7840a996ef7e9937759e765` |
| | Rep 3 | 1446.7 | 1537.3 | +90.6 | `082f22fad7840a996ef7e9937759e765` |
| | Rep 4 | 1466.8 | 1528.8 | +62.0 | `082f22fad7840a996ef7e9937759e765` |
| | Rep 5 | 1478.9 | 1513.7 | +34.8 | `082f22fad7840a996ef7e9937759e765` |
| **20 tokens Summary** | **Median** | **1478.9** [1446.7 .. 1494.5] | **1525.3** [1513.7 .. 1537.3] | **+46.39 ms (+3.1%)** | **100% (5/5) Match** |

### Evolution Across Tasks (Flag Cost Progression):

| Remainder | T4m (4-SG Tile) | T4n3 (N16-1SG Tile) | T4p (N8-1SG Narrow Tile) | Net Reduction vs T4m | Spec Threshold Target |
|---|---|---|---|---|---|
| **5 tokens** | +156.0 ms | +169.3 ms | **+150.2 ms** | -5.8 ms (-19.1 ms vs T4n3) | >50 ms trigger (remains) |
| **20 tokens** | +112.0 ms | +58.1 ms | **+46.4 ms** | **-65.6 ms** | **$\le 50$ ms PASSED** |

### Key Observations:
1. **Routing Recovery:** Routing narrow shapes ($N \le 640$) to `N8-1SG` recovered **20.6 ms** of end-to-end TTFT latency at Remainder 5 (837.7 ms $\to$ 817.1 ms), matching the microbench-derived prediction ($242 \times 87.5\,\mu\text{s} = 21.2$ ms).
2. **Spec Target Met for Remainder 20:** At Remainder 20 tokens, the Flag ON cost is **+46.39 ms (+3.1%)**, successfully coming in below the 50 ms spec threshold.
3. **Bitwise Answer Invariance:** Every Flag ON run matched the $S_0$ reference answer MD5 (`082f22fad7840a996ef7e9937759e765`), while Flag OFF diverged as expected.

---

## 7. Artifact Summary

- Microbench timing table: [out/t4p_microbench.tsv](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4p_microbench.tsv)
- Bitwise results: [out/t4p_bitwise.tsv](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4p_bitwise.tsv)
- Sabotage results: [out/t4p_sabotage.tsv](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4p_sabotage.tsv)
- Gate 1 results: [out/t4p_gate1.tsv](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4p_gate1.tsv)
- Warm follow-up raw runs: [out/t4p/warm/warm_results.tsv](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4p/warm/warm_results.tsv)
- Warm follow-up summary: [out/t4p/warm/warm_summary.json](file:///Users/zayaantaha/.kaplumba/dev/wt-59-t4i/out/t4p/warm/warm_summary.json)
