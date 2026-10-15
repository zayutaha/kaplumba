# SPEC-DECODE-18TPS-BANDWIDTH: Decode Throughput Scaling to >= 18.0 tok/s

## 1. Goal

Elevate single-user autoregressive decode throughput on the Apple M4 Pro (Mac16,8: 14 CPU cores [10P + 4E], 20 GPU cores [80 EUs, 640 ALUs], 273.0 GB/s theoretical unified memory bandwidth, 24 GiB unified RAM) from the historical baseline of **15.19 tok/s** (median across 5 runs, 65.83 ms/token, ~183.0 GB/s effective model streaming proxy) to **>= 18.0 tok/s** (<= 55.55 ms/token, >= 216.9 GB/s effective model streaming proxy) on the Gemma 4 31B EXL3 ~3.0 bpw model weights (~12.05 GB file footprint on disk) with zero quality degradation, zero greedy token divergence across a defined 5-prompt evaluation corpus, and verified numerical stability.

---

## 2. Hardware Roofline & Performance Models

### 2.1 Hardware Architecture & Upper Bounds
- **Memory Bus:** 128-bit LPDDR5X-8533 bus delivering **273.0 GB/s** theoretical peak bandwidth.
- **Sustained Memory Bandwidth Reference:** **250.5 GB/s** (91.8% of theoretical peak), measured on the 6 bpw `lm_head` projection.
- **Theoretical Decode Ceiling at 100% Bus Bandwidth:**
  $$\text{Throughput}_{\text{max}} = \frac{273.0\text{ GB/s}}{12.05\text{ GB}} = \mathbf{22.65\text{ tok/s}}\quad (44.15\text{ ms/token})$$
- **Target Decode Throughput (>= 79.5% Bus Bandwidth Proxy):**
  $$\text{Throughput}_{\text{target}} = \frac{216.9\text{ GB/s}}{12.05\text{ GB}} = \mathbf{18.00\text{ tok/s}}\quad (55.55\text{ ms/token})$$
- **Baseline Performance (67.0% Bus Bandwidth Proxy):**
  $$\text{Throughput}_{\text{baseline}} = \frac{183.0\text{ GB/s}}{12.05\text{ GB}} = \mathbf{15.19\text{ tok/s}}\quad (65.83\text{ ms/token})$$
- **Required Latency Delta:** $\Delta t \ge 10.28\text{ ms}$ reduction per decode token.

### 2.2 Explicit Baseline Traces & Acceptance Comparisons
To eliminate ambiguity between the historical 15.19 tok/s measurement and current unflagged dispatch paths:
- **`Historical15TpsBaseline`:** Forces `linear_gemv_ishizuki_k3_fused2_2col` for gate/up, `linear_gemv_ishizuki_k3_colmajor_1col_sk2` for down, and `linear_gemv_ishizuki_k3_fused3_sk2` / `linear_gemv_ishizuki_k3_fused2_co` for attention.
- **`CurrentProduction`:** The unflagged live dispatch trace observed in Task T0a (which may dispatch `fused2_co` for equal-dimension gate/up).
- **Quantitative Dual-Baseline Acceptance:** Candidate median throughput must reach $\ge 18.0\text{ tok/s}$ and must be strictly greater than both baseline medians:
  $$\text{median}_{\text{4col}} \ge \max(\text{median}_{\text{HistoricalBaseline}}, \text{median}_{\text{CurrentProduction}}, 18.00\text{ tok/s})$$
  with non-overlapping lower quartile ($Q1_{\text{4col}} > \max(Q3_{\text{HistoricalBaseline}}, Q3_{\text{CurrentProduction}})$). Full per-projection kernel traces are asserted in A/B runs.

### 2.3 Process Memory Residency Procedure
- **Measurement Tool:** `/usr/bin/time -l` recording process `phys_footprint` (`peak memory footprint`).
- **Execution Protocol:** Evaluated across **fresh process invocations** for each of the 5 evaluation prompts to isolate allocations cleanly.
- **Threshold:** The maximum peak `phys_footprint` across all 5 prompt runs (including Prompt 3, 100 repetitions) must remain **<= 13.5 GiB** (reconciling the 12.05 GB weight footprint + ~1.0 GB KV cache and Metal allocator buffers).
- **Swap Growth:** Evaluated by parsing numeric `used` from `sysctl -n vm.swapusage` before and after execution; $\text{swap\_used}_{\text{after}} - \text{swap\_used}_{\text{before}} == 0$. If background OS activity causes swap growth while process `phys_footprint` remains $\le 13.5\text{ GiB}$, re-verify in an isolated run after checking memory via `scripts/gpuq status`.
- `ru_maxrss` (resident pages) must not be conflated with `phys_footprint` per AGENTS.md §10.3.

---

## 3. Scope & Dispatch Geometry

### 3.1 Live Engine Topology (256 Threads, 8 SIMD Groups)
In `crates/kernels/src/linear_repacked.metal` (`linear_gemv_ishizuki_k3_fused2_2col` and `linear_gemv_ishizuki_k3_fused2_4col`):
- **Threadgroup Topology:** 256 threads per threadgroup (`SG = 8` SIMD groups $\times 32$ lanes).
- **Column Tile Size:** 16 output rows per tile.
- **K-Loop Stride:** `step = SG * 2 = 16` tiles ($16 \times 16 = 256$ input channels per trip), with each SIMD group handling `tk = sg * 2`.
- **Threadgroup Reduction:** Inter-SIMD accumulation uses threadgroup memory `red[4][SG][16]`.
- **Dispatch Count:** Command encoder dispatch calls remain **1 per GEMV layer**.
- **Threadgroups per Dispatch:**

| Projection | Shape ($K \times N$) | Tiles ($N / 16$) | Baseline Grid | 4-Column Grid | Threadgroup Delta per Dispatch |
|---|---|---|---|---|---|
| **Fused Gate+Up** | $5376 \times (21504 \times 2)$ | $1344 + 1344 = 2688$ | $(tiles_a + tiles_b) / 2 = \mathbf{1{,}344}$ | $(tiles_a + tiles_b) / 4 = \mathbf{672}$ | **$-50\%$ threadgroups/dispatch** |
| **Down Projection** | $21504 \times 5376$ | $336$ | $336 \times 2 = \mathbf{672}$ (1col SK=2) | $(336 / 4) \times 2 = \mathbf{168}$ (4col SK=2) | **$-75\%$ threadgroups/dispatch** |

### 3.2 Matrix Partitioning & Reduction Mapping
- **Fused Gate+Up (`linear_gemv_ishizuki_k3_fused2_4col`):**
  - Partitioned across 672 threadgroups: `quads_a = 1344 / 4 = 336` for Gate (`packed_a` -> `y_a`), and `quads_b = 1344 / 4 = 336` for Up (`packed_b` -> `y_b`).
  - Switched via `const bool is_b = (tg >= quads_a);`. Both matrix streams share input activation vector $x$.
- **Down Projection (`linear_gemv_ishizuki_k3_colmajor_4col_sk2`):**
  - Grid: `(tiles_n / 4) * SK = (336 / 4) * 2 = 84 * 2 = 168` threadgroups.
  - Mapping: `tn = tg % quads_n; sk = tg / quads_n;`
  - K-range: `k_per_split = tiles_k / SK; k_start = sk * k_per_split; k_end = k_start + k_per_split;`
  - Epilogue write: for `lid < 64u`, `col_idx = lid / 16u; out_lane = lid % 16u; out_tn = tn0 + col_idx;`
    `y[sk * N + out_tn * 16u + out_lane] = sum;`
  - Downstream Layout Requirement: The written output layout must match the input expectation of `finalize_post_ffn_sk2_pipeline`.

---

## 4. Non-Goals & Restrictions

1. **No Quality Degradation:** Zero greedy token divergence against baseline across the 5 evaluation prompts.
2. **No KV Cache Quantization:** KV cache remains in exact native precision (fp16/bf16).
3. **No In-Place Modification of Baseline Weights:** `~/.kaplumba/models/Gxma-repacked` must remain completely untouched. Any experimental offline repacked layouts must reside in a separate duplicated directory (`~/.kaplumba/models/Gxma-repacked-v2`).
4. **Project Code Language Boundary:** Project-owned product, benchmark, probe, and repacker code must be pure Rust and MSL (`crates/engine/src/bin/...`). Existing shell orchestration such as `scripts/gpuq` and system utilities (`/usr/bin/time`, `sysctl`) are permitted. No Python in project code.
5. **No Untyped Blind Branching:** Kernel selection must use typed runtime configurations (`GemvDecodeKernelMode`) with observable dispatch telemetry and test-isolated counters.
6. **Strict GPU Concurrency Protection:** All testing and benchmarking must run through `scripts/gpuq` with single-process residency.

---

## 5. Requirements

### R0: Two-Stage Profiling Gate & Baseline Telemetry (T0a & T0b)
- **T0a (Observation):** Run unflagged baseline decode profiling under `KAPLUMBA_GPU_PROFILE=1` across at least **20 generated tokens** (discarding first 2 warmup tokens) with zero code modifications. Record active per-projection kernel trace and GPU execution times. Verify FFN GEMV constitutes $\ge 50\%$ of GPU decode kernel time (or records an independent $\ge 10\%$ micro-optimization opportunity).
- **T0b (Typed Baseline Mode):** Introduce `GemvDecodeKernelMode` (`Historical15TpsBaseline`, `CurrentProduction`, `Coalesced4Col`) across `crates/kernels/src/linear.rs`, `crates/kernels/src/lib.rs`, and `crates/engine/src/model.rs` with generation-tagged telemetry so baseline and candidate can be cleanly isolated in benchmarks.

### R1: Multi-Column Tile Coalesced GEMV for FFN Projections
Validate and wire `linear_gemv_ishizuki_k3_fused2_4col` (grid: 672) and implement `linear_gemv_ishizuki_k3_colmajor_4col_sk2` (grid: 168) in `crates/kernels/src/linear_repacked.metal`.
- Topology: 256 threads (`SG = 8`), `step = 16`, inter-SIMD reduction via `red[4][SG][16]`.
- **Toolchain Diagnostics & Latency Guardrail:** Compilation must complete without spill warnings where compiler diagnostics are supported. Where diagnostic tools (`xcrun metal`) are unavailable on the local OS, successful pipeline creation via the Metal runtime API and direct GPU-clock execution latency matching or improving upon baseline under identical conditions constitutes the operational acceptance guardrail.

### R2: Empirical Kernel-Shaped Vectorized Memory Experiment (uint4 Probe)
Before creating any offline model repacker:
- Implement a dedicated probe binary `crates/engine/examples/probe_uint4_load_gemv.rs` executing a **kernel-shaped load benchmark** on a synthetic $43.34\text{ MB}$ buffer ($21504 \times 5376 \times 3.0\text{ bpw} / 8 = 43{,}352{,}064\text{ bytes}$).
- Access pattern replicates exact EXL3 3 bpw ring-word unpacking, tile indexing, SIMD lane indirection, and Split-K stride (`step = 16`).
- Execute 50 interleaved A/B/A/B runs (10 warmup iterations discarded). Trimming of extreme top 2% and bottom 2% outliers is performed on the paired differences $\delta_i = t_{\text{scalar}}^{(i)} - t_{\text{uint4}}^{(i)}$. Zero differences are handled via standard Pratt/Wilcoxon procedure.
- Statistical Pass Condition: One-sided Wilcoxon signed-rank test on paired differences yields $p < 0.05$, and median paired relative difference $\frac{\text{median}(\delta)}{\text{median}(t_{\text{scalar}})} \ge 0.05$ (5%). If failed, vector repacking is terminated.

### R3: Operational Correctness Invariants
Across all decode positions in the 5 evaluation prompts:
1. **Greedy Token Invariant:** Generated token ID sequences are exactly equal element-by-element across all 5 prompts (§6.2).
2. **Logit Tolerance Invariant:**
   - Population: Evaluated across all decode positions; the top-100 token set is selected from reference logits via `top_k_indices(L_ref, 100)`.
   - Max absolute delta: $\max_{i \in [0, 262143]} |L_{\text{new}}[i] - L_{\text{ref}}[i]| \le 1.0 \times 10^{-2}$.
   - Relative delta on top-100 logits: $\max_{i \in \text{top\_k\_indices}(L_{\text{ref}}, 100)} \frac{|L_{\text{new}}[i] - L_{\text{ref}}[i]|}{\max(|L_{\text{ref}}[i]|, 1.0 \times 10^{-4})} \le 5.0 \times 10^{-3}$.
   - Top-1 argmax must match 100%: $\text{argmax}(L_{\text{new}}) == \text{argmax}(L_{\text{ref}})$.
   - **Top-5 Rank Preservation (Exact Equality):**
     $$\text{top\_k\_indices}(L_{\text{new}}, 5) == \text{top\_k\_indices}(L_{\text{ref}}, 5)$$
     where `top_k_indices(L, 5)` returns the strictly ordered 5-element array of indices with highest logits (0 through 4), with deterministic index tie-breaking.

### R4: RAII Telemetry Guard & EXL3 Fault-Injection Contract
- **Test Serialization:** Protect GPU integration tests using workspace mutex `static SERIAL: Mutex<()> = Mutex::new(())`.
- **RAII Telemetry Guard:** Wrap telemetry state in `GemvTelemetryGuard::begin(gen_id)`. The dispatch loop increments counters under the telemetry lock tagged with the active generation ID, and the guard restores previous state upon drop.
- **EXL3 Corruption Surface & Consumption Proof:** Implement an automated test in `crates/engine/tests/decode_18tps_bandwidth.rs` using a scoped in-memory fixture with corrupted packed ring words (`packed_a` / `packed_b`) fed into the active production dispatch path. The test must assert:
  1. Candidate dispatch count $> 0$ for the scoped generation ID (proving the candidate kernel ran and did not fall back).
  2. Logit delta $\max |L_{\text{corrupted}} - L_{\text{ref}}| > 1.0$ (proving the corruption propagated to output).
  3. Positive rejection: `assert!(verifier.validate(&corrupted_output, &reference_output).is_err())`.

### R5: Typed Configuration & Public Export Surface
Expose `GemvDecodeKernelMode` and telemetry methods in `crates/kernels/src/lib.rs`, `crates/kernels/src/linear.rs`, and `crates/engine/src/model.rs`:
- Supports `Historical15TpsBaseline`, `CurrentProduction`, `Coalesced4Col`, and `ExperimentalVec128`.
- Defaults to `CurrentProduction`.
- If an unsupported shape or unaligned dimension is encountered, it gracefully falls back to `CurrentProduction` with zero error and logged debug telemetry.

---

## 6. Acceptance Criteria

### 6.1 Performance Criteria
- **A1 (Throughput & Quantitative Dual Baseline):** Steady-state decode throughput over 64 generated tokens reaches **>= 18.0 tok/s** (median of 5 interleaved pairs: A B A B A B A B A B using `scripts/gpuq run -- ./target/release/kaplumba --metrics`) and strictly exceeds both baselines:
  $$\text{median}_{\text{4col}} \ge \max(\text{median}_{\text{HistoricalBaseline}}, \text{median}_{\text{CurrentProduction}}, 18.00\text{ tok/s})$$
- **A2 (Latency):** Steady-state per-token decode latency is **<= 55.55 ms/token**.
- **A3 (Effective Bandwidth Proxy):** Effective model streaming proxy reaches **>= 216.9 GB/s**.
- **A4 (Residency & Swap):** Maximum process physical footprint (**`phys_footprint`**) across all 5 fresh-process prompt executions remains **<= 13.5 GiB** with zero swap growth ($\text{swap\_used}_{\text{after}} - \text{swap\_used}_{\text{before}} == 0$).
- **A5 (Variance Control):** Candidate interquartile range (IQR) spread must not exceed baseline IQR by more than 15%.

### 6.2 Reproducible 5-Prompt Evaluation Suite
- **A6 (5-Prompt Evaluation Corpus):** Generated token ID sequences are exactly equal element-by-element across all 5 prompts tokenized at runtime:
  1. *Prompt 1 (Factual / Arithmetic):* `"What is 17 times 23?"` (`--max-new-tokens 16 --temperature 0`). Generated token ID sequence matches baseline element-by-element and decoded text contains `"391"`.
  2. *Prompt 2 (Standard Exposition):* `"Explain the theory of relativity."` (`--max-new-tokens 64 --temperature 0`). Generated token ID sequence matches baseline element-by-element.
  3. *Prompt 3 (Long Context Prefill & Decode):* 100 repetitions of `"Explain the theory of relativity. "` (`--max-new-tokens 64 --temperature 0`). Generated token ID sequence matches baseline element-by-element.
  4. *Prompt 4 (Code Generation):* `"Write a Rust function that reverses a singly linked list in place."` (`--max-new-tokens 64 --temperature 0`). Generated token ID sequence matches baseline element-by-element.
  5. *Prompt 5 (Repetitive Boundary Stress):* `"The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. "` (`--max-new-tokens 64 --temperature 0`). Generated token ID sequence matches baseline element-by-element.
- **A7 (Full Logit Bounds):** All generated decode positions satisfy:
  - $\max |L_{\text{new}} - L_{\text{ref}}| \le 1.0 \times 10^{-2}$.
  - Relative error on top-100 logits $\le 5.0 \times 10^{-3}$ with $\epsilon = 1.0 \times 10^{-4}$ evaluated on `top_k_indices(L_ref, 100)`.
  - Identical top-1 argmax and strictly identical top-5 token ID ranking: $\text{top\_k\_indices}(L_{\text{new}}, 5) == \text{top\_k\_indices}(L_{\text{ref}}, 5)$.
- **A8 (Observable Telemetry & Consumption Proof):** Unit tests assert candidate dispatch count $> 0$ for the scoped generation ID and output delta $> 1.0$ under corruption.
- **A9 (Permanent Fault-Injection Contract):** Positive verifier rejection test passes deterministically.

---

## 7. Open Questions

*(All critical technical questions resolved. Parameters and dispatch arithmetic verified directly against repository codebase).*
