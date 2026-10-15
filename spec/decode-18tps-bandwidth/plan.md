# PLAN-DECODE-18TPS-BANDWIDTH: Microarchitecture & Technical Execution Plan

## 1. Technical Strategy & Profiling Gate (Phase 0)

### 1.1 Baseline Definition & Environment
- **Two Distinct Baseline Traces:**
  - `Historical15TpsBaseline`: Explicitly forces `linear_gemv_ishizuki_k3_fused2_2col` for gate/up, `linear_gemv_ishizuki_k3_colmajor_1col_sk2` for down, and `linear_gemv_ishizuki_k3_fused3_sk2` / `linear_gemv_ishizuki_k3_fused2_co` for attention.
  - `CurrentProduction`: The live unflagged dispatch trace observed in Task T0a (which may dispatch `fused2_co` for equal-dimension gate/up).
  - The acceptance criteria require candidate `Coalesced4Col` to beat both traces without regression.
- **Measurement Denominator:**
  - Denominator = **Total GPU decode kernel execution time** (accumulated GPU-clock intervals from `GpuProfile::stamp` across all model layers).
  - Numerator = Total GPU execution time of FFN GEMV command-buffer intervals (`encode_gemv_fused2_mlp` and `down_proj`).
  - Command buffer submission and CPU synchronization overhead outside the GPU timestamps are tracked separately.
- **Task T0 Sequencing:**
  - **Task T0a (Passive Observation):** Run unflagged baseline profiling over at least **20 generated tokens** (discarding first 2 warmup tokens) with zero code modifications. Record the live unflagged kernel trace and GPU timings.
  - **Task T0b (Typed Baseline Mode):** Introduce `GemvDecodeKernelMode` (`Historical15TpsBaseline`, `CurrentProduction`, `Coalesced4Col`) and telemetry before kernel changes.
- **Go / No-Go Gate Criteria:**
  - **Primary:** FFN GEMV GPU kernel time constitutes $\ge 50\%$ of total GPU decode kernel time across the steady-state tokens.
  - **Failure / Micro-Opportunity Path:** If FFN GEMV is $< 50\%$, proceed only if an isolated microbenchmark demonstrates an independent $\ge 10\%$ reduction in FFN GEMV kernel latency AND an integrated decode test demonstrates $\ge 0.8\text{ tok/s}$ end-to-end gain.
- **Dynamic Layer Derivation:**
  - Layer count is dynamically read from `model.config.num_hidden_layers` (expected 60 for Gemma 4 31B), not hardcoded.

---

## 2. Microarchitecture of 4-Column Split-K GEMV

### 2.1 Live Engine Topology (256 Threads, 8 SIMD Groups)
In `crates/kernels/src/linear_repacked.metal` (`linear_gemv_ishizuki_k3_fused2_2col` and `linear_gemv_ishizuki_k3_fused2_4col`):
- **Threadgroup Size:** 256 threads (`SG = 8` SIMD groups $\times 32$ lanes).
- **Column Tile Size:** 16 output rows per tile.
- **K-Loop Stride:** `step = SG * 2 = 16` tiles ($16 \times 16 = 256$ input channels per trip), with each SIMD group handling `tk = sg * 2`.
- **Threadgroup Reduction:** Inter-SIMD accumulation uses threadgroup memory `red[4][SG][16]`.
- **Dispatch Count:** Command encoder dispatch calls remain **1 per GEMV layer**.
- **Threadgroups per Dispatch:**
  - Fused Gate+Up: $(1344 + 1344) / 4 = \mathbf{672\text{ threadgroups/dispatch}}$ (down from 1,344).
  - Standalone Down: $(336 / 4) \times 2 = \mathbf{168\text{ threadgroups/dispatch}}$ (down from 672 in 1col SK=2).

### 2.2 Fused Gate/Up Matrix Mapping
In `linear_gemv_ishizuki_k3_fused2_4col`:
- `quads_a = tiles_a / 4 = 1344 / 4 = 336` threadgroups compute 4 column tiles of Gate (`packed_a` -> `y_a`).
- `quads_b = tiles_b / 4 = 1344 / 4 = 336` threadgroups compute 4 column tiles of Up (`packed_b` -> `y_b`).
- Switched via `const bool is_b = (tg >= quads_a);`. Both matrix streams share input activation vector $x$.

### 2.3 Down-Projection 4-Column Split-K=2 Contract & Layout Requirement
In `linear_gemv_ishizuki_k3_colmajor_4col_sk2`:
```metal
kernel void linear_gemv_ishizuki_k3_colmajor_4col_sk2(
    const device ushort *packed [[buffer(0)]],
    const device half   *x      [[buffer(1)]],
    device float        *y      [[buffer(2)]],
    constant const uint *shape  [[buffer(3)]], // [K, N]
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg  [[threadgroups_per_grid]])
```
- **Grid Size:** `total_groups = (tiles_n / 4) * SK = (336 / 4) * 2 = 84 * 2 = 168` threadgroups.
- **Mapping:**
  - `const uint quads_n = tiles_n / 4u;`
  - `const uint tn = tg % quads_n;`
  - `const uint sk = tg / quads_n;`
  - `const uint tn0 = tn * 4u;`
- **K Partitioning:**
  - `const uint k_per_split = tiles_k / SK;`
  - `const uint k_start = sk * k_per_split;`
  - `const uint k_end = k_start + k_per_split;`
  - `const uint step = SG * 2u;`
  - `const uint k_unroll_end = k_start + ((k_end - k_start) / step) * step;`
- **Threadgroup Reduction & Epilogue Write:**
  - Shared memory: `threadgroup float red[4][SG][16];`
  - Epilogue reduction (`lid < 64u`):
    ```metal
    if (lid < 64u) {
        const uint col_idx = lid / 16u;
        const uint out_lane = lid % 16u;
        float sum = 0.0f;
        for (int g = 0; g < SG; ++g) {
            sum += red[col_idx][g][out_lane];
        }
        const uint out_tn = tn0 + col_idx;
        y[sk * N + out_tn * 16u + out_lane] = sum;
    }
    ```
- **Consumer Layout Requirement:**
  - The downstream `finalize_post_ffn_sk2_pipeline` expects Split-K partials at offset `sk * N` for $sk \in \{0, 1\}$.
  - The written elements `sk * N + (tn0 + col_idx) * 16 + out_lane` must populate the full contiguous range $[sk \cdot N, (sk+1) \cdot N - 1]$.
  - Task T1 requires an integration unit test asserting that `finalize_post_ffn_sk2_pipeline` reduces this output correctly.

### 2.4 Compiler Diagnostics & Toolchain Fallback
- Where `xcrun metal` diagnostics are unsupported on the local environment, register spill diagnostics cannot be obtained directly.
- In this case, the operational acceptance criteria are:
  1. Successful pipeline state creation via the runtime Metal API (`device.new_library_with_source`).
  2. Measured GPU kernel execution latency on hardware under identical dispatch and synchronization conditions matches or improves upon baseline.

---

## 3. Empirical Kernel-Shaped Vectorized Memory Experiment (uint4 Probe)

Before creating any offline model repacker:
1. **Dedicated Probe Binary:** `crates/engine/examples/probe_uint4_load_gemv.rs`
   - Invocation: `cargo run --release --example probe_uint4_load_gemv`
2. **Buffer Dimensions & Kernel-Shaped Access Pattern:**
   - Evaluates on a synthetic **$43.34\text{ MB}$** buffer ($21504 \times 5376 \times 3.0\text{ bpw} / 8 = 43{,}352{,}064\text{ bytes}$), exactly matching the byte size of a single EXL3 3 bpw FFN weight matrix.
   - Replicates exact EXL3 3 bpw ring-word unpacking, tile indexing, SIMD lane indirection, and Split-K stride (`step = 16`).
   - Compares 16-byte aligned `uint4` memory loads against scalar 32-bit `uint` loads.
3. **Statistical Protocol:**
   - 50 interleaved A/B/A/B runs (10 warmup iterations discarded).
   - Paired differences: $\delta_i = t_{\text{scalar}}^{(i)} - t_{\text{uint4}}^{(i)}$.
   - Trimming: discard top 2% and bottom 2% extreme paired difference outliers. Zero differences handled via standard Pratt tie procedure.
   - Pass Condition: One-sided Wilcoxon signed-rank test on paired differences yields $p < 0.05$, and median paired relative difference $\frac{\text{median}(\delta)}{\text{median}(t_{\text{scalar}})} \ge 0.05$ (5%).
   - If failed: Terminate vector repacking sub-path and preserve the existing model layout.

---

## 4. RAII Telemetry Guard & EXL3 Fault Injection

### 4.1 Telemetry Architecture & Serialization
- GPU integration tests in `crates/engine/tests/decode_18tps_bandwidth.rs` are protected by a local mutex:
  ```rust
  static SERIAL: Mutex<()> = Mutex::new(());
  ```
- Telemetry state is managed via an RAII guard ensuring cleanup on panic/failure:
  ```rust
  pub struct GemvTelemetryGuard {
      generation_id: u64,
  }

  impl GemvTelemetryGuard {
      pub fn begin(generation_id: u64) -> Self {
          // Sets active generation ID and returns RAII guard
      }
  }

  impl Drop for GemvTelemetryGuard {
      fn drop(&mut self) {
          // Restores previous generation ID and cleans up telemetry
      }
  }
  ```
- **Dispatch Tagging Contract:**
  Every GEMV dispatch in `linear.rs` / `model.rs` locks the telemetry state, reads the active `generation_id`, and increments the counter for `(active_generation_id, dispatched_mode)` atomically.
- Public methods exposed in `crates/kernels/src/lib.rs` and `crates/kernels/src/linear.rs`:
  ```rust
  pub enum GemvDecodeKernelMode {
      Historical15TpsBaseline,
      CurrentProduction,
      Coalesced4Col,
      ExperimentalVec128,
  }
  pub fn gemv_dispatch_count_for_generation(gen_id: u64, mode: GemvDecodeKernelMode) -> u64;
  pub fn reset_gemv_dispatch_telemetry();
  ```

### 4.2 Positive EXL3 Fault-Injection Contract & Consumption Proof
- The repacked format stores weights as packed ring words (`const device ushort *packed_a`, `packed_b`).
- In `crates/engine/tests/decode_18tps_bandwidth.rs`, a scoped in-memory fixture with corrupted packed ring words (`packed_a` / `packed_b`) is fed into the active production dispatch path.
- The test asserts:
  1. Candidate dispatch count $> 0$ for the scoped generation ID (proving the candidate kernel ran and did not fall back).
  2. Logit delta $\max |L_{\text{corrupted}} - L_{\text{ref}}| > 1.0$ (proving the corruption was consumed and propagated to output).
  3. Positive rejection: `assert!(verifier.validate(&corrupted_output, &reference_output).is_err())`.

---

## 5. Reproducible 5-Prompt Evaluation Suite

All evaluation prompts are tokenized at runtime, and generated token ID sequences must match baseline element-by-element:

1. **Prompt 1 (Factual / Arithmetic):**
   - Text: `"What is 17 times 23?"`
   - Settings: `--max-new-tokens 16 --temperature 0`
   - Assertions: Token ID sequence matches baseline element-by-element; decoded text contains `"391"`.
2. **Prompt 2 (Standard Text Exposition):**
   - Text: `"Explain the theory of relativity."`
   - Settings: `--max-new-tokens 64 --temperature 0`
   - Assertions: 64 decode token IDs match baseline element-by-element.
3. **Prompt 3 (Long Context Prefill & Decode):**
   - Text: 100 repetitions of `"Explain the theory of relativity. "`
   - Settings: `--max-new-tokens 64 --temperature 0`
   - Assertions: 64 decode token IDs match baseline element-by-element.
4. **Prompt 4 (Code Generation):**
   - Text: `"Write a Rust function that reverses a singly linked list in place."`
   - Settings: `--max-new-tokens 64 --temperature 0`
   - Assertions: 64 decode token IDs match baseline element-by-element.
5. **Prompt 5 (Repetitive Boundary Stress):**
   - Text: `"The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. "`
   - Settings: `--max-new-tokens 64 --temperature 0`
   - Assertions: 64 decode token IDs match baseline element-by-element.

---

## 6. Logit Comparison Population & Bounds

- **Evaluation Positions:** Evaluated across all decode positions only.
- **Top-100 Population:** Selected from reference logits via `top_k_indices(L_ref, 100)`.
- **Tolerances:**
  - Absolute error: $\max_{i \in [0, 262143]} |L_{\text{new}}[i] - L_{\text{ref}}[i]| \le 1.0 \times 10^{-2}$.
  - Relative error: $\max_{i \in \text{top\_k\_indices}(L_{\text{ref}}, 100)} \frac{|L_{\text{new}}[i] - L_{\text{ref}}[i]|}{\max(|L_{\text{ref}}[i]|, 1.0 \times 10^{-4})} \le 5.0 \times 10^{-3}$.
  - Identical top-1 argmax across all positions.
  - **Top-5 Rank Preservation (Exact Equality):**
    $$\text{top\_k\_indices}(L_{\text{new}}, 5) == \text{top\_k\_indices}(L_{\text{ref}}, 5)$$
    where `top_k_indices(L, 5)` returns the strictly ordered 5-element array of indices with highest logits (0 through 4), with deterministic index tie-breaking.

---

## 7. Interleaved A/B Benchmarking & Physical Memory Protocol

- **Benchmark Execution:** 5 interleaved pairs (A B A B A B A B A B) using `scripts/gpuq run -- /usr/bin/time -l ./target/release/kaplumba --metrics`.
- **Exclusions:** Prefill time and initial warmup allocations are excluded from steady-state decode throughput.
- **Reporting:** Report median, min, max, and IQR for both baseline and candidate.
- **Variance Acceptance:** Candidate IQR spread must not exceed baseline IQR by more than 15%.
- **Memory Acceptance:** Evaluated across all 5 fresh-process prompt executions: maximum `phys_footprint` must remain **<= 13.5 GiB**, with numeric swap comparison showing $\text{swap\_used}_{\text{after}} - \text{swap\_used}_{\text{before}} == 0$.

---

## 8. Requirement to Task Mapping

- **R0 (Profiling Gate):** -> Tasks T0a, T0b
- **R1 (4-Column Coalesced Kernel):** -> Tasks T1, T2, T3
- **R2 (Vectorized uint4 Empirical Probe):** -> Task T5
- **R3 (Operational Correctness Invariants):** -> Tasks T2, T4, T7
- **R4 (RAII Telemetry & Fault Injection):** -> Tasks T2, T6
- **R5 (Typed Configuration & Fallback Safety):** -> Tasks T0b, T1, T3, T4
