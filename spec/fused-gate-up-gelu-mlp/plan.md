# Technical Plan: FFN Gate-Up GEMV & GELU Activation Fusion for Decode

## 1. Architectural Design & Data Flow

### Current Execution Path (Pre-Change)
1. Layer norm produces `scratch.normed`.
2. Input transform converts `scratch.normed` to `scratch.transformed`.
3. GEMV Fused2 kernel (`linear_gemv_ishizuki_k3_fused2_2col`) is dispatched:
   - Evaluates pairs of columns of Gate or Up.
   - Writes 21,504 raw floats of `raw_gate` to DRAM buffer `scratch.raw`.
   - Writes 21,504 raw floats of `raw_up` to DRAM buffer `scratch.raw_b`.
4. GPU synchronizes at command boundary.
5. `linear_finalize_gated_gelu_and_down_input_transform` is dispatched:
   - Reads 21,504 floats of `raw_gate` from DRAM.
   - Reads 21,504 floats of `raw_up` from DRAM.
   - Loads `gate_signs` and `up_signs`.
   - Performs Walsh transform `transform_simd` on gate and up.
   - Evaluates `half(gelu_tanh_value(g) * u) * down_input_signs`.
   - Performs Walsh transform `transform_simd` on down inputs.
   - Writes 21,504 halfs to DRAM buffer `scratch.transformed`.
6. GPU synchronizes at command boundary before `down_proj`.

### Fused Execution Path (Intended Change)
1. Layer norm produces `scratch.normed` and `scratch.transformed`.
2. Unified `linear_gemv_ishizuki_k3_fused2_co_gelu` kernel is dispatched:
   - Grid: 168 threadgroups of 256 threads (8 SIMD groups each).
   - Threadgroup `tgid` owns 128 output channels ($8 \text{ tiles} \times 16$).
   - SIMD group `sg` ($0..7$) computes tile `sg` of Gate and tile `sg` of Up over all $K=5376$ input elements using 4-lane `load_indexed_quad_words`.
   - SIMD reduction sums dot products across lanes into `red_gate[128]` and `red_up[128]` in threadgroup memory.
   - `threadgroup_barrier(mem_flags::mem_threadgroup)`.
   - Threads in the threadgroup read the 128 co-located Gate and Up sums from threadgroup memory.
   - Evaluates Walsh `transform_simd`, signs, `gelu_tanh_value(g) * u`, `down_input_signs`, and second Walsh `transform_simd`.
   - Writes directly to `down_transformed` in DRAM.
3. GPU proceeds directly to `down_proj` GEMV.

**Net Savings Per Step:**
- **60 kernel dispatches eliminated** per decode step.
- **10.3 MB/token of DRAM traffic eliminated** (eliminating 21,504 $\times$ 4 bytes $\times$ 2 writes + 21,504 $\times$ 4 bytes $\times$ 2 reads across 60 layers).
- **50% fewer DRAM word load instructions** in the inner loop via `load_indexed_quad_words`.

---

## 2. Kernel Interface & Mathematical Layout

```metal
kernel void linear_gemv_ishizuki_k3_fused2_co_gelu(
    const device ushort *packed_gate [[buffer(0)]],
    const device ushort *packed_up   [[buffer(1)]],
    const device half   *x           [[buffer(2)]],
    const device half   *gate_signs  [[buffer(3)]],
    const device half   *up_signs    [[buffer(4)]],
    const device half   *down_signs  [[buffer(5)]],
    device half         *transformed [[buffer(6)]],
    constant const uint *shape       [[buffer(7)]], // [K, N_gate, N_up, stride_x]
    uint lid  [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg  [[threadgroups_per_grid]])
```

- Threadgroup Shared Memory:
  - `threadgroup float red_g[128];`
  - `threadgroup float red_u[128];`
  (Total memory: $128 \times 4 \times 2 = 1024$ bytes, comfortably fitting L1 threadgroup storage).

- Inner K-loop:
  - `uint tk = 0u;`
  - Unrolled by 2 or 4 tiles of 16 ($tk \in 0..tiles\_k$).
  - Evaluates both Gate tile $tn = tgid \times 8 + sg$ and Up tile $tn = tgid \times 8 + sg$.
  - Uses `load_indexed_quad_words` on both column streams.

- Epilogue (evaluated by the threadgroup after barrier):
  ```metal
  if (lid < 32u) {
      const uint base = tgid * 128u + lid;
      float g0 = red_g[lid], g1 = red_g[lid + 32u], g2 = red_g[lid + 64u], g3 = red_g[lid + 96u];
      transform_simd(g0, g1, g2, g3, lid);
      g0 *= float(gate_signs[base]);
      g1 *= float(gate_signs[base + 32u]);
      g2 *= float(gate_signs[base + 64u]);
      g3 *= float(gate_signs[base + 96u]);

      float u0 = red_u[lid], u1 = red_u[lid + 32u], u2 = red_u[lid + 64u], u3 = red_u[lid + 96u];
      transform_simd(u0, u1, u2, u3, lid);
      u0 *= float(up_signs[base]);
      u1 *= float(up_signs[base + 32u]);
      u2 *= float(up_signs[base + 64u]);
      u3 *= float(up_signs[base + 96u]);

      float v0 = float(half(gelu_tanh_value(g0) * u0)) * float(down_signs[base]);
      float v1 = float(half(gelu_tanh_value(g1) * u1)) * float(down_signs[base + 32u]);
      float v2 = float(half(gelu_tanh_value(g2) * u2)) * float(down_signs[base + 64u]);
      float v3 = float(half(gelu_tanh_value(g3) * u3)) * float(down_signs[base + 96u]);
      transform_simd(v0, v1, v2, v3, lid);

      transformed[base] = half(v0);
      transformed[base + 32u] = half(v1);
      transformed[base + 64u] = half(v2);
      transformed[base + 96u] = half(v3);
  }
  ```

---

## 3. Touchpoints Across Files

1. **`crates/kernels/src/linear_repacked.metal`:**
   - Define `linear_gemv_ishizuki_k3_fused2_co_gelu`.
2. **`crates/kernels/src/linear.rs`:**
   - Add pipeline compilation for `linear_gemv_ishizuki_k3_fused2_co_gelu`.
   - Add `encode_gemv_fused2_mlp_co_gelu` method with Metal buffer bindings.
3. **`crates/engine/src/model.rs`:**
   - In `forward_layer`: check `decode && gate_up_share_input_signs && self.weights.gate_proj.permutation_mode == 1 && !env_flag("KAPLUMBA_NO_FUSED_MLP")`.
   - When true, dispatch `encode_gemv_fused2_mlp_co_gelu` directly and skip `finalize_gated_gelu_and_down_input_pipeline`.
4. **`crates/engine/tests/fused_mlp_co_gelu.rs`:**
   - Test harness dispatching both the pre-change baseline pipeline (separate GEMV + separate finalize) and the new candidate fused kernel.
   - Compares raw FP16 values in `transformed` across $K=5376, N=21504$.

---

## 4. Risks & Mitigations

- **Risk:** Numerical divergence from reordering math operations.
  - **Mitigation:** The epilogue uses the identical mathematical expression, variable types (`float` vs `half`), and `transform_simd` invocations as `linear.metal:1328-1362`.
- **Risk:** Hardware wave scheduling on non-multiples of 128.
  - **Mitigation:** In Gemma 4 31B, $N = 21504$, which is an exact multiple of 128 ($21504 / 128 = 168$). Bounds check `if (base >= N) return;` handles general cases.
- **Risk:** Regression if unexpected flags are passed.
  - **Mitigation:** `KAPLUMBA_NO_FUSED_MLP=1` immediately reverts execution to the existing separate dispatch path.

---

## 5. Requirement Mapping

- **R1 (Unified Kernel):** Handled in Task T1 (`linear_gemv_ishizuki_k3_fused2_co_gelu`).
- **R2 (Quad-Shuffle):** Handled in Task T1 (using `load_indexed_quad_words`).
- **R3 (Single-Split $SK=1$):** Handled in Task T1 (168 threadgroups of 256 threads).
- **R4 (Host Integration):** Handled in Task T2 (`linear.rs` and `model.rs`).
- **R5 (Unit Test & Sabotage):** Handled in Task T1 & T2 (`fused_mlp_co_gelu.rs`).
- **Acceptance Criteria ($\ge +3.0\text{ tok/s}$, 0 diffs):** Handled in Task T3.
