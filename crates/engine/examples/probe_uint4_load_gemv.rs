//! Empirical Kernel-Shaped Vectorized Memory Experiment (uint4 Probe)
//!
//! Evaluates 16-byte aligned `uint4` loads vs scalar 32-bit `uint` loads
//! on a synthetic 43.34 MB buffer ($21504 \times 5376 \times 3.0\text{ bpw} / 8 = 43{,}352{,}064\text{ bytes}$)
//! mimicking EXL3 3 bpw ring-word unpacking and Split-K stride across 50 interleaved runs (10 warmup).
//! Evaluates Wilcoxon signed-rank test and relative difference decision gate.

use std::time::Instant;
use metal::{Device, MTLResourceOptions, MTLSize};

const BUFFER_BYTES: usize = 43_352_064; // 43.35 MB (N=5376, K=21504, 3 bpw)
const IN_FEATURES: usize = 21504;
const OUT_FEATURES: usize = 5376;

const METAL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline float decode_state_mcg(uint value) {
    value = value * 0xCBAC1FEDu;
    value = 0x3b603b60u ^ (value & 0x8fff8fffu);
    half2 h = as_type<half2>(value);
    return float(h.x + h.y);
}

static inline uint extract_state_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, uint i) {
    const uint A_hi = (wa << sh0) | (wb >> rsh0);
    const uint A_lo = wb << sh0;
    if (i < 6u) return (A_hi >> (16u - 3u * i)) & 0xffffu;
    if (i == 6u) return ((A_hi << 2u) | (A_lo >> 30u)) & 0xffffu;
    return ((A_hi << 5u) | (A_lo >> 27u)) & 0xffffu;
}

static inline void extract_v_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8]) {
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        v[i] = decode_state_mcg(extract_state_mcg_32(wa, wb, sh0, rsh0, i));
    }
}

// 1. Scalar Load Kernel: Reads 32-bit uint words
kernel void probe_gemv_scalar_load(
    const device uint *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]])
{
    constexpr uint WORDS = 24u;
    constexpr uint RING = 256u * 3u;
    const uint K = shape[0];
    const uint N = shape[1];
    const uint tiles_k = K / 16u;
    const uint quads_n = (N / 16u) / 4u;
    constexpr int SG = 8;
    constexpr uint SK = 2u;
    threadgroup float red[4][SG][16];
    const uint r0 = (lane % 4u) * 2u;

    const uint lo0 = (lane * 8u + 1u) * 3u + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint rsh0 = 32u - sh0;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    const uint total_groups = quads_n * SK;
    for (uint tg = tgid; tg < total_groups; tg += ntg) {
        const uint quad_idx = tg % quads_n;
        const uint sk = tg / quads_n;

        const uint k_per_split = tiles_k / SK;
        const uint k_start = sk * k_per_split;
        const uint k_end = k_start + k_per_split;

        const uint tn0 = quad_idx * 4u;
        const uint tn1 = tn0 + 1u;
        const uint tn2 = tn0 + 2u;
        const uint tn3 = tn0 + 3u;

        float acc0_0 = 0.0f, acc0_1 = 0.0f;
        float acc1_0 = 0.0f, acc1_1 = 0.0f;
        float acc2_0 = 0.0f, acc2_1 = 0.0f;
        float acc3_0 = 0.0f, acc3_1 = 0.0f;

        const device uint *col0 = packed + tn0 * (tiles_k * WORDS);
        const device uint *col1 = packed + tn1 * (tiles_k * WORDS);
        const device uint *col2 = packed + tn2 * (tiles_k * WORDS);
        const device uint *col3 = packed + tn3 * (tiles_k * WORDS);
        const uint stride = WORDS;

        const uint step = SG * 2u;
        const uint k_unroll_end = k_start + ((k_end - k_start) / step) * step;

        uint tk = k_start + sg * 2u;
        for (; tk < k_unroll_end; tk += step) {
            const device half *xr0 = x + (tk + 0u) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);
            const device half *xr1 = x + (tk + 1u) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint *t0_0 = col0 + (tk + 0u) * stride;
            const device uint *t1_0 = col0 + (tk + 1u) * stride;
            const device uint *t0_1 = col1 + (tk + 0u) * stride;
            const device uint *t1_1 = col1 + (tk + 1u) * stride;
            const device uint *t0_2 = col2 + (tk + 0u) * stride;
            const device uint *t1_2 = col2 + (tk + 1u) * stride;
            const device uint *t0_3 = col3 + (tk + 0u) * stride;
            const device uint *t1_3 = col3 + (tk + 1u) * stride;

            float v[8];

            const uint w0_0_0 = t0_0[j0], w0_0_1 = t0_0[j1];
            const uint w1_0_0 = t1_0[j0], w1_0_1 = t1_0[j1];
            const uint w0_1_0 = t0_1[j0], w0_1_1 = t0_1[j1];
            const uint w1_1_0 = t1_1[j0], w1_1_1 = t1_1[j1];
            const uint w0_2_0 = t0_2[j0], w0_2_1 = t0_2[j1];
            const uint w1_2_0 = t1_2[j0], w1_2_1 = t1_2[j1];
            const uint w0_3_0 = t0_3[j0], w0_3_1 = t0_3[j1];
            const uint w1_3_0 = t1_3[j0], w1_3_1 = t1_3[j1];

            extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);
            acc0_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc0_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            extract_v_mcg_32(w1_0_0, w1_0_1, sh0, rsh0, v);
            acc0_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc0_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

            extract_v_mcg_32(w0_1_0, w0_1_1, sh0, rsh0, v);
            acc1_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            extract_v_mcg_32(w1_1_0, w1_1_1, sh0, rsh0, v);
            acc1_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

            extract_v_mcg_32(w0_2_0, w0_2_1, sh0, rsh0, v);
            acc2_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc2_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            extract_v_mcg_32(w1_2_0, w1_2_1, sh0, rsh0, v);
            acc2_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc2_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

            extract_v_mcg_32(w0_3_0, w0_3_1, sh0, rsh0, v);
            acc3_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc3_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            extract_v_mcg_32(w1_3_0, w1_3_1, sh0, rsh0, v);
            acc3_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc3_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
        }

        acc0_0 += simd_shuffle_xor(acc0_0, 1u); acc0_0 += simd_shuffle_xor(acc0_0, 2u);
        acc0_1 += simd_shuffle_xor(acc0_1, 1u); acc0_1 += simd_shuffle_xor(acc0_1, 2u);
        acc1_0 += simd_shuffle_xor(acc1_0, 1u); acc1_0 += simd_shuffle_xor(acc1_0, 2u);
        acc1_1 += simd_shuffle_xor(acc1_1, 1u); acc1_1 += simd_shuffle_xor(acc1_1, 2u);
        acc2_0 += simd_shuffle_xor(acc2_0, 1u); acc2_0 += simd_shuffle_xor(acc2_0, 2u);
        acc2_1 += simd_shuffle_xor(acc2_1, 1u); acc2_1 += simd_shuffle_xor(acc2_1, 2u);
        acc3_0 += simd_shuffle_xor(acc3_0, 1u); acc3_0 += simd_shuffle_xor(acc3_0, 2u);
        acc3_1 += simd_shuffle_xor(acc3_1, 1u); acc3_1 += simd_shuffle_xor(acc3_1, 2u);

        if (lane % 4u == 0u) {
            red[0][sg][lane / 4u] = acc0_0; red[0][sg][lane / 4u + 8u] = acc0_1;
            red[1][sg][lane / 4u] = acc1_0; red[1][sg][lane / 4u + 8u] = acc1_1;
            red[2][sg][lane / 4u] = acc2_0; red[2][sg][lane / 4u + 8u] = acc2_1;
            red[3][sg][lane / 4u] = acc3_0; red[3][sg][lane / 4u + 8u] = acc3_1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 16u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int g = 0; g < SG; ++g) {
                s0 += red[0][g][lid]; s1 += red[1][g][lid];
                s2 += red[2][g][lid]; s3 += red[3][g][lid];
            }
            y[sk * N + tn0 * 16u + lid] = s0;
            y[sk * N + tn1 * 16u + lid] = s1;
            y[sk * N + tn2 * 16u + lid] = s2;
            y[sk * N + tn3 * 16u + lid] = s3;
        }
    }
}

// 2. Vectorized 128-bit uint4 Load Kernel: Reads 16-byte aligned uint4 quad words
kernel void probe_gemv_uint4_load(
    const device uint4 *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]])
{
    constexpr uint WORDS = 24u;
    constexpr uint VEC_WORDS = WORDS / 4u; // 6 uint4 per tile
    constexpr uint RING = 256u * 3u;
    const uint K = shape[0];
    const uint N = shape[1];
    const uint tiles_k = K / 16u;
    const uint quads_n = (N / 16u) / 4u;
    constexpr int SG = 8;
    constexpr uint SK = 2u;
    threadgroup float red[4][SG][16];
    const uint r0 = (lane % 4u) * 2u;

    const uint lo0 = (lane * 8u + 1u) * 3u + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint rsh0 = 32u - sh0;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    const uint v_idx0 = j0 / 4u;
    const uint v_sub0 = j0 % 4u;
    const uint v_idx1 = j1 / 4u;
    const uint v_sub1 = j1 % 4u;

    const uint total_groups = quads_n * SK;
    for (uint tg = tgid; tg < total_groups; tg += ntg) {
        const uint quad_idx = tg % quads_n;
        const uint sk = tg / quads_n;

        const uint k_per_split = tiles_k / SK;
        const uint k_start = sk * k_per_split;
        const uint k_end = k_start + k_per_split;

        const uint tn0 = quad_idx * 4u;
        const uint tn1 = tn0 + 1u;
        const uint tn2 = tn0 + 2u;
        const uint tn3 = tn0 + 3u;

        float acc0_0 = 0.0f, acc0_1 = 0.0f;
        float acc1_0 = 0.0f, acc1_1 = 0.0f;
        float acc2_0 = 0.0f, acc2_1 = 0.0f;
        float acc3_0 = 0.0f, acc3_1 = 0.0f;

        const device uint4 *col0 = packed + tn0 * (tiles_k * VEC_WORDS);
        const device uint4 *col1 = packed + tn1 * (tiles_k * VEC_WORDS);
        const device uint4 *col2 = packed + tn2 * (tiles_k * VEC_WORDS);
        const device uint4 *col3 = packed + tn3 * (tiles_k * VEC_WORDS);
        const uint stride = VEC_WORDS;

        const uint step = SG * 2u;
        const uint k_unroll_end = k_start + ((k_end - k_start) / step) * step;

        uint tk = k_start + sg * 2u;
        for (; tk < k_unroll_end; tk += step) {
            const device half *xr0 = x + (tk + 0u) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);
            const device half *xr1 = x + (tk + 1u) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint4 *t0_0 = col0 + (tk + 0u) * stride;
            const device uint4 *t1_0 = col0 + (tk + 1u) * stride;
            const device uint4 *t0_1 = col1 + (tk + 0u) * stride;
            const device uint4 *t1_1 = col1 + (tk + 1u) * stride;
            const device uint4 *t0_2 = col2 + (tk + 0u) * stride;
            const device uint4 *t1_2 = col2 + (tk + 1u) * stride;
            const device uint4 *t0_3 = col3 + (tk + 0u) * stride;
            const device uint4 *t1_3 = col3 + (tk + 1u) * stride;

            float v[8];

            // 128-bit vector loads
            const uint4 v0_0_a = t0_0[v_idx0]; const uint4 v0_0_b = (v_idx0 == v_idx1) ? v0_0_a : t0_0[v_idx1];
            const uint4 v1_0_a = t1_0[v_idx0]; const uint4 v1_0_b = (v_idx0 == v_idx1) ? v1_0_a : t1_0[v_idx1];
            const uint4 v0_1_a = t0_1[v_idx0]; const uint4 v0_1_b = (v_idx0 == v_idx1) ? v0_1_a : t0_1[v_idx1];
            const uint4 v1_1_a = t1_1[v_idx0]; const uint4 v1_1_b = (v_idx0 == v_idx1) ? v1_1_a : t1_1[v_idx1];
            const uint4 v0_2_a = t0_2[v_idx0]; const uint4 v0_2_b = (v_idx0 == v_idx1) ? v0_2_a : t0_2[v_idx1];
            const uint4 v1_2_a = t1_2[v_idx0]; const uint4 v1_2_b = (v_idx0 == v_idx1) ? v1_2_a : t1_2[v_idx1];
            const uint4 v0_3_a = t0_3[v_idx0]; const uint4 v0_3_b = (v_idx0 == v_idx1) ? v0_3_a : t0_3[v_idx1];
            const uint4 v1_3_a = t1_3[v_idx0]; const uint4 v1_3_b = (v_idx0 == v_idx1) ? v1_3_a : t1_3[v_idx1];

            const uint w0_0_0 = v0_0_a[v_sub0], w0_0_1 = v0_0_b[v_sub1];
            const uint w1_0_0 = v1_0_a[v_sub0], w1_0_1 = v1_0_b[v_sub1];
            const uint w0_1_0 = v0_1_a[v_sub0], w0_1_1 = v0_1_b[v_sub1];
            const uint w1_1_0 = v1_1_a[v_sub0], w1_1_1 = v1_1_b[v_sub1];
            const uint w0_2_0 = v0_2_a[v_sub0], w0_2_1 = v0_2_b[v_sub1];
            const uint w1_2_0 = v1_2_a[v_sub0], w1_2_1 = v1_2_b[v_sub1];
            const uint w0_3_0 = v0_3_a[v_sub0], w0_3_1 = v0_3_b[v_sub1];
            const uint w1_3_0 = v1_3_a[v_sub0], w1_3_1 = v1_3_b[v_sub1];

            extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);
            acc0_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc0_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            extract_v_mcg_32(w1_0_0, w1_0_1, sh0, rsh0, v);
            acc0_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc0_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

            extract_v_mcg_32(w0_1_0, w0_1_1, sh0, rsh0, v);
            acc1_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            extract_v_mcg_32(w1_1_0, w1_1_1, sh0, rsh0, v);
            acc1_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

            extract_v_mcg_32(w0_2_0, w0_2_1, sh0, rsh0, v);
            acc2_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc2_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            extract_v_mcg_32(w1_2_0, w1_2_1, sh0, rsh0, v);
            acc2_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc2_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

            extract_v_mcg_32(w0_3_0, w0_3_1, sh0, rsh0, v);
            acc3_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc3_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            extract_v_mcg_32(w1_3_0, w1_3_1, sh0, rsh0, v);
            acc3_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc3_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
        }

        acc0_0 += simd_shuffle_xor(acc0_0, 1u); acc0_0 += simd_shuffle_xor(acc0_0, 2u);
        acc0_1 += simd_shuffle_xor(acc0_1, 1u); acc0_1 += simd_shuffle_xor(acc0_1, 2u);
        acc1_0 += simd_shuffle_xor(acc1_0, 1u); acc1_0 += simd_shuffle_xor(acc1_0, 2u);
        acc1_1 += simd_shuffle_xor(acc1_1, 1u); acc1_1 += simd_shuffle_xor(acc1_1, 2u);
        acc2_0 += simd_shuffle_xor(acc2_0, 1u); acc2_0 += simd_shuffle_xor(acc2_0, 2u);
        acc2_1 += simd_shuffle_xor(acc2_1, 1u); acc2_1 += simd_shuffle_xor(acc2_1, 2u);
        acc3_0 += simd_shuffle_xor(acc3_0, 1u); acc3_0 += simd_shuffle_xor(acc3_0, 2u);
        acc3_1 += simd_shuffle_xor(acc3_1, 1u); acc3_1 += simd_shuffle_xor(acc3_1, 2u);

        if (lane % 4u == 0u) {
            red[0][sg][lane / 4u] = acc0_0; red[0][sg][lane / 4u + 8u] = acc0_1;
            red[1][sg][lane / 4u] = acc1_0; red[1][sg][lane / 4u + 8u] = acc1_1;
            red[2][sg][lane / 4u] = acc2_0; red[2][sg][lane / 4u + 8u] = acc2_1;
            red[3][sg][lane / 4u] = acc3_0; red[3][sg][lane / 4u + 8u] = acc3_1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 16u) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int g = 0; g < SG; ++g) {
                s0 += red[0][g][lid]; s1 += red[1][g][lid];
                s2 += red[2][g][lid]; s3 += red[3][g][lid];
            }
            y[sk * N + tn0 * 16u + lid] = s0;
            y[sk * N + tn1 * 16u + lid] = s1;
            y[sk * N + tn2 * 16u + lid] = s2;
            y[sk * N + tn3 * 16u + lid] = s3;
        }
    }
}
"#;

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// One-sided Wilcoxon signed-rank test for paired differences.
/// Tests H0: median(delta) <= 0 vs H1: median(delta) > 0 (scalar is slower than uint4).
fn wilcoxon_signed_rank_test(deltas: &[f64]) -> (f64, f64) {
    let mut non_zero: Vec<f64> = deltas.iter().copied().filter(|&d| d.abs() > 1e-9).collect();
    let n = non_zero.len();
    if n < 5 {
        return (0.0, 1.0);
    }

    // Sort by absolute value
    non_zero.sort_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap());

    // Assign ranks with average rank for ties
    let mut ranks = vec![0.0f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j < n && (non_zero[j].abs() - non_zero[i].abs()).abs() < 1e-9 {
            j += 1;
        }
        let avg_rank = (i + 1 + j) as f64 / 2.0;
        for k in i..j {
            ranks[k] = avg_rank;
        }
        i = j;
    }

    let mut w_plus = 0.0f64;
    for k in 0..n {
        if non_zero[k] > 0.0 {
            w_plus += ranks[k];
        }
    }

    let nf = n as f64;
    let mean_w = nf * (nf + 1.0) / 4.0;
    let var_w = nf * (nf + 1.0) * (2.0 * nf + 1.0) / 24.0;
    let std_w = var_w.sqrt();

    // Continuity correction
    let z = (w_plus - mean_w - 0.5) / std_w;

    // Normal CDF approximation for one-sided p-value
    let p_value = 0.5 * (1.0 - libm_erf(z / std::f64::consts::SQRT_2));

    (w_plus, p_value)
}

fn libm_erf(x: f64) -> f64 {
    // Horner approximation for erf(x)
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let p = 0.3275911;

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let abs_x = x.abs();
    let t = 1.0 / (1.0 + p * abs_x);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-abs_x * abs_x).exp();
    sign * y
}

fn main() {
    println!("=== Task T5: Empirical Kernel-Shaped Vectorized Memory Experiment (uint4 Probe) ===");
    println!("Allocating synthetic 43.34 MB EXL3 3bpw weight buffer ({} bytes)...", BUFFER_BYTES);

    let device = Device::system_default().expect("no Metal device");
    let queue = device.new_command_queue();

    let compile_options = metal::CompileOptions::new();
    let library = device
        .new_library_with_source(METAL_SOURCE, &compile_options)
        .expect("failed to compile probe Metal library");

    let pipe_scalar = library
        .get_function("probe_gemv_scalar_load", None)
        .map(|f| device.new_compute_pipeline_state_with_function(&f).unwrap())
        .expect("probe_gemv_scalar_load pipeline");

    let pipe_uint4 = library
        .get_function("probe_gemv_uint4_load", None)
        .map(|f| device.new_compute_pipeline_state_with_function(&f).unwrap())
        .expect("probe_gemv_uint4_load pipeline");

    let buf_weights = device.new_buffer(BUFFER_BYTES as u64, MTLResourceOptions::StorageModeShared);
    let buf_x = device.new_buffer((IN_FEATURES * 2) as u64, MTLResourceOptions::StorageModeShared);
    let buf_y = device.new_buffer((2 * OUT_FEATURES * 4) as u64, MTLResourceOptions::StorageModeShared);

    let shape = [IN_FEATURES as u32, OUT_FEATURES as u32];
    let buf_shape = device.new_buffer_with_data(
        shape.as_ptr() as *const std::ffi::c_void,
        8,
        MTLResourceOptions::StorageModeShared,
    );

    let total_groups = ((OUT_FEATURES / 16) / 4) * 2; // 168 groups
    let grid_size = MTLSize::new((total_groups * 256) as u64, 1, 1);
    let tg_size = MTLSize::new(256, 1, 1);

    let run_kernel = |pipe: &metal::ComputePipelineState| -> f64 {
        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&buf_weights), 0);
        enc.set_buffer(1, Some(&buf_x), 0);
        enc.set_buffer(2, Some(&buf_y), 0);
        enc.set_buffer(3, Some(&buf_shape), 0);
        enc.dispatch_threads(grid_size, tg_size);
        enc.end_encoding();

        let start = Instant::now();
        cmd.commit();
        cmd.wait_until_completed();
        let elapsed = start.elapsed();
        elapsed.as_secs_f64() * 1000.0 // ms
    };

    println!("Warming up GPU execution across 10 iterations...");
    for _ in 0..10 {
        run_kernel(&pipe_scalar);
        run_kernel(&pipe_uint4);
    }

    println!("Executing 50 interleaved paired runs (Scalar vs uint4)...");
    let mut t_scalar_vec = Vec::with_capacity(50);
    let mut t_uint4_vec = Vec::with_capacity(50);
    let mut paired_deltas = Vec::with_capacity(50);

    for run in 0..50 {
        // Interleaved A/B
        let (ts, tu) = if run % 2 == 0 {
            let s = run_kernel(&pipe_scalar);
            let u = run_kernel(&pipe_uint4);
            (s, u)
        } else {
            let u = run_kernel(&pipe_uint4);
            let s = run_kernel(&pipe_scalar);
            (s, u)
        };
        t_scalar_vec.push(ts);
        t_uint4_vec.push(tu);
        paired_deltas.push(ts - tu);
    }

    // Trimming: discard top 2% and bottom 2% extreme paired difference outliers (1 lowest, 1 highest)
    paired_deltas.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let trimmed_deltas = &paired_deltas[1..49];

    let med_scalar = median(t_scalar_vec.clone());
    let med_uint4 = median(t_uint4_vec.clone());
    let med_delta = median(trimmed_deltas.to_vec());
    let rel_diff = med_delta / med_scalar;

    let (w_stat, p_value) = wilcoxon_signed_rank_test(trimmed_deltas);

    println!("\n=== Statistical Results ===");
    println!("Median Scalar Latency:   {:.3} ms", med_scalar);
    println!("Median uint4 Latency:    {:.3} ms", med_uint4);
    println!("Median Paired Delta:     {:.3} ms", med_delta);
    println!("Relative Difference:    {:.2}%", rel_diff * 100.0);
    println!("Wilcoxon W+ Statistic:   {:.1}", w_stat);
    println!("Wilcoxon p-value:        {:.4}", p_value);

    let pass = p_value < 0.05 && rel_diff >= 0.05;
    println!("\nDecision Gate Thresholds: p < 0.05 AND rel_diff >= 5.00%");
    println!("Decision Gate Passed:    {}", pass);

    if pass {
        println!("\n-> Decision: PASSED. Proceed with offline model repacker in crates/engine/src/bin/repack_vec128.rs.");
    } else {
        println!("\n-> Decision: NOT PASSED (gain < 5% or p >= 0.05). Retain original model layout without offline repacking.");
    }
}
