static inline uint research_state32(uint a, uint b, uint i) {
    switch(i) {
      case 0u: return ((a << 4u) | (b >> 28u)) & 65535u;
      case 1u: return ((a << 8u) | (b >> 24u)) & 65535u;
      case 2u: return ((a << 12u) | (b >> 20u)) & 65535u;
      default: return (b >> (28u - 4u*i)) & 65535u;
    }
}
kernel void research_mcg(device ushort *y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if(i < 65536u) y[i] = as_type<ushort>(half(decode_state(i, 1u)));
}
kernel void research_mcg_bad(device ushort *y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if(i < 65536u) y[i] = as_type<ushort>(half(decode_state(i ^ 1u, 1u)));
}
kernel void research_ring_gpu(const device uint *w [[buffer(0)]], device uint *ref [[buffer(1)]], device uint *cand [[buffer(2)]], device uint *bad [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    uint tile = gid / 256u, lane = (gid / 8u) % 32u, i = gid % 8u;
    const device uint *t = w + tile * 32u;
    uint a = t[(lane + 31u) % 32u], b = t[lane];
    ulong window = ((ulong(a) << 32u) | ulong(b)) << 20u;
    ref[gid] = uint(window >> (48u - 4u*i)) & 65535u;
    cand[gid] = research_state32(a,b,i);
    bad[gid] = research_state32(t[(lane + 30u)%32u],b,i);
}
kernel void research_k4_clone(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]]) {
    constexpr uint KA = 4u;
    constexpr int CB = 1;
    constexpr uint RING = 256u * KA;
    constexpr uint WORDS = RING / 32u;
    const uint K = shape[0];
    const uint N = shape[1];
    const uint tiles_n = N / 16u;
    const uint tiles_k = K / 16u;
    constexpr int SG = 8;
    threadgroup float red[SG][16];
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    for (uint tn = tgid; tn < tiles_n; tn += ntg) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const device uint *column = (const device uint *)packed + tn * (tiles_k * WORDS);
        const uint stride = WORDS;
        uint tk = sg;
        for (; tk + 3u * SG < tiles_k; tk += 4u * SG) {
            float v[8];
            const device uint *t0 = column + (tk + 0u * SG) * stride;
            const ulong w0a = t0[j0], w0b = t0[j1];
            const ulong A0 = ((w0a << 32) | w0b) << sh0;
            const device half *xr0 = x + (tk + 0u * SG) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]);
            const float p02 = float(xr0[8]), p03 = float(xr0[9]);

            const device uint *t1 = column + (tk + 1u * SG) * stride;
            const ulong w1a = t1[j0], w1b = t1[j1];
            const ulong A1 = ((w1a << 32) | w1b) << sh0;
            const device half *xr1 = x + (tk + 1u * SG) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]);
            const float p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint *t2 = column + (tk + 2u * SG) * stride;
            const ulong w2a = t2[j0], w2b = t2[j1];
            const ulong A2 = ((w2a << 32) | w2b) << sh0;
            const device half *xr2 = x + (tk + 2u * SG) * 16u + r0;
            const float p20 = float(xr2[0]), p21 = float(xr2[1]);
            const float p22 = float(xr2[8]), p23 = float(xr2[9]);

            const device uint *t3 = column + (tk + 3u * SG) * stride;
            const ulong w3a = t3[j0], w3b = t3[j1];
            const ulong A3 = ((w3a << 32) | w3b) << sh0;
            const device half *xr3 = x + (tk + 3u * SG) * 16u + r0;
            const float p30 = float(xr3[0]), p31 = float(xr3[1]);
            const float p32 = float(xr3[8]), p33 = float(xr3[9]);

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A0 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A1 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A2 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p20 * v[0] + p21 * v[1] + p22 * v[2] + p23 * v[3];
            acc1 += p20 * v[4] + p21 * v[5] + p22 * v[6] + p23 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A3 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p30 * v[0] + p31 * v[1] + p32 * v[2] + p33 * v[3];
            acc1 += p30 * v[4] + p31 * v[5] + p32 * v[6] + p33 * v[7];
        }

        for (; tk < tiles_k; tk += SG) {
            const device uint *t0 = column + tk * stride;
            const ulong a0 = t0[j0], a1 = t0[j1];
            const ulong A0 = ((a0 << 32) | a1) << sh0;
            const device half *xr0 = x + tk * 16u + r0;
            const float p0 = float(xr0[0]), p1 = float(xr0[1]);
            const float p2 = float(xr0[8]), p3 = float(xr0[9]);
            float v[8];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A0 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p0 * v[0] + p1 * v[1] + p2 * v[2] + p3 * v[3];
            acc1 += p0 * v[4] + p1 * v[5] + p2 * v[6] + p3 * v[7];
        }

        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        if (lane % 4u == 0u) {
            red[sg][lane / 4u] = acc0;
            red[sg][lane / 4u + 8u] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 16u) {
            float sum = 0.0f;
            for (int g = 0; g < SG; ++g) {
                sum += red[g][lid];
            }
            y[tn * 16u + lid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void research_k4_native32(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]]) {
    constexpr uint KA = 4u;
    constexpr int CB = 1;
    constexpr uint RING = 256u * KA;
    constexpr uint WORDS = RING / 32u;
    const uint K = shape[0];
    const uint N = shape[1];
    const uint tiles_n = N / 16u;
    const uint tiles_k = K / 16u;
    constexpr int SG = 8;
    threadgroup float red[SG][16];
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    for (uint tn = tgid; tn < tiles_n; tn += ntg) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const device uint *column = (const device uint *)packed + tn * (tiles_k * WORDS);
        const uint stride = WORDS;
        uint tk = sg;
        for (; tk + 3u * SG < tiles_k; tk += 4u * SG) {
            float v[8];
            const device uint *t0 = column + (tk + 0u * SG) * stride;
            const uint w0a = t0[j0], w0b = t0[j1];
            const uint2 A0 = uint2(w0a, w0b);
            const device half *xr0 = x + (tk + 0u * SG) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]);
            const float p02 = float(xr0[8]), p03 = float(xr0[9]);

            const device uint *t1 = column + (tk + 1u * SG) * stride;
            const uint w1a = t1[j0], w1b = t1[j1];
            const uint2 A1 = uint2(w1a, w1b);
            const device half *xr1 = x + (tk + 1u * SG) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]);
            const float p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint *t2 = column + (tk + 2u * SG) * stride;
            const uint w2a = t2[j0], w2b = t2[j1];
            const uint2 A2 = uint2(w2a, w2b);
            const device half *xr2 = x + (tk + 2u * SG) * 16u + r0;
            const float p20 = float(xr2[0]), p21 = float(xr2[1]);
            const float p22 = float(xr2[8]), p23 = float(xr2[9]);

            const device uint *t3 = column + (tk + 3u * SG) * stride;
            const uint w3a = t3[j0], w3b = t3[j1];
            const uint2 A3 = uint2(w3a, w3b);
            const device half *xr3 = x + (tk + 3u * SG) * 16u + r0;
            const float p30 = float(xr3[0]), p31 = float(xr3[1]);
            const float p32 = float(xr3[8]), p33 = float(xr3[9]);

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A0.x, A0.y, i);
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A1.x, A1.y, i);
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A2.x, A2.y, i);
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p20 * v[0] + p21 * v[1] + p22 * v[2] + p23 * v[3];
            acc1 += p20 * v[4] + p21 * v[5] + p22 * v[6] + p23 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A3.x, A3.y, i);
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p30 * v[0] + p31 * v[1] + p32 * v[2] + p33 * v[3];
            acc1 += p30 * v[4] + p31 * v[5] + p32 * v[6] + p33 * v[7];
        }

        for (; tk < tiles_k; tk += SG) {
            const device uint *t0 = column + tk * stride;
            const uint a0 = t0[j0], a1 = t0[j1];
            const uint2 A0 = uint2(a0, a1);
            const device half *xr0 = x + tk * 16u + r0;
            const float p0 = float(xr0[0]), p1 = float(xr0[1]);
            const float p2 = float(xr0[8]), p3 = float(xr0[9]);
            float v[8];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A0.x, A0.y, i);
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p0 * v[0] + p1 * v[1] + p2 * v[2] + p3 * v[3];
            acc1 += p0 * v[4] + p1 * v[5] + p2 * v[6] + p3 * v[7];
        }

        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        if (lane % 4u == 0u) {
            red[sg][lane / 4u] = acc0;
            red[sg][lane / 4u + 8u] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 16u) {
            float sum = 0.0f;
            for (int g = 0; g < SG; ++g) {
                sum += red[g][lid];
            }
            y[tn * 16u + lid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void research_k4_native32_bad(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]]) {
    constexpr uint KA = 4u;
    constexpr int CB = 1;
    constexpr uint RING = 256u * KA;
    constexpr uint WORDS = RING / 32u;
    const uint K = shape[0];
    const uint N = shape[1];
    const uint tiles_n = N / 16u;
    const uint tiles_k = K / 16u;
    constexpr int SG = 8;
    threadgroup float red[SG][16];
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    for (uint tn = tgid; tn < tiles_n; tn += ntg) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const device uint *column = (const device uint *)packed + tn * (tiles_k * WORDS);
        const uint stride = WORDS;
        uint tk = sg;
        for (; tk + 3u * SG < tiles_k; tk += 4u * SG) {
            float v[8];
            const device uint *t0 = column + (tk + 0u * SG) * stride;
            const uint w0a = t0[j0], w0b = t0[j1];
            const uint2 A0 = uint2(w0a, w0b);
            const device half *xr0 = x + (tk + 0u * SG) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]);
            const float p02 = float(xr0[8]), p03 = float(xr0[9]);

            const device uint *t1 = column + (tk + 1u * SG) * stride;
            const uint w1a = t1[j0], w1b = t1[j1];
            const uint2 A1 = uint2(w1a, w1b);
            const device half *xr1 = x + (tk + 1u * SG) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]);
            const float p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint *t2 = column + (tk + 2u * SG) * stride;
            const uint w2a = t2[j0], w2b = t2[j1];
            const uint2 A2 = uint2(w2a, w2b);
            const device half *xr2 = x + (tk + 2u * SG) * 16u + r0;
            const float p20 = float(xr2[0]), p21 = float(xr2[1]);
            const float p22 = float(xr2[8]), p23 = float(xr2[9]);

            const device uint *t3 = column + (tk + 3u * SG) * stride;
            const uint w3a = t3[j0], w3b = t3[j1];
            const uint2 A3 = uint2(w3a, w3b);
            const device half *xr3 = x + (tk + 3u * SG) * 16u + r0;
            const float p30 = float(xr3[0]), p31 = float(xr3[1]);
            const float p32 = float(xr3[8]), p33 = float(xr3[9]);

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A0.x, A0.y, i);
                v[i] = decode_state((s ^ 1u) & 0xffffu, CB);
            }
            acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A1.x, A1.y, i);
                v[i] = decode_state((s ^ 1u) & 0xffffu, CB);
            }
            acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A2.x, A2.y, i);
                v[i] = decode_state((s ^ 1u) & 0xffffu, CB);
            }
            acc0 += p20 * v[0] + p21 * v[1] + p22 * v[2] + p23 * v[3];
            acc1 += p20 * v[4] + p21 * v[5] + p22 * v[6] + p23 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A3.x, A3.y, i);
                v[i] = decode_state((s ^ 1u) & 0xffffu, CB);
            }
            acc0 += p30 * v[0] + p31 * v[1] + p32 * v[2] + p33 * v[3];
            acc1 += p30 * v[4] + p31 * v[5] + p32 * v[6] + p33 * v[7];
        }

        for (; tk < tiles_k; tk += SG) {
            const device uint *t0 = column + tk * stride;
            const uint a0 = t0[j0], a1 = t0[j1];
            const uint2 A0 = uint2(a0, a1);
            const device half *xr0 = x + tk * 16u + r0;
            const float p0 = float(xr0[0]), p1 = float(xr0[1]);
            const float p2 = float(xr0[8]), p3 = float(xr0[9]);
            float v[8];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = research_state32(A0.x, A0.y, i);
                v[i] = decode_state((s ^ 1u) & 0xffffu, CB);
            }
            acc0 += p0 * v[0] + p1 * v[1] + p2 * v[2] + p3 * v[3];
            acc1 += p0 * v[4] + p1 * v[5] + p2 * v[6] + p3 * v[7];
        }

        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        if (lane % 4u == 0u) {
            red[sg][lane / 4u] = acc0;
            red[sg][lane / 4u + 8u] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 16u) {
            float sum = 0.0f;
            for (int g = 0; g < SG; ++g) {
                sum += red[g][lid];
            }
            y[tn * 16u + lid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void research_k4_finalize(
    const device float *raw_gate [[buffer(0)]],
    const device half *gate_signs [[buffer(1)]],
    const device float *raw_up [[buffer(2)]],
    const device half *up_signs [[buffer(3)]],
    const device half *down_input_signs [[buffer(4)]],
    device half *transformed [[buffer(5)]],
    constant uint &blocks [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= blocks * 32u) {
        return;
    }
    const uint lane = gid & 31u;
    const uint base = (gid >> 5) * 128u + lane;

    float g0 = raw_gate[base];
    float g1 = raw_gate[base + 32u];
    float g2 = raw_gate[base + 64u];
    float g3 = raw_gate[base + 96u];
    transform_simd(g0, g1, g2, g3, lane);
    g0 *= float(gate_signs[base]);
    g1 *= float(gate_signs[base + 32u]);
    g2 *= float(gate_signs[base + 64u]);
    g3 *= float(gate_signs[base + 96u]);

    float u0 = raw_up[base];
    float u1 = raw_up[base + 32u];
    float u2 = raw_up[base + 64u];
    float u3 = raw_up[base + 96u];
    transform_simd(u0, u1, u2, u3, lane);
    u0 *= float(up_signs[base]);
    u1 *= float(up_signs[base + 32u]);
    u2 *= float(up_signs[base + 64u]);
    u3 *= float(up_signs[base + 96u]);

    g0 = float(half(g0)); u0 = float(half(u0));
    g1 = float(half(g1)); u1 = float(half(u1));
    g2 = float(half(g2)); u2 = float(half(u2));
    g3 = float(half(g3)); u3 = float(half(u3));
    float v0 = float(half(gelu_tanh_value(g0) * u0)) * float(down_input_signs[base]);
    float v1 = float(half(gelu_tanh_value(g1) * u1)) * float(down_input_signs[base + 32u]);
    float v2 = float(half(gelu_tanh_value(g2) * u2)) * float(down_input_signs[base + 64u]);
    float v3 = float(half(gelu_tanh_value(g3) * u3)) * float(down_input_signs[base + 96u]);

    transform_simd(v0, v1, v2, v3, lane);

    transformed[base] = half(v0);
    transformed[base + 32u] = half(v1);
    transformed[base + 64u] = half(v2);
    transformed[base + 96u] = half(v3);
}
kernel void research_k4_finalize_bad(
    const device float *raw_gate [[buffer(0)]],
    const device half *gate_signs [[buffer(1)]],
    const device float *raw_up [[buffer(2)]],
    const device half *up_signs [[buffer(3)]],
    const device half *down_input_signs [[buffer(4)]],
    device half *transformed [[buffer(5)]],
    constant uint &blocks [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= blocks * 32u) {
        return;
    }
    const uint lane = gid & 31u;
    const uint base = (gid >> 5) * 128u + lane;

    float g0 = raw_gate[base];
    float g1 = raw_gate[base + 32u];
    float g2 = raw_gate[base + 64u];
    float g3 = raw_gate[base + 96u];
    transform_simd(g0, g1, g2, g3, lane);
    g0 *= float(gate_signs[base]);
    g1 *= float(gate_signs[base + 32u]);
    g2 *= float(gate_signs[base + 64u]);
    g3 *= float(gate_signs[base + 96u]);

    float u0 = raw_up[base];
    float u1 = raw_up[base + 32u];
    float u2 = raw_up[base + 64u];
    float u3 = raw_up[base + 96u];
    transform_simd(u0, u1, u2, u3, lane);
    u0 *= float(up_signs[base]);
    u1 *= float(up_signs[base + 32u]);
    u2 *= float(up_signs[base + 64u]);
    u3 *= float(up_signs[base + 96u]);

    /* mutation: omit Gate FP16 boundary */ u0 = float(half(u0));
    g1 = float(half(g1)); u1 = float(half(u1));
    g2 = float(half(g2)); u2 = float(half(u2));
    g3 = float(half(g3)); u3 = float(half(u3));
    float v0 = float(half(gelu_tanh_value(g0) * u0)) * float(down_input_signs[base]);
    float v1 = float(half(gelu_tanh_value(g1) * u1)) * float(down_input_signs[base + 32u]);
    float v2 = float(half(gelu_tanh_value(g2) * u2)) * float(down_input_signs[base + 64u]);
    float v3 = float(half(gelu_tanh_value(g3) * u3)) * float(down_input_signs[base + 96u]);

    transform_simd(v0, v1, v2, v3, lane);

    transformed[base] = half(v0);
    transformed[base + 32u] = half(v1);
    transformed[base + 64u] = half(v2);
    transformed[base + 96u] = half(v3);
}
kernel void research_k4_grouped(
    const device ushort *packed_a [[buffer(0)]],
    const device ushort *packed_b [[buffer(1)]],
    const device half *input_x [[buffer(2)]],
    device float *y_a [[buffer(3)]],
    device float *y_b [[buffer(4)]],
    constant const uint *shape [[buffer(5)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]]) {
    constexpr uint KA = 4u;
    constexpr int CB = 1;
    constexpr uint RING = 256u * KA;
    constexpr uint WORDS = RING / 32u;
    const uint K = shape[0];
    const uint N = shape[1];
    const uint tiles_n = N / 16u;
    const uint tiles_k = K / 16u;
    constexpr int SG = 8;
    threadgroup float red[SG][16];
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    const bool second = tgid >= tiles_n;
    const device ushort *packed = second ? packed_b : packed_a;
    const device half *x = input_x + (second ? shape[3] : 0u);
    device float *y = second ? y_b : y_a;
    for (uint tn = second ? tgid - tiles_n : tgid; tn < tiles_n; tn += ntg / 2u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const device uint *column = (const device uint *)packed + tn * (tiles_k * WORDS);
        const uint stride = WORDS;
        uint tk = sg;
        for (; tk + 3u * SG < tiles_k; tk += 4u * SG) {
            float v[8];
            const device uint *t0 = column + (tk + 0u * SG) * stride;
            const ulong w0a = t0[j0], w0b = t0[j1];
            const ulong A0 = ((w0a << 32) | w0b) << sh0;
            const device half *xr0 = x + (tk + 0u * SG) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]);
            const float p02 = float(xr0[8]), p03 = float(xr0[9]);

            const device uint *t1 = column + (tk + 1u * SG) * stride;
            const ulong w1a = t1[j0], w1b = t1[j1];
            const ulong A1 = ((w1a << 32) | w1b) << sh0;
            const device half *xr1 = x + (tk + 1u * SG) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]);
            const float p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint *t2 = column + (tk + 2u * SG) * stride;
            const ulong w2a = t2[j0], w2b = t2[j1];
            const ulong A2 = ((w2a << 32) | w2b) << sh0;
            const device half *xr2 = x + (tk + 2u * SG) * 16u + r0;
            const float p20 = float(xr2[0]), p21 = float(xr2[1]);
            const float p22 = float(xr2[8]), p23 = float(xr2[9]);

            const device uint *t3 = column + (tk + 3u * SG) * stride;
            const ulong w3a = t3[j0], w3b = t3[j1];
            const ulong A3 = ((w3a << 32) | w3b) << sh0;
            const device half *xr3 = x + (tk + 3u * SG) * 16u + r0;
            const float p30 = float(xr3[0]), p31 = float(xr3[1]);
            const float p32 = float(xr3[8]), p33 = float(xr3[9]);

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A0 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A1 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A2 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p20 * v[0] + p21 * v[1] + p22 * v[2] + p23 * v[3];
            acc1 += p20 * v[4] + p21 * v[5] + p22 * v[6] + p23 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A3 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p30 * v[0] + p31 * v[1] + p32 * v[2] + p33 * v[3];
            acc1 += p30 * v[4] + p31 * v[5] + p32 * v[6] + p33 * v[7];
        }

        for (; tk < tiles_k; tk += SG) {
            const device uint *t0 = column + tk * stride;
            const ulong a0 = t0[j0], a1 = t0[j1];
            const ulong A0 = ((a0 << 32) | a1) << sh0;
            const device half *xr0 = x + tk * 16u + r0;
            const float p0 = float(xr0[0]), p1 = float(xr0[1]);
            const float p2 = float(xr0[8]), p3 = float(xr0[9]);
            float v[8];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A0 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p0 * v[0] + p1 * v[1] + p2 * v[2] + p3 * v[3];
            acc1 += p0 * v[4] + p1 * v[5] + p2 * v[6] + p3 * v[7];
        }

        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        if (lane % 4u == 0u) {
            red[sg][lane / 4u] = acc0;
            red[sg][lane / 4u + 8u] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 16u) {
            float sum = 0.0f;
            for (int g = 0; g < SG; ++g) {
                sum += red[g][lid];
            }
            y[tn * 16u + lid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void research_k4_grouped_bad(
    const device ushort *packed_a [[buffer(0)]],
    const device ushort *packed_b [[buffer(1)]],
    const device half *input_x [[buffer(2)]],
    device float *y_a [[buffer(3)]],
    device float *y_b [[buffer(4)]],
    constant const uint *shape [[buffer(5)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]]) {
    constexpr uint KA = 4u;
    constexpr int CB = 1;
    constexpr uint RING = 256u * KA;
    constexpr uint WORDS = RING / 32u;
    const uint K = shape[0];
    const uint N = shape[1];
    const uint tiles_n = N / 16u;
    const uint tiles_k = K / 16u;
    constexpr int SG = 8;
    threadgroup float red[SG][16];
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    const bool second = tgid >= tiles_n;
    const device ushort *packed = second ? packed_b : packed_a;
    const device half *x = input_x + (0u);
    device float *y = second ? y_b : y_a;
    for (uint tn = second ? tgid - tiles_n : tgid; tn < tiles_n; tn += ntg / 2u) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const device uint *column = (const device uint *)packed + tn * (tiles_k * WORDS);
        const uint stride = WORDS;
        uint tk = sg;
        for (; tk + 3u * SG < tiles_k; tk += 4u * SG) {
            float v[8];
            const device uint *t0 = column + (tk + 0u * SG) * stride;
            const ulong w0a = t0[j0], w0b = t0[j1];
            const ulong A0 = ((w0a << 32) | w0b) << sh0;
            const device half *xr0 = x + (tk + 0u * SG) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]);
            const float p02 = float(xr0[8]), p03 = float(xr0[9]);

            const device uint *t1 = column + (tk + 1u * SG) * stride;
            const ulong w1a = t1[j0], w1b = t1[j1];
            const ulong A1 = ((w1a << 32) | w1b) << sh0;
            const device half *xr1 = x + (tk + 1u * SG) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]);
            const float p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint *t2 = column + (tk + 2u * SG) * stride;
            const ulong w2a = t2[j0], w2b = t2[j1];
            const ulong A2 = ((w2a << 32) | w2b) << sh0;
            const device half *xr2 = x + (tk + 2u * SG) * 16u + r0;
            const float p20 = float(xr2[0]), p21 = float(xr2[1]);
            const float p22 = float(xr2[8]), p23 = float(xr2[9]);

            const device uint *t3 = column + (tk + 3u * SG) * stride;
            const ulong w3a = t3[j0], w3b = t3[j1];
            const ulong A3 = ((w3a << 32) | w3b) << sh0;
            const device half *xr3 = x + (tk + 3u * SG) * 16u + r0;
            const float p30 = float(xr3[0]), p31 = float(xr3[1]);
            const float p32 = float(xr3[8]), p33 = float(xr3[9]);

            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A0 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A1 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A2 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p20 * v[0] + p21 * v[1] + p22 * v[2] + p23 * v[3];
            acc1 += p20 * v[4] + p21 * v[5] + p22 * v[6] + p23 * v[7];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A3 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p30 * v[0] + p31 * v[1] + p32 * v[2] + p33 * v[3];
            acc1 += p30 * v[4] + p31 * v[5] + p32 * v[6] + p33 * v[7];
        }

        for (; tk < tiles_k; tk += SG) {
            const device uint *t0 = column + tk * stride;
            const ulong a0 = t0[j0], a1 = t0[j1];
            const ulong A0 = ((a0 << 32) | a1) << sh0;
            const device half *xr0 = x + tk * 16u + r0;
            const float p0 = float(xr0[0]), p1 = float(xr0[1]);
            const float p2 = float(xr0[8]), p3 = float(xr0[9]);
            float v[8];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const uint r = i * KA + 16u;
                const uint s = uint(A0 >> (64u - r));
                v[i] = decode_state(s & 0xffffu, CB);
            }
            acc0 += p0 * v[0] + p1 * v[1] + p2 * v[2] + p3 * v[3];
            acc1 += p0 * v[4] + p1 * v[5] + p2 * v[6] + p3 * v[7];
        }

        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        if (lane % 4u == 0u) {
            red[sg][lane / 4u] = acc0;
            red[sg][lane / 4u + 8u] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 16u) {
            float sum = 0.0f;
            for (int g = 0; g < SG; ++g) {
                sum += red[g][lid];
            }
            y[tn * 16u + lid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}