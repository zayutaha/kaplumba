kernel void research_partial_1(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint local_sg [[simdgroup_index_in_threadgroup]],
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
    const uint sg = local_sg + (tgid / tiles_n) * 8u;
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    for (uint tn = tgid % tiles_n; tn < tiles_n; tn += ntg / 1u) {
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
            y[sg * N + tn * 16u + lane / 4u] = acc0;
            y[sg * N + tn * 16u + lane / 4u + 8u] = acc1;
        }
    }
}
kernel void research_partial_2(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint local_sg [[simdgroup_index_in_threadgroup]],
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
    const uint sg = local_sg + (tgid / tiles_n) * 4u;
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    for (uint tn = tgid % tiles_n; tn < tiles_n; tn += ntg / 2u) {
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
            y[sg * N + tn * 16u + lane / 4u] = acc0;
            y[sg * N + tn * 16u + lane / 4u + 8u] = acc1;
        }
    }
}
kernel void research_partial_4(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint local_sg [[simdgroup_index_in_threadgroup]],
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
    const uint sg = local_sg + (tgid / tiles_n) * 2u;
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    for (uint tn = tgid % tiles_n; tn < tiles_n; tn += ntg / 4u) {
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
            y[sg * N + tn * 16u + lane / 4u] = acc0;
            y[sg * N + tn * 16u + lane / 4u + 8u] = acc1;
        }
    }
}
kernel void research_partial_8(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint local_sg [[simdgroup_index_in_threadgroup]],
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
    const uint sg = local_sg + (tgid / tiles_n) * 1u;
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    for (uint tn = tgid % tiles_n; tn < tiles_n; tn += ntg / 8u) {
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
            y[sg * N + tn * 16u + lane / 4u] = acc0;
            y[sg * N + tn * 16u + lane / 4u + 8u] = acc1;
        }
    }
}
kernel void research_partial_bad(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint local_sg [[simdgroup_index_in_threadgroup]],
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
    const uint sg = local_sg + (tgid / tiles_n) * 4u;
    const uint r0 = (lane % 4u) * 2u;
    const uint lo0 = (lane * 8u + 1u) * KA + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    for (uint tn = tgid % tiles_n; tn < tiles_n; tn += ntg / 2u) {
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
            y[sg * N + tn * 16u + lane / 4u] = acc0 + 1.0f;
            y[sg * N + tn * 16u + lane / 4u + 8u] = acc1;
        }
    }
}
kernel void research_reduce_eight(const device float *p [[buffer(0)]], device float *y [[buffer(1)]], constant uint &N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if(i<N) { float sum=0.0f; for(uint g=0u;g<8u;++g) sum += p[g*N+i]; y[i]=sum; }
}
kernel void research_reduce_eight_bad(const device float *p [[buffer(0)]], device float *y [[buffer(1)]], constant uint &N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if(i<N) { float sum=0.0f; for(uint g=0u;g<8u;++g) { uint k=g==1u?7u:(g==7u?1u:g); sum += p[k*N+i]; } y[i]=sum; }
}
kernel void research_clone(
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