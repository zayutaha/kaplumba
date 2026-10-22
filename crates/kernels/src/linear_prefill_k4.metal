kernel void linear_gemm_mma_k4_32x64_2sg(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;           // 4 output tile columns
    constexpr uint QTILE = 32u;          // query rows per threadgroup
    constexpr uint OUTS = 64u;            // output columns per threadgroup
    constexpr uint BSTRIDE = OUTS + 8u;   // bank-padded weight row stride
    constexpr uint SGROUPS = 2u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint ROWS_SG = QTILE / SGROUPS;  // 16 query rows per simdgroup
    const uint sgid = tid / 32u;

    constexpr uint WORD_COUNT = 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];

    const uint rbase = group.y * QTILE + sgid * ROWS_SG;
    // Lane -> (row, column) inside an 8x8 simdgroup_matrix, the inverse of the
    // load layout: element 0 of the lane's pair sits at (fm, fn).
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    // Sixteen named accumulators. An array of chains spills to threadgroup
    // memory and collapses 15.49 -> 0.74 TFLOPS (mma_peak.rs).
    simdgroup_float8x8 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    simdgroup_float8x8 acc8, acc9, acc10, acc11, acc12, acc13, acc14, acc15;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;
    acc4.thread_elements()[0] = 0.0f; acc4.thread_elements()[1] = 0.0f;
    acc5.thread_elements()[0] = 0.0f; acc5.thread_elements()[1] = 0.0f;
    acc6.thread_elements()[0] = 0.0f; acc6.thread_elements()[1] = 0.0f;
    acc7.thread_elements()[0] = 0.0f; acc7.thread_elements()[1] = 0.0f;
    acc8.thread_elements()[0] = 0.0f; acc8.thread_elements()[1] = 0.0f;
    acc9.thread_elements()[0] = 0.0f; acc9.thread_elements()[1] = 0.0f;
    acc10.thread_elements()[0] = 0.0f; acc10.thread_elements()[1] = 0.0f;
    acc11.thread_elements()[0] = 0.0f; acc11.thread_elements()[1] = 0.0f;
    acc12.thread_elements()[0] = 0.0f; acc12.thread_elements()[1] = 0.0f;
    acc13.thread_elements()[0] = 0.0f; acc13.thread_elements()[1] = 0.0f;
    acc14.thread_elements()[0] = 0.0f; acc14.thread_elements()[1] = 0.0f;
    acc15.thread_elements()[0] = 0.0f; acc15.thread_elements()[1] = 0.0f;

    // Two ring words hold every K4 state; the second window never crosses 64 bits.
    thread uint pre[16];
    {
        #pragma unroll
        for (uint jw = 0u; jw < 8u; ++jw) {
            const uint w = tid + jw * THREADS;
            const uint t = w / 32u;
            const uint l = w & 31u;
            const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
            pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
            pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
        }
    }
    for (uint kbase = 0; kbase < params.in_features; kbase += KCHUNK) {
        // Mask each invalid query row before reading from the exact input
        // buffer; clamping an 8-row fragment's base still permits a later row
        // in simdgroup_load to cross the logical allocation boundary.
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = group.y * QTILE + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        #pragma unroll
        for (uint jw = 0u; jw < 8u; ++jw) {
            const uint w = tid + jw * THREADS;
            const uint t = w / 32u;
            const uint l = w & 31u;
            const uint r0 = (l & 3u) * 2u;
            const uint c0 = l >> 2;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Next chunk's trellis words go in flight here, so their latency is
        // covered by this chunk's multiplies. They are only consumed after the
        // closing barrier of this iteration.
        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 8u; ++jw) {
                const uint w = tid + jw * THREADS;
                const uint t = w / 32u;
                const uint l = w & 31u;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
                pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
            }
        }

        // Eight MMA steps over a 64k slice: 2 A fragments x 8 B fragments feed
        // 16 multiplies per step, against 2 x 4 feeding 8 in the 64x32 shape.
        for (uint step = 0; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x0, x1;
            simdgroup_load(x0, astage + (sgid * ROWS_SG) * KCHUNK + k8, KCHUNK);
            simdgroup_load(x1, astage + (sgid * ROWS_SG + 8u) * KCHUNK + k8, KCHUNK);
            simdgroup_half8x8 y0, y1, y2, y3, y4, y5, y6, y7;
            const threadgroup half *bs = bstage + k8 * BSTRIDE;
            simdgroup_load(y0, bs + 0u, BSTRIDE);
            simdgroup_load(y1, bs + 8u, BSTRIDE);
            simdgroup_load(y2, bs + 16u, BSTRIDE);
            simdgroup_load(y3, bs + 24u, BSTRIDE);
            simdgroup_load(y4, bs + 32u, BSTRIDE);
            simdgroup_load(y5, bs + 40u, BSTRIDE);
            simdgroup_load(y6, bs + 48u, BSTRIDE);
            simdgroup_load(y7, bs + 56u, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
            simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
            simdgroup_multiply_accumulate(acc2, x0, y2, acc2);
            simdgroup_multiply_accumulate(acc3, x0, y3, acc3);
            simdgroup_multiply_accumulate(acc4, x0, y4, acc4);
            simdgroup_multiply_accumulate(acc5, x0, y5, acc5);
            simdgroup_multiply_accumulate(acc6, x0, y6, acc6);
            simdgroup_multiply_accumulate(acc7, x0, y7, acc7);
            simdgroup_multiply_accumulate(acc8, x1, y0, acc8);
            simdgroup_multiply_accumulate(acc9, x1, y1, acc9);
            simdgroup_multiply_accumulate(acc10, x1, y2, acc10);
            simdgroup_multiply_accumulate(acc11, x1, y3, acc11);
            simdgroup_multiply_accumulate(acc12, x1, y4, acc12);
            simdgroup_multiply_accumulate(acc13, x1, y5, acc13);
            simdgroup_multiply_accumulate(acc14, x1, y6, acc14);
            simdgroup_multiply_accumulate(acc15, x1, y7, acc15);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Row = rbase + 8*rowblock + fm, column = group.x*OUTS + 8*chunk + fn +
    // element, so every store is row-guarded and a partial query block never
    // touches another row's output.
    const uint colbase = group.x * OUTS;
#define KAPLUMBA_MMA_STORE(acc, rowoffset, chunk)                                  \
    {                                                                             \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                 \
            const uint c = colbase + 8u * (chunk) + lane_fn;                      \
            output[r * params.out_features + c] = (acc).thread_elements()[0];     \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
        }                                                                         \
    }
    KAPLUMBA_MMA_STORE(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE(acc2, 0u, 2u);
    KAPLUMBA_MMA_STORE(acc3, 0u, 3u);
    KAPLUMBA_MMA_STORE(acc4, 0u, 4u);
    KAPLUMBA_MMA_STORE(acc5, 0u, 5u);
    KAPLUMBA_MMA_STORE(acc6, 0u, 6u);
    KAPLUMBA_MMA_STORE(acc7, 0u, 7u);
    KAPLUMBA_MMA_STORE(acc8, 8u, 0u);
    KAPLUMBA_MMA_STORE(acc9, 8u, 1u);
    KAPLUMBA_MMA_STORE(acc10, 8u, 2u);
    KAPLUMBA_MMA_STORE(acc11, 8u, 3u);
    KAPLUMBA_MMA_STORE(acc12, 8u, 4u);
    KAPLUMBA_MMA_STORE(acc13, 8u, 5u);
    KAPLUMBA_MMA_STORE(acc14, 8u, 6u);
    KAPLUMBA_MMA_STORE(acc15, 8u, 7u);
#undef KAPLUMBA_MMA_STORE
}
// Forced-only T5g32 tile for exactly 24 live query rows: six SIMD groups cover
// three 8-row fragments by two 32-column fragments.
kernel void linear_gemm_mma_k4_24x64_6sg(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint QTILE = 24u;
    constexpr uint OUTS = 32u;
    constexpr uint BSTRIDE = 72u;
    constexpr uint NTILES = 4u;
    constexpr uint SGROUPS = 6u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint WORD_COUNT = 32u;
    const uint sgid = tid / 32u;
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;
    const uint row_group = sgid >> 1u;
    const uint n_group = sgid & 1u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];
    simdgroup_float8x8 acc0, acc1, acc2, acc3;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;

    for (uint kbase = 0u; kbase < params.in_features; kbase += KCHUNK) {
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = group.y * QTILE + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        // There are four K16 x four N16 packed tiles per KCHUNK. Assign those
        // 16 independent decode jobs cyclically across the six SIMD groups.
        for (uint task = sgid; task < (KCHUNK / 16u) * NTILES; task += SGROUPS) {
            const uint kt = task / NTILES;
            const uint nt = task % NTILES;
            const uint gbase = mma_tile_gbase(kbase / 16u + kt,
                group.x * NTILES + nt, params, WORD_COUNT);
            const uint prev = trellis_word(packed + gbase, (lane + 31u) & 31u);
            const uint cur = trellis_word(packed + gbase, lane);
            const ulong window = (ulong(prev) << 32) | ulong(cur);
            const uint r0 = (lane & 3u) * 2u;
            const uint c0 = lane >> 2u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = kt * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + nt * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x, y0, y1, y2, y3;
            simdgroup_load(x, astage + row_group * 8u * KCHUNK + k8, KCHUNK);
            const threadgroup half *bs = bstage + k8 * BSTRIDE;
            const uint nbase = n_group * OUTS;
            simdgroup_load(y0, bs + nbase + 0u, BSTRIDE);
            simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
            simdgroup_load(y2, bs + nbase + 16u, BSTRIDE);
            simdgroup_load(y3, bs + nbase + 24u, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x, y0, acc0);
            simdgroup_multiply_accumulate(acc1, x, y1, acc1);
            simdgroup_multiply_accumulate(acc2, x, y2, acc2);
            simdgroup_multiply_accumulate(acc3, x, y3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rbase = group.y * QTILE + row_group * 8u;
    const uint cbase = group.x * 64u + n_group * OUTS;
#define KAPLUMBA_MMA_STORE_24X64(acc, chunk)                                      \
    {                                                                             \
        const uint r = rbase + lane_fm;                                            \
        if (r < params.queries) {                                                 \
            const uint c = cbase + 8u * (chunk) + lane_fn;                       \
            output[r * params.out_features + c] = (acc).thread_elements()[0];     \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
        }                                                                         \
    }
    KAPLUMBA_MMA_STORE_24X64(acc0, 0u);
    KAPLUMBA_MMA_STORE_24X64(acc1, 1u);
    KAPLUMBA_MMA_STORE_24X64(acc2, 2u);
    KAPLUMBA_MMA_STORE_24X64(acc3, 3u);
#undef KAPLUMBA_MMA_STORE_24X64
}

kernel void linear_gemm_mma_k4_24x64_6sg_direct_a(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint QTILE = 24u;
    constexpr uint OUTS = 32u;
    constexpr uint BSTRIDE = 72u;
    constexpr uint NTILES = 4u;
    constexpr uint SGROUPS = 6u;
    constexpr uint WORD_COUNT = 32u;
    const uint sgid = tid / 32u;
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;
    const uint row_group = sgid >> 1u;
    const uint n_group = sgid & 1u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    simdgroup_float8x8 acc0, acc1, acc2, acc3;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;

    const uint rbase = group.y * QTILE + row_group * 8u;
    for (uint kbase = 0u; kbase < params.in_features; kbase += KCHUNK) {
        // There are four K16 x four N16 packed tiles per KCHUNK. Assign those
        // 16 independent decode jobs cyclically across the six SIMD groups.
        for (uint task = sgid; task < (KCHUNK / 16u) * NTILES; task += SGROUPS) {
            const uint kt = task / NTILES;
            const uint nt = task % NTILES;
            const uint gbase = mma_tile_gbase(kbase / 16u + kt,
                group.x * NTILES + nt, params, WORD_COUNT);
            const uint prev = trellis_word(packed + gbase, (lane + 31u) & 31u);
            const uint cur = trellis_word(packed + gbase, lane);
            const ulong window = (ulong(prev) << 32) | ulong(cur);
            const uint r0 = (lane & 3u) * 2u;
            const uint c0 = lane >> 2u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = kt * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + nt * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x, y0, y1, y2, y3;
            simdgroup_load(x, input + rbase * params.in_features + kbase + k8,
                params.in_features);
            const threadgroup half *bs = bstage + k8 * BSTRIDE;
            const uint nbase = n_group * OUTS;
            simdgroup_load(y0, bs + nbase + 0u, BSTRIDE);
            simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
            simdgroup_load(y2, bs + nbase + 16u, BSTRIDE);
            simdgroup_load(y3, bs + nbase + 24u, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x, y0, acc0);
            simdgroup_multiply_accumulate(acc1, x, y1, acc1);
            simdgroup_multiply_accumulate(acc2, x, y2, acc2);
            simdgroup_multiply_accumulate(acc3, x, y3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint cbase = group.x * 64u + n_group * OUTS;
#define KAPLUMBA_MMA_STORE_24X64(acc, chunk)                                      \
    {                                                                             \
        const uint r = rbase + lane_fm;                                            \
        if (r < params.queries) {                                                 \
            const uint c = cbase + 8u * (chunk) + lane_fn;                       \
            output[r * params.out_features + c] = (acc).thread_elements()[0];     \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
        }                                                                         \
    }
    KAPLUMBA_MMA_STORE_24X64(acc0, 0u);
    KAPLUMBA_MMA_STORE_24X64(acc1, 1u);
    KAPLUMBA_MMA_STORE_24X64(acc2, 2u);
    KAPLUMBA_MMA_STORE_24X64(acc3, 3u);
#undef KAPLUMBA_MMA_STORE_24X64
}
kernel void linear_gemm_mma_k4_32x64_4sg(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;           // four 16x16 output fragments
    constexpr uint QTILE = 32u;          // query rows per threadgroup
    constexpr uint OUTS = 32u;            // columns owned by each output half
    constexpr uint BSTRIDE = 72u;        // 64 output columns plus bank padding
    constexpr uint SGROUPS = 4u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint ROWS_SG = QTILE / 2u;  // 16 query rows per simdgroup
    const uint sgid = tid / 32u;

    constexpr uint WORD_COUNT = 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];

    const uint rbase = group.y * QTILE + (sgid & 1u) * ROWS_SG;
    // Lane -> (row, column) inside an 8x8 simdgroup_matrix, the inverse of the
    // load layout: element 0 of the lane's pair sits at (fm, fn).
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    // Eight named accumulators: two A fragments x four B fragments.
    simdgroup_float8x8 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;
    acc4.thread_elements()[0] = 0.0f; acc4.thread_elements()[1] = 0.0f;
    acc5.thread_elements()[0] = 0.0f; acc5.thread_elements()[1] = 0.0f;
    acc6.thread_elements()[0] = 0.0f; acc6.thread_elements()[1] = 0.0f;
    acc7.thread_elements()[0] = 0.0f; acc7.thread_elements()[1] = 0.0f;

    // Two ring words hold every K4 state; the second window never crosses 64 bits.
    thread uint pre[8];
    {
        #pragma unroll
        for (uint jw = 0u; jw < 4u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
            pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
            pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
        }
    }
    for (uint kbase = 0; kbase < params.in_features; kbase += KCHUNK) {
        // Mask each invalid query row before reading from the exact input
        // buffer; clamping an 8-row fragment's base still permits a later row
        // in simdgroup_load to cross the logical allocation boundary.
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = group.y * QTILE + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        #pragma unroll
        for (uint jw = 0u; jw < 4u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint r0 = (l & 3u) * 2u;
            const uint c0 = l >> 2;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Next chunk's trellis words go in flight here, so their latency is
        // covered by this chunk's multiplies. They are only consumed after the
        // closing barrier of this iteration.
        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 4u; ++jw) {
                const uint t = sgid + jw * SGROUPS;
                const uint l = tid & 31u;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
                pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
            }
        }

        // Eight MMA steps over a 64k slice: 2 A fragments x 4 B fragments.
        for (uint step = 0; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x0, x1;
            simdgroup_load(x0, astage + ((sgid & 1u) * ROWS_SG) * KCHUNK + k8, KCHUNK);
            simdgroup_load(x1, astage + ((sgid & 1u) * ROWS_SG + 8u) * KCHUNK + k8, KCHUNK);
            simdgroup_half8x8 y0, y1, y2, y3;
            const threadgroup half *bs = bstage + k8 * BSTRIDE;
            const uint nbase = (sgid >> 1u) * 32u;
            simdgroup_load(y0, bs + nbase + 0u, BSTRIDE);
            simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
            simdgroup_load(y2, bs + nbase + 16u, BSTRIDE);
            simdgroup_load(y3, bs + nbase + 24u, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
            simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
            simdgroup_multiply_accumulate(acc2, x0, y2, acc2);
            simdgroup_multiply_accumulate(acc3, x0, y3, acc3);
            simdgroup_multiply_accumulate(acc4, x1, y0, acc4);
            simdgroup_multiply_accumulate(acc5, x1, y1, acc5);
            simdgroup_multiply_accumulate(acc6, x1, y2, acc6);
            simdgroup_multiply_accumulate(acc7, x1, y3, acc7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Row = rbase + 8*rowblock + fm, column = group.x*OUTS + 8*chunk + fn +
    // element, so every store is row-guarded and a partial query block never
    // touches another row's output.
    const uint colbase = group.x * (2u * OUTS) + (sgid >> 1u) * OUTS;
#define KAPLUMBA_MMA_STORE(acc, rowoffset, chunk)                                  \
    {                                                                             \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                 \
            const uint c = colbase + 8u * (chunk) + lane_fn;                      \
            output[r * params.out_features + c] = (acc).thread_elements()[0];     \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
        }                                                                         \
    }
    KAPLUMBA_MMA_STORE(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE(acc2, 0u, 2u);
    KAPLUMBA_MMA_STORE(acc3, 0u, 3u);
    KAPLUMBA_MMA_STORE(acc4, 8u, 0u);
    KAPLUMBA_MMA_STORE(acc5, 8u, 1u);
    KAPLUMBA_MMA_STORE(acc6, 8u, 2u);
    KAPLUMBA_MMA_STORE(acc7, 8u, 3u);
#undef KAPLUMBA_MMA_STORE
}

// Forced-only T5g26 geometry: one 16-row query tile spans 64 output columns.
// Each SIMD group owns one 16-column slice, retaining the production K order.
kernel void linear_gemm_mma_k4_16x64_4sg(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;
    constexpr uint QTILE = 16u;
    constexpr uint BSTRIDE = 72u;
    constexpr uint SGROUPS = 4u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint WORD_COUNT = 32u;
    const uint sgid = tid / 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];
    const uint rbase = group.y * QTILE;
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    simdgroup_float8x8 acc0, acc1, acc2, acc3;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;

    thread uint pre[8];
    #pragma unroll
    for (uint jw = 0u; jw < 4u; ++jw) {
        const uint t = sgid + jw * SGROUPS;
        const uint l = lane;
        const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
        pre[2u * jw] = trellis_word(packed + gbase, (l + 31u) & 31u);
        pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
    }

    for (uint kbase = 0u; kbase < params.in_features; kbase += KCHUNK) {
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = rbase + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        #pragma unroll
        for (uint jw = 0u; jw < 4u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint r0 = (lane & 3u) * 2u;
            const uint c0 = lane >> 2;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 4u; ++jw) {
                const uint t = sgid + jw * SGROUPS;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES,
                    group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[2u * jw] = trellis_word(packed + gbase, (lane + 31u) & 31u);
                pre[2u * jw + 1u] = trellis_word(packed + gbase, lane);
            }
        }

        for (uint step = 0u; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x0, x1, y0, y1;
            simdgroup_load(x0, astage + k8, KCHUNK);
            simdgroup_load(x1, astage + 8u * KCHUNK + k8, KCHUNK);
            const threadgroup half *bs = bstage + k8 * BSTRIDE;
            const uint nbase = sgid * 16u;
            simdgroup_load(y0, bs + nbase, BSTRIDE);
            simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
            simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
            simdgroup_multiply_accumulate(acc2, x1, y0, acc2);
            simdgroup_multiply_accumulate(acc3, x1, y1, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint colbase = group.x * 64u + sgid * 16u;
#define KAPLUMBA_MMA_STORE_16X64(acc, rowoffset, chunk)                            \
    {                                                                              \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                  \
            const uint c = colbase + 8u * (chunk) + lane_fn;                       \
            output[r * params.out_features + c] = (acc).thread_elements()[0];      \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1];\
        }                                                                          \
    }
    KAPLUMBA_MMA_STORE_16X64(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE_16X64(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE_16X64(acc2, 8u, 0u);
    KAPLUMBA_MMA_STORE_16X64(acc3, 8u, 1u);
#undef KAPLUMBA_MMA_STORE_16X64
}

// Forced-only T5g34 layout: the same 16x64 tile, split into eight 8-column
// SIMD-group outputs to reduce each group's accumulator footprint.
kernel void linear_gemm_mma_k4_16x64_8sg(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;
    constexpr uint QTILE = 16u;
    constexpr uint BSTRIDE = 72u;
    constexpr uint SGROUPS = 8u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint WORD_COUNT = 32u;
    const uint sgid = tid / 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];
    const uint rbase = group.y * QTILE;
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    simdgroup_float8x8 acc0, acc1;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;

    thread uint pre[4];
    #pragma unroll
    for (uint jw = 0u; jw < 2u; ++jw) {
        const uint t = sgid + jw * SGROUPS;
        const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
        pre[2u * jw] = trellis_word(packed + gbase, (lane + 31u) & 31u);
        pre[2u * jw + 1u] = trellis_word(packed + gbase, lane);
    }

    for (uint kbase = 0u; kbase < params.in_features; kbase += KCHUNK) {
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = rbase + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        #pragma unroll
        for (uint jw = 0u; jw < 2u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint r0 = (lane & 3u) * 2u;
            const uint c0 = lane >> 2;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 2u; ++jw) {
                const uint t = sgid + jw * SGROUPS;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES,
                    group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[2u * jw] = trellis_word(packed + gbase, (lane + 31u) & 31u);
                pre[2u * jw + 1u] = trellis_word(packed + gbase, lane);
            }
        }

        for (uint step = 0u; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x0, x1, y;
            simdgroup_load(x0, astage + k8, KCHUNK);
            simdgroup_load(x1, astage + 8u * KCHUNK + k8, KCHUNK);
            const threadgroup half *bs = bstage + k8 * BSTRIDE + sgid * 8u;
            simdgroup_load(y, bs, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x0, y, acc0);
            simdgroup_multiply_accumulate(acc1, x1, y, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint colbase = group.x * 64u + sgid * 8u;
#define KAPLUMBA_MMA_STORE_16X64_8SG(acc, rowoffset)                              \
    {                                                                              \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                  \
            const uint c = colbase + lane_fn;                                     \
            output[r * params.out_features + c] = (acc).thread_elements()[0];      \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1];\
        }                                                                          \
    }
    KAPLUMBA_MMA_STORE_16X64_8SG(acc0, 0u);
    KAPLUMBA_MMA_STORE_16X64_8SG(acc1, 8u);
#undef KAPLUMBA_MMA_STORE_16X64_8SG
}


kernel void linear_gemm_mma_k4_32x64_4sg_tail(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;           // four 16x16 output fragments
    constexpr uint QTILE = 32u;          // query rows per threadgroup
    constexpr uint OUTS = 32u;            // columns owned by each output half
    constexpr uint BSTRIDE = 72u;        // 64 output columns plus bank padding
    constexpr uint SGROUPS = 4u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint ROWS_SG = QTILE / 2u;  // 16 query rows per simdgroup
    const uint sgid = tid / 32u;

    constexpr uint WORD_COUNT = 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];

    const uint rbase = group.y * QTILE + (sgid & 1u) * ROWS_SG;
    // Lane -> (row, column) inside an 8x8 simdgroup_matrix, the inverse of the
    // load layout: element 0 of the lane's pair sits at (fm, fn).
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    // Eight named accumulators: two A fragments x four B fragments.
    simdgroup_float8x8 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;
    acc4.thread_elements()[0] = 0.0f; acc4.thread_elements()[1] = 0.0f;
    acc5.thread_elements()[0] = 0.0f; acc5.thread_elements()[1] = 0.0f;
    acc6.thread_elements()[0] = 0.0f; acc6.thread_elements()[1] = 0.0f;
    acc7.thread_elements()[0] = 0.0f; acc7.thread_elements()[1] = 0.0f;

    // Two ring words hold every K4 state; the second window never crosses 64 bits.
    thread uint pre[8];
    {
        #pragma unroll
        for (uint jw = 0u; jw < 4u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
            pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
            pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
        }
    }
    for (uint kbase = 0; kbase < params.in_features; kbase += KCHUNK) {
        // Mask each invalid query row before reading from the exact input
        // buffer; clamping an 8-row fragment's base still permits a later row
        // in simdgroup_load to cross the logical allocation boundary.
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = group.y * QTILE + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        #pragma unroll
        for (uint jw = 0u; jw < 4u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint r0 = (l & 3u) * 2u;
            const uint c0 = l >> 2;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Next chunk's trellis words go in flight here, so their latency is
        // covered by this chunk's multiplies. They are only consumed after the
        // closing barrier of this iteration.
        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 4u; ++jw) {
                const uint t = sgid + jw * SGROUPS;
                const uint l = tid & 31u;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
                pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
            }
        }

        // Skip only row fragments that contain no live query. Branches are
        // SIMD-group uniform; threadgroup barriers remain unconditional.
        if (rbase < params.queries) {
            for (uint step = 0; step < KCHUNK / 8u; ++step) {
                const uint k8 = step * 8u;
                simdgroup_half8x8 x0;
                simdgroup_load(x0, astage + ((sgid & 1u) * ROWS_SG) * KCHUNK + k8, KCHUNK);
                simdgroup_half8x8 y0, y1, y2, y3;
                const threadgroup half *bs = bstage + k8 * BSTRIDE;
                const uint nbase = (sgid >> 1u) * 32u;
                simdgroup_load(y0, bs + nbase + 0u, BSTRIDE);
                simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
                simdgroup_load(y2, bs + nbase + 16u, BSTRIDE);
                simdgroup_load(y3, bs + nbase + 24u, BSTRIDE);
                simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
                simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
                simdgroup_multiply_accumulate(acc2, x0, y2, acc2);
                simdgroup_multiply_accumulate(acc3, x0, y3, acc3);
                if (rbase + 8u < params.queries) {
                    simdgroup_half8x8 x1;
                    simdgroup_load(x1, astage + ((sgid & 1u) * ROWS_SG + 8u) * KCHUNK + k8, KCHUNK);
                    simdgroup_multiply_accumulate(acc4, x1, y0, acc4);
                    simdgroup_multiply_accumulate(acc5, x1, y1, acc5);
                    simdgroup_multiply_accumulate(acc6, x1, y2, acc6);
                    simdgroup_multiply_accumulate(acc7, x1, y3, acc7);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Row = rbase + 8*rowblock + fm, column = group.x*OUTS + 8*chunk + fn +
    // element, so every store is row-guarded and a partial query block never
    // touches another row's output.
    const uint colbase = group.x * (2u * OUTS) + (sgid >> 1u) * OUTS;
#define KAPLUMBA_MMA_STORE(acc, rowoffset, chunk)                                  \
    {                                                                             \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                 \
            const uint c = colbase + 8u * (chunk) + lane_fn;                      \
            output[r * params.out_features + c] = (acc).thread_elements()[0];     \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
        }                                                                         \
    }
    KAPLUMBA_MMA_STORE(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE(acc2, 0u, 2u);
    KAPLUMBA_MMA_STORE(acc3, 0u, 3u);
    KAPLUMBA_MMA_STORE(acc4, 8u, 0u);
    KAPLUMBA_MMA_STORE(acc5, 8u, 1u);
    KAPLUMBA_MMA_STORE(acc6, 8u, 2u);
    KAPLUMBA_MMA_STORE(acc7, 8u, 3u);
#undef KAPLUMBA_MMA_STORE
}


kernel void linear_gemm_mma_k4_64x64_8sg_tail(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;           // four 16x16 output fragments
    constexpr uint QTILE = 64u;          // query rows per threadgroup
    constexpr uint OUTS = 32u;            // columns owned by each output half
    constexpr uint BSTRIDE = 72u;        // 64 output columns plus bank padding
    constexpr uint SGROUPS = 8u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint ROWS_SG = QTILE / 4u;  // 16 query rows per simdgroup
    const uint sgid = tid / 32u;

    constexpr uint WORD_COUNT = 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];

    const uint rbase = group.y * QTILE + (sgid & 3u) * ROWS_SG;
    // Lane -> (row, column) inside an 8x8 simdgroup_matrix, the inverse of the
    // load layout: element 0 of the lane's pair sits at (fm, fn).
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    // Eight named accumulators: two A fragments x four B fragments.
    simdgroup_float8x8 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;
    acc4.thread_elements()[0] = 0.0f; acc4.thread_elements()[1] = 0.0f;
    acc5.thread_elements()[0] = 0.0f; acc5.thread_elements()[1] = 0.0f;
    acc6.thread_elements()[0] = 0.0f; acc6.thread_elements()[1] = 0.0f;
    acc7.thread_elements()[0] = 0.0f; acc7.thread_elements()[1] = 0.0f;

    // Two ring words hold every K4 state; the second window never crosses 64 bits.
    thread uint pre[4];
    {
        #pragma unroll
        for (uint jw = 0u; jw < 2u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
            pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
            pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
        }
    }
    for (uint kbase = 0; kbase < params.in_features; kbase += KCHUNK) {
        // Mask each invalid query row before reading from the exact input
        // buffer; clamping an 8-row fragment's base still permits a later row
        // in simdgroup_load to cross the logical allocation boundary.
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = group.y * QTILE + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        #pragma unroll
        for (uint jw = 0u; jw < 2u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint r0 = (l & 3u) * 2u;
            const uint c0 = l >> 2;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Next chunk's trellis words go in flight here, so their latency is
        // covered by this chunk's multiplies. They are only consumed after the
        // closing barrier of this iteration.
        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 2u; ++jw) {
                const uint t = sgid + jw * SGROUPS;
                const uint l = tid & 31u;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
                pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
            }
        }

        // Skip only row fragments that contain no live query. Branches are
        // SIMD-group uniform; threadgroup barriers remain unconditional.
        if (rbase < params.queries) {
            for (uint step = 0; step < KCHUNK / 8u; ++step) {
                const uint k8 = step * 8u;
                simdgroup_half8x8 x0;
                simdgroup_load(x0, astage + ((sgid & 3u) * ROWS_SG) * KCHUNK + k8, KCHUNK);
                simdgroup_half8x8 y0, y1, y2, y3;
                const threadgroup half *bs = bstage + k8 * BSTRIDE;
                const uint nbase = (sgid >> 2u) * 32u;
                simdgroup_load(y0, bs + nbase + 0u, BSTRIDE);
                simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
                simdgroup_load(y2, bs + nbase + 16u, BSTRIDE);
                simdgroup_load(y3, bs + nbase + 24u, BSTRIDE);
                simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
                simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
                simdgroup_multiply_accumulate(acc2, x0, y2, acc2);
                simdgroup_multiply_accumulate(acc3, x0, y3, acc3);
                if (rbase + 8u < params.queries) {
                    simdgroup_half8x8 x1;
                    simdgroup_load(x1, astage + ((sgid & 3u) * ROWS_SG + 8u) * KCHUNK + k8, KCHUNK);
                    simdgroup_multiply_accumulate(acc4, x1, y0, acc4);
                    simdgroup_multiply_accumulate(acc5, x1, y1, acc5);
                    simdgroup_multiply_accumulate(acc6, x1, y2, acc6);
                    simdgroup_multiply_accumulate(acc7, x1, y3, acc7);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Row = rbase + 8*rowblock + fm, column = group.x*OUTS + 8*chunk + fn +
    // element, so every store is row-guarded and a partial query block never
    // touches another row's output.
    const uint colbase = group.x * (2u * OUTS) + (sgid >> 2u) * OUTS;
#define KAPLUMBA_MMA_STORE(acc, rowoffset, chunk)                                  \
    {                                                                             \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                 \
            const uint c = colbase + 8u * (chunk) + lane_fn;                      \
            output[r * params.out_features + c] = (acc).thread_elements()[0];     \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
        }                                                                         \
    }
    KAPLUMBA_MMA_STORE(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE(acc2, 0u, 2u);
    KAPLUMBA_MMA_STORE(acc3, 0u, 3u);
    KAPLUMBA_MMA_STORE(acc4, 8u, 0u);
    KAPLUMBA_MMA_STORE(acc5, 8u, 1u);
    KAPLUMBA_MMA_STORE(acc6, 8u, 2u);
    KAPLUMBA_MMA_STORE(acc7, 8u, 3u);
#undef KAPLUMBA_MMA_STORE
}

kernel void linear_gemm_mma_k4_32x32_4sg(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 2u;           // two 16-column fragments
    constexpr uint QTILE = 32u;
    constexpr uint OUTS = 32u;
    constexpr uint BSTRIDE = 40u;         // 32 output columns plus padding
    constexpr uint SGROUPS = 4u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint ROWS_SG = QTILE / 2u;
    const uint sgid = tid / 32u;
    constexpr uint WORD_COUNT = 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];
    const uint rbase = group.y * QTILE + (sgid & 1u) * ROWS_SG;
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    simdgroup_float8x8 acc0, acc1, acc2, acc3;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;

    thread uint pre[4];
    {
        #pragma unroll
        for (uint jw = 0u; jw < 2u; ++jw) {
            const uint t = tid / 32u + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
            pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
            pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
        }
    }
    for (uint kbase = 0; kbase < params.in_features; kbase += KCHUNK) {
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = group.y * QTILE + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        #pragma unroll
        for (uint jw = 0u; jw < 2u; ++jw) {
            const uint t = tid / 32u + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint r0 = (l & 3u) * 2u;
            const uint c0 = l >> 2;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    {
                        bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                            half(float(as_type<half>((ushort)v) +
                                       as_type<half>((ushort)(v >> 16))));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 2u; ++jw) {
                const uint t = tid / 32u + jw * SGROUPS;
                const uint l = tid & 31u;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
                pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
            }
        }

        for (uint step = 0; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x0, x1, y0, y1;
            simdgroup_load(x0, astage + ((sgid & 1u) * ROWS_SG) * KCHUNK + k8, KCHUNK);
            simdgroup_load(x1, astage + ((sgid & 1u) * ROWS_SG + 8u) * KCHUNK + k8, KCHUNK);
            const threadgroup half *bs = bstage + k8 * BSTRIDE;
            const uint nbase = (sgid >> 1u) * 16u;
            simdgroup_load(y0, bs + nbase, BSTRIDE);
            simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
            simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
            simdgroup_multiply_accumulate(acc2, x1, y0, acc2);
            simdgroup_multiply_accumulate(acc3, x1, y1, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint colbase = group.x * OUTS + (sgid >> 1u) * 16u;
#define KAPLUMBA_MMA_STORE_32(acc, rowoffset, chunk)                               \
    {                                                                              \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                  \
            const uint c = colbase + 8u * (chunk) + lane_fn;                       \
            output[r * params.out_features + c] = (acc).thread_elements()[0];      \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1];\
        }                                                                          \
    }
    KAPLUMBA_MMA_STORE_32(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE_32(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE_32(acc2, 8u, 0u);
    KAPLUMBA_MMA_STORE_32(acc3, 8u, 1u);
#undef KAPLUMBA_MMA_STORE_32
}

kernel void linear_gemm_mma_k4_64x64_8sg_direct_a(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;           // four 16x16 output fragments
    constexpr uint QTILE = 64u;          // query rows per threadgroup
    constexpr uint OUTS = 32u;            // columns owned by each output half
    constexpr uint BSTRIDE = 72u;        // 64 output columns plus bank padding
    constexpr uint SGROUPS = 8u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint ROWS_SG = QTILE / 4u;  // 16 query rows per simdgroup
    const uint sgid = tid / 32u;

    constexpr uint WORD_COUNT = 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];

    const uint rbase = group.y * QTILE + (sgid & 3u) * ROWS_SG;
    // Lane -> (row, column) inside an 8x8 simdgroup_matrix, the inverse of the
    // load layout: element 0 of the lane's pair sits at (fm, fn).
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    // Eight named accumulators: two A fragments x four B fragments.
    simdgroup_float8x8 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;
    acc4.thread_elements()[0] = 0.0f; acc4.thread_elements()[1] = 0.0f;
    acc5.thread_elements()[0] = 0.0f; acc5.thread_elements()[1] = 0.0f;
    acc6.thread_elements()[0] = 0.0f; acc6.thread_elements()[1] = 0.0f;
    acc7.thread_elements()[0] = 0.0f; acc7.thread_elements()[1] = 0.0f;

    // Two ring words hold every K4 state; the second window never crosses 64 bits.
    thread uint pre[4];
    {
        #pragma unroll
        for (uint jw = 0u; jw < 2u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
            pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
            pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
        }
    }
    for (uint kbase = 0; kbase < params.in_features; kbase += KCHUNK) {
        #pragma unroll
        for (uint jw = 0u; jw < 2u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint r0 = (l & 3u) * 2u;
            const uint c0 = l >> 2;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Next chunk's trellis words go in flight here, so their latency is
        // covered by this chunk's multiplies. They are only consumed after the
        // closing barrier of this iteration.
        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 2u; ++jw) {
                const uint t = sgid + jw * SGROUPS;
                const uint l = tid & 31u;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[2u * jw + 0u] = trellis_word(packed + gbase, (l + 31u) & 31u);
                pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
            }
        }

        // Skip only row fragments that contain no live query. Branches are
        // SIMD-group uniform; threadgroup barriers remain unconditional.
        if (rbase < params.queries) {
            for (uint step = 0; step < KCHUNK / 8u; ++step) {
                const uint k8 = step * 8u;
                simdgroup_half8x8 x0;
                simdgroup_load(x0, input + rbase * params.in_features + kbase + k8, params.in_features);
                simdgroup_half8x8 y0, y1, y2, y3;
                const threadgroup half *bs = bstage + k8 * BSTRIDE;
                const uint nbase = (sgid >> 2u) * 32u;
                simdgroup_load(y0, bs + nbase + 0u, BSTRIDE);
                simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
                simdgroup_load(y2, bs + nbase + 16u, BSTRIDE);
                simdgroup_load(y3, bs + nbase + 24u, BSTRIDE);
                simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
                simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
                simdgroup_multiply_accumulate(acc2, x0, y2, acc2);
                simdgroup_multiply_accumulate(acc3, x0, y3, acc3);
                if (rbase + 8u < params.queries) {
                    simdgroup_half8x8 x1;
                    simdgroup_load(x1, input + (rbase + 8u) * params.in_features + kbase + k8, params.in_features);
                    simdgroup_multiply_accumulate(acc4, x1, y0, acc4);
                    simdgroup_multiply_accumulate(acc5, x1, y1, acc5);
                    simdgroup_multiply_accumulate(acc6, x1, y2, acc6);
                    simdgroup_multiply_accumulate(acc7, x1, y3, acc7);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Row = rbase + 8*rowblock + fm, column = group.x*OUTS + 8*chunk + fn +
    // element, so every store is row-guarded and a partial query block never
    // touches another row's output.
    const uint colbase = group.x * (2u * OUTS) + (sgid >> 2u) * OUTS;
#define KAPLUMBA_MMA_STORE(acc, rowoffset, chunk)                                  \
    {                                                                             \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                 \
            const uint c = colbase + 8u * (chunk) + lane_fn;                      \
            output[r * params.out_features + c] = (acc).thread_elements()[0];     \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
        }                                                                         \
    }
    KAPLUMBA_MMA_STORE(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE(acc2, 0u, 2u);
    KAPLUMBA_MMA_STORE(acc3, 0u, 3u);
    KAPLUMBA_MMA_STORE(acc4, 8u, 0u);
    KAPLUMBA_MMA_STORE(acc5, 8u, 1u);
    KAPLUMBA_MMA_STORE(acc6, 8u, 2u);
    KAPLUMBA_MMA_STORE(acc7, 8u, 3u);
#undef KAPLUMBA_MMA_STORE
}

// T5g22: 48 query rows x 64 output columns in six SIMD groups. Three groups
// own one 16-row band each and two groups split the 64 output columns into
// 32-column halves, so every group owns a 16x32 output tile. Activation
// fragments are read straight from the transformed input, exactly like the
// 64x64/8SG Direct-A route, so the two kernels differ only in tile shape.
kernel void linear_gemm_mma_k4_48x64_6sg_direct_a(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;           // four 16x16 output fragments
    constexpr uint QTILE = 48u;           // query rows per threadgroup
    constexpr uint OUTS = 32u;            // columns owned by each output half
    constexpr uint BSTRIDE = 72u;         // 64 output columns plus bank padding
    constexpr uint SGROUPS = 6u;
    constexpr uint ROWS_SG = 16u;         // query rows per simdgroup
    constexpr uint WORD_COUNT = 32u;
    const uint sgid = tid / 32u;
    const uint half_id = sgid / 3u;       // output half: 0 or 1
    const uint row_group = sgid % 3u;     // 16-row band: 0, 1 or 2
    const uint rbase = group.y * QTILE + row_group * ROWS_SG;
    // Lane -> (row, column) inside an 8x8 simdgroup_matrix, the inverse of the
    // load layout: element 0 of the lane's pair sits at (fm, fn).
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    // Eight named accumulators: two A fragments x four B fragments.
    simdgroup_float8x8 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;
    acc4.thread_elements()[0] = 0.0f; acc4.thread_elements()[1] = 0.0f;
    acc5.thread_elements()[0] = 0.0f; acc5.thread_elements()[1] = 0.0f;
    acc6.thread_elements()[0] = 0.0f; acc6.thread_elements()[1] = 0.0f;
    acc7.thread_elements()[0] = 0.0f; acc7.thread_elements()[1] = 0.0f;

    thread uint pre[6];
    #pragma unroll
    for (uint jw = 0u; jw < 3u; ++jw) {
        const uint t = sgid + jw * SGROUPS;
        const uint l = tid & 31u;
        if (t < 16u) {
            const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
            pre[2u * jw] = trellis_word(packed + gbase, (l + 31u) & 31u);
            pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
        }
    }

    for (uint kbase = 0u; kbase < params.in_features; kbase += KCHUNK) {
        #pragma unroll
        for (uint jw = 0u; jw < 3u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            if (t >= 16u) {
                continue;
            }
            const uint r0 = (l & 3u) * 2u;
            const uint c0 = l >> 2u;
            const ulong window = (ulong(pre[2u * jw]) << 32) | ulong(pre[2u * jw + 1u]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 3u; ++jw) {
                const uint t = sgid + jw * SGROUPS;
                const uint l = tid & 31u;
                if (t < 16u) {
                    const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES,
                        group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                    pre[2u * jw] = trellis_word(packed + gbase, (l + 31u) & 31u);
                    pre[2u * jw + 1u] = trellis_word(packed + gbase, l);
                }
            }
        }

        for (uint step = 0u; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x0;
            simdgroup_load(x0, input + rbase * params.in_features + kbase + k8, params.in_features);
            simdgroup_half8x8 y0, y1, y2, y3;
            const threadgroup half *bs = bstage + k8 * BSTRIDE;
            const uint nbase = half_id * 32u;
            simdgroup_load(y0, bs + nbase, BSTRIDE);
            simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
            simdgroup_load(y2, bs + nbase + 16u, BSTRIDE);
            simdgroup_load(y3, bs + nbase + 24u, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
            simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
            simdgroup_multiply_accumulate(acc2, x0, y2, acc2);
            simdgroup_multiply_accumulate(acc3, x0, y3, acc3);
            if (rbase + 8u < params.queries) {
                simdgroup_half8x8 x1;
                simdgroup_load(x1, input + (rbase + 8u) * params.in_features + kbase + k8, params.in_features);
                simdgroup_multiply_accumulate(acc4, x1, y0, acc4);
                simdgroup_multiply_accumulate(acc5, x1, y1, acc5);
                simdgroup_multiply_accumulate(acc6, x1, y2, acc6);
                simdgroup_multiply_accumulate(acc7, x1, y3, acc7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint colbase = group.x * (2u * OUTS) + half_id * OUTS;
    #define KAPLUMBA_MMA_STORE_48(acc, rowoffset, chunk) \
        { \
            const uint r = rbase + (rowoffset) + lane_fm; \
            const uint c = colbase + 8u * (chunk) + lane_fn; \
            if (r < params.queries) { \
                output[r * params.out_features + c] = (acc).thread_elements()[0]; \
                output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
            } \
        }
    KAPLUMBA_MMA_STORE_48(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE_48(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE_48(acc2, 0u, 2u);
    KAPLUMBA_MMA_STORE_48(acc3, 0u, 3u);
    KAPLUMBA_MMA_STORE_48(acc4, 8u, 0u);
    KAPLUMBA_MMA_STORE_48(acc5, 8u, 1u);
    KAPLUMBA_MMA_STORE_48(acc6, 8u, 2u);
    KAPLUMBA_MMA_STORE_48(acc7, 8u, 3u);
    #undef KAPLUMBA_MMA_STORE_48
}
kernel void linear_gemm_mma_k4_32x64_4sg_word_share(
    const device ushort *packed [[buffer(0)]],
    const device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant LinearParams &params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint KCHUNK = 64u;
    constexpr uint NTILES = 4u;           // four 16x16 output fragments
    constexpr uint QTILE = 32u;          // query rows per threadgroup
    constexpr uint OUTS = 32u;            // columns owned by each output half
    constexpr uint BSTRIDE = 72u;        // 64 output columns plus bank padding
    constexpr uint SGROUPS = 4u;
    constexpr uint THREADS = SGROUPS * 32u;
    constexpr uint ROWS_SG = QTILE / 2u;  // 16 query rows per simdgroup
    const uint sgid = tid / 32u;

    constexpr uint WORD_COUNT = 32u;

    threadgroup half bstage[KCHUNK * BSTRIDE];
    threadgroup half astage[QTILE * KCHUNK];

    const uint rbase = group.y * QTILE + (sgid & 1u) * ROWS_SG;
    // Lane -> (row, column) inside an 8x8 simdgroup_matrix, the inverse of the
    // load layout: element 0 of the lane's pair sits at (fm, fn).
    const uint lane = tid & 31u;
    const uint lane_fm = (lane >> 2 & 4u) + (lane >> 1 & 3u);
    const uint lane_fn = (lane >> 2 & 2u) << 1 | (lane & 1u) << 1;

    // Eight named accumulators: two A fragments x four B fragments.
    simdgroup_float8x8 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    acc0.thread_elements()[0] = 0.0f; acc0.thread_elements()[1] = 0.0f;
    acc1.thread_elements()[0] = 0.0f; acc1.thread_elements()[1] = 0.0f;
    acc2.thread_elements()[0] = 0.0f; acc2.thread_elements()[1] = 0.0f;
    acc3.thread_elements()[0] = 0.0f; acc3.thread_elements()[1] = 0.0f;
    acc4.thread_elements()[0] = 0.0f; acc4.thread_elements()[1] = 0.0f;
    acc5.thread_elements()[0] = 0.0f; acc5.thread_elements()[1] = 0.0f;
    acc6.thread_elements()[0] = 0.0f; acc6.thread_elements()[1] = 0.0f;
    acc7.thread_elements()[0] = 0.0f; acc7.thread_elements()[1] = 0.0f;

    // Two ring words hold every K4 state; the second window never crosses 64 bits.
    thread uint pre[4];
    {
        #pragma unroll
        for (uint jw = 0u; jw < 4u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint gbase = mma_tile_gbase(t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
            pre[jw] = trellis_word(packed + gbase, l);
        }
    }
    for (uint kbase = 0; kbase < params.in_features; kbase += KCHUNK) {
        // Mask each invalid query row before reading from the exact input
        // buffer; clamping an 8-row fragment's base still permits a later row
        // in simdgroup_load to cross the logical allocation boundary.
        for (uint i = tid; i < QTILE * KCHUNK; i += THREADS) {
            const uint row = i / KCHUNK;
            const uint kk = i % KCHUNK;
            const uint query = group.y * QTILE + row;
            astage[i] = query < params.queries
                ? input[query * params.in_features + kbase + kk]
                : half(0.0f);
        }
        #pragma unroll
        for (uint jw = 0u; jw < 4u; ++jw) {
            const uint t = sgid + jw * SGROUPS;
            const uint l = tid & 31u;
            const uint r0 = (l & 3u) * 2u;
            const uint c0 = l >> 2;
            const uint current = pre[jw];
            const uint previous = simd_shuffle(current, ushort((l + 31u) & 31u));
            const ulong window = (ulong(previous) << 32) | ulong(current);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint rr = (t / NTILES) * 16u + r0 + (j & 1u) + ((j >> 1u) << 3u);
                #pragma unroll
                for (uint dc = 0u; dc < 2u; ++dc) {
                    const uint i = j + 4u * dc;
                    const uint state = uint((window >> (28u - 4u * i)) & 0xffffu);
                    uint v = state * 0xCBAC1FEDu;
                    v = 0x3b603b60u ^ (v & 0x8fff8fffu);
                    bstage[rr * BSTRIDE + (t % NTILES) * 16u + c0 + dc * 8u] =
                        half(float(as_type<half>((ushort)v) +
                                   as_type<half>((ushort)(v >> 16))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Next chunk's trellis words go in flight here, so their latency is
        // covered by this chunk's multiplies. They are only consumed after the
        // closing barrier of this iteration.
        if (kbase + KCHUNK < params.in_features) {
            #pragma unroll
            for (uint jw = 0u; jw < 4u; ++jw) {
                const uint t = sgid + jw * SGROUPS;
                const uint l = tid & 31u;
                const uint gbase = mma_tile_gbase((kbase + KCHUNK) / 16u + t / NTILES, group.x * NTILES + (t % NTILES), params, WORD_COUNT);
                pre[jw] = trellis_word(packed + gbase, l);
            }
        }

        // Eight MMA steps over a 64k slice: 2 A fragments x 4 B fragments.
        for (uint step = 0; step < KCHUNK / 8u; ++step) {
            const uint k8 = step * 8u;
            simdgroup_half8x8 x0, x1;
            simdgroup_load(x0, astage + ((sgid & 1u) * ROWS_SG) * KCHUNK + k8, KCHUNK);
            simdgroup_load(x1, astage + ((sgid & 1u) * ROWS_SG + 8u) * KCHUNK + k8, KCHUNK);
            simdgroup_half8x8 y0, y1, y2, y3;
            const threadgroup half *bs = bstage + k8 * BSTRIDE;
            const uint nbase = (sgid >> 1u) * 32u;
            simdgroup_load(y0, bs + nbase + 0u, BSTRIDE);
            simdgroup_load(y1, bs + nbase + 8u, BSTRIDE);
            simdgroup_load(y2, bs + nbase + 16u, BSTRIDE);
            simdgroup_load(y3, bs + nbase + 24u, BSTRIDE);
            simdgroup_multiply_accumulate(acc0, x0, y0, acc0);
            simdgroup_multiply_accumulate(acc1, x0, y1, acc1);
            simdgroup_multiply_accumulate(acc2, x0, y2, acc2);
            simdgroup_multiply_accumulate(acc3, x0, y3, acc3);
            simdgroup_multiply_accumulate(acc4, x1, y0, acc4);
            simdgroup_multiply_accumulate(acc5, x1, y1, acc5);
            simdgroup_multiply_accumulate(acc6, x1, y2, acc6);
            simdgroup_multiply_accumulate(acc7, x1, y3, acc7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Row = rbase + 8*rowblock + fm, column = group.x*OUTS + 8*chunk + fn +
    // element, so every store is row-guarded and a partial query block never
    // touches another row's output.
    const uint colbase = group.x * (2u * OUTS) + (sgid >> 1u) * OUTS;
#define KAPLUMBA_MMA_STORE(acc, rowoffset, chunk)                                  \
    {                                                                             \
        const uint r = rbase + (rowoffset) + lane_fm;                              \
        if (r < params.queries) {                                                 \
            const uint c = colbase + 8u * (chunk) + lane_fn;                      \
            output[r * params.out_features + c] = (acc).thread_elements()[0];     \
            output[r * params.out_features + c + 1u] = (acc).thread_elements()[1]; \
        }                                                                         \
    }
    KAPLUMBA_MMA_STORE(acc0, 0u, 0u);
    KAPLUMBA_MMA_STORE(acc1, 0u, 1u);
    KAPLUMBA_MMA_STORE(acc2, 0u, 2u);
    KAPLUMBA_MMA_STORE(acc3, 0u, 3u);
    KAPLUMBA_MMA_STORE(acc4, 8u, 0u);
    KAPLUMBA_MMA_STORE(acc5, 8u, 1u);
    KAPLUMBA_MMA_STORE(acc6, 8u, 2u);
    KAPLUMBA_MMA_STORE(acc7, 8u, 3u);
#undef KAPLUMBA_MMA_STORE
}
