// Frozen MCG helper oracle from 8f31dfb, before T89. Keep independent of production.
static inline void extract_v_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8]) {
    const uint A_hi = (wa << sh0) | (wb >> rsh0), A_lo = wb << sh0;
    uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
    c0 = 0x3b603b60u ^ ((c0 * 0xCBAC1FEDu) & 0x8fff8fffu);
    half2 h0 = as_type<half2>(c0.x), h1 = as_type<half2>(c0.y), h2 = as_type<half2>(c0.z), h3 = as_type<half2>(c0.w);
    v[0] = float(h0.x + h0.y); v[1] = float(h1.x + h1.y); v[2] = float(h2.x + h2.y); v[3] = float(h3.x + h3.y);
    uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
    c1 = 0x3b603b60u ^ ((c1 * 0xCBAC1FEDu) & 0x8fff8fffu);
    half2 h4 = as_type<half2>(c1.x), h5 = as_type<half2>(c1.y), h6 = as_type<half2>(c1.z), h7 = as_type<half2>(c1.w);
    v[4] = float(h4.x + h4.y); v[5] = float(h5.x + h5.y); v[6] = float(h6.x + h6.y); v[7] = float(h7.x + h7.y);
}

// A four-lane group needs four adjacent words from the 24-word 3-bit ring.
// Each lane loads one word; the final lane obtains its left neighbor with an
// indexed quad shuffle. `quad_lane` is allowed to vary across the group.
static inline uint2 load_indexed_quad_words(
    const device uint *tile,
    uint word,
    uint target_lane,
    bool last_lane) {
    const uint own = tile[word];
    const uint neighbor = quad_shuffle(own, ushort(target_lane));
    return last_lane ? uint2(neighbor, own) : uint2(own, neighbor);
}

// Scalar MCG path for kernels whose contract requires raw-f32 identity with
// decode_state_mcg at each state. Keep its half2 add and float conversion at
// the same scalar call site while replacing only the 64-bit state window.
static inline uint extract_state_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, uint i) {
    const uint A_hi = (wa << sh0) | (wb >> rsh0);
    const uint A_lo = wb << sh0;
    if (i < 6u) return (A_hi >> (16u - 3u * i)) & 0xffffu;
    if (i == 6u) return ((A_hi << 2u) | (A_lo >> 30u)) & 0xffffu;
    return ((A_hi << 5u) | (A_lo >> 27u)) & 0xffffu;
}

static inline void extract_v_mcg_32_scalar(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8]) {
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        v[i] = decode_state_mcg(extract_state_mcg_32(wa, wb, sh0, rsh0, i));
    }
}



static inline void extract_v_mcg_fast(ulong A, thread float v[8]) {
    const uint A_hi = uint(A >> 32);
    const uint A_lo = uint(A);
    v[0] = decode_state_mcg((A_hi >> 16) & 0xffffu);
    v[1] = decode_state_mcg((A_hi >> 13) & 0xffffu);
    v[2] = decode_state_mcg((A_hi >> 10) & 0xffffu);
    v[3] = decode_state_mcg((A_hi >> 7) & 0xffffu);
    v[4] = decode_state_mcg((A_hi >> 4) & 0xffffu);
    v[5] = decode_state_mcg((A_hi >> 1) & 0xffffu);
    v[6] = decode_state_mcg(((A_hi << 2) | (A_lo >> 30)) & 0xffffu);
    v[7] = decode_state_mcg(((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
}

