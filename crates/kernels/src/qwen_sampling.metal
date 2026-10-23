#include <metal_stdlib>
using namespace metal;

#define SAMPLE_CANDIDATES 4096u
#define SAMPLE_STAGE 4096u

struct QwenSampleTopKParams {
    uint count;
    uint k_padded;
    uint blocks;
    uint per_block;
    float repetition_penalty;
    float presence_penalty;
};

static inline uint sample_float_key(float value) {
    if (isnan(value)) {
        return 0u;
    }
    uint bits = as_type<uint>(value == 0.0f ? 0.0f : value);
    return bits ^ ((int(bits) >> 31) | 0x80000000u);
}

static inline void sample_bitonic_pairs(
    threadgroup uint *keys,
    threadgroup uint *idx,
    uint n,
    uint lid,
    uint tgdim) {
    for (uint k = 2u; k <= n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = lid; i < n; i += tgdim) {
                const uint partner = i ^ j;
                if (partner > i) {
                    const uint a = keys[i];
                    const uint b = keys[partner];
                    const uint ia = idx[i];
                    const uint ib = idx[partner];
                    const bool take_b = (b > a) || (b == a && ib < ia);
                    const bool ascending = (i & k) != 0u;
                    if (take_b != ascending) {
                        keys[i] = b;
                        keys[partner] = a;
                        idx[i] = ib;
                        idx[partner] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qwen_sample_topk_presence(
    const device half *logits [[buffer(0)]],
    device ulong *candidates [[buffer(1)]],
    const device uint *repetition_membership [[buffer(2)]],
    const device uint *presence_membership [[buffer(3)]],
    constant QwenSampleTopKParams &params [[buffer(4)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgdim [[threads_per_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup uint keys[SAMPLE_CANDIDATES];
    threadgroup uint indices[SAMPLE_CANDIDATES];

    const uint lo = tgid * params.per_block;
    const uint hi = min(lo + params.per_block, params.count);
    for (uint i = lid; i < SAMPLE_STAGE; i += tgdim) {
        const uint element = lo + i;
        if (element < hi) {
            float value = float(logits[element]);
            const uint mask = 1u << (element & 31u);
            if ((presence_membership[element >> 5] & mask) != 0u) {
                value -= params.presence_penalty;
            }
            if (params.repetition_penalty != 1.0f &&
                (repetition_membership[element >> 5] & mask) != 0u) {
                value = value > 0.0f ? value / params.repetition_penalty :
                    (value < 0.0f ? value * params.repetition_penalty : value);
            }
            keys[i] = sample_float_key(value);
            indices[i] = i;
        } else {
            keys[i] = 0u;
            indices[i] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sample_bitonic_pairs(keys, indices, SAMPLE_STAGE, lid, tgdim);
    for (uint rank = lid; rank < params.k_padded; rank += tgdim) {
        candidates[tgid * params.k_padded + rank] =
            (ulong(keys[rank]) << 32) | ulong(indices[rank]);
    }
}

kernel void qwen_sample_presence_update(
    const device uint *token [[buffer(0)]],
    device atomic_uint *presence_membership [[buffer(1)]],
    constant uint &vocab [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) {
        return;
    }
    const uint id = token[0];
    if (id < vocab) {
        atomic_fetch_or_explicit(
            &presence_membership[id >> 5], 1u << (id & 31u), memory_order_relaxed);
    }
}

kernel void qwen_sample_presence_clear(
    device atomic_uint *presence_membership [[buffer(0)]],
    constant uint &word_count [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < word_count) {
        atomic_store_explicit(&presence_membership[tid], 0u, memory_order_relaxed);
    }
}
