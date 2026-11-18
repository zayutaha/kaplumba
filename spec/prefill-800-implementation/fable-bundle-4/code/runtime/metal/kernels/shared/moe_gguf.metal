// GGUF MoE experts on the staged decode tile (kernels/common/gguf_staged_tile.h); the Apple9 register form is in
// kernels/decode/linear_gguf_sgmatrix.metal.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

// MoE experts (ops/MoE.cpp; kernels/shared/moe.metal groups the rows): threadgroup (x, y) computes
// 64 columns of tile y with the weights of the tile's expert (moe_gguf_segment) of a block whose shared expert is
// Shared slices (each instance's slices suffix, ops::kCompiledMoeRoutings), in the format the tile picks
// at run time: on a 16-core M5 Pro one run-time-format dispatch over two segments is within -11..+8% of a dispatch
// per format (23040x2048 Q4_K and 92160x512 Q5_K, one to four lanes). aux is the gate of the up pass.
// Two simdgroups each stream their own 32 columns through the decode tile, grid (N / 64, tiles), on 8-row tiles
// (decode steps, short prefill chunks) or 32-row tiles (longer chunks, ops::moeGgufPrefillTile), where a tile runs the
// 8-, 16- or 32-row matmul that holds its live rows (moe_live_rows): an expert's last tile is mostly partial. On the
// 35B's real prefill routes the 32-row tiles take 17-30% less time than 64-row tiles sharing one 64-column stage over
// four 16-row simdgroups (512 and 2048 rows, 16-core M5 Pro). An expert's only tile of at most MOE_GGUF_COLUMN_ROWS
// live rows runs the column tile instead (kernels/common/gguf_column_tile.h, moe_column_tile), each lane one of the
// simdgroup's columns over the live rows: routes spread over many experts leave most decode tiles at one or two rows,
// where the staged tile's padded matmul steps bound it.
template <ushort Rows, GgufEpilogue Ep, uint Shared, bool B2 = false, bool Sabotage = false, bool Dbg = false>
inline void moe_gguf_expert_tile(device bfloat *input, device const MoeTileDescriptor *tiles,
                                 device const uint *tile_count, device uchar *w0, device uchar *w1, device uchar *meta,
                                 device uchar *sw0, device uchar *sw1, device uchar *smeta, device bfloat *output,
                                 device bfloat *aux, device const uint *slots, constant MoeGgufExpertParams &p,
                                 device float *dump, uint2 group, uint simd_lane, uint simd_group,
                                 threadgroup half *stage, threadgroup half2 *tl) {
  if (group.y >= *tile_count) return;
  if (!moe_tile_matches(tiles, group.y, p.tile_execution)) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const MoeGgufSegment s = moe_gguf_segment<Shared>(tile.expert, p, slots, w0, w1, meta, sw0, sw1, smeta);
  device bfloat *x = input + ulong(group.y) * Rows * p.input_size;
  const ulong out = ulong(group.y) * Rows * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  if (moe_column_tile(tiles, group.y)) {
    float sums[MOE_GGUF_COLUMN_ROWS];
    column_dot_any<MOE_GGUF_COLUMN_ROWS>(s.format, x, tile.rows, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane,
                                         0, p.input_size / 32, tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS,
                                         sums);
    for (uint row = 0; row < tile.rows; ++row) {
      const ulong o = out + ulong(row) * p.output_size + origin + simd_lane;
      output[o] = gguf_epilogue<Ep>(sums[row], aux, o);
    }
    return;
  }
  threadgroup half *my = stage + simd_group * (B2 ? kStagedSimdgroupStageB2 : kStagedSimdgroupStage);
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    if constexpr (B2) {
      staged_accumulate_any_b2<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, Sabotage>(
          s.format, x, s.w0, s.w1, s.meta, p.input_size, origin, my, tl,
          simd_group * 32 + simd_lane, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, 0, acc);
    } else {
      staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
          s.format, x, s.w0, s.w1, s.meta, p.input_size, origin, my, tl,
          simd_group * 32 + simd_lane, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, 0, acc);
    }
    gguf_elements(acc, [&](uint row, uint column, float v) {
      const ulong o = out + ulong(row) * p.output_size + origin + column;
      output[o] = gguf_epilogue<Ep>(v, aux, o);
      if constexpr (Dbg) {
        if (dump) dump[(ulong(group.y) * 8 + row) * p.output_size + origin + column] = v;
      }
    });
  };
  moe_live_rows<Rows>(tile.rows, run);
}

// Down projection with 4 simdgroups / 128 columns per threadgroup (Lever 4)
template <ushort Rows, GgufEpilogue Ep, uint Shared, bool Dbg = false>
inline void moe_gguf_expert_tile_c128(device bfloat *input, device const MoeTileDescriptor *tiles,
                                      device const uint *tile_count, device uchar *w0, device uchar *w1, device uchar *meta,
                                      device uchar *sw0, device uchar *sw1, device uchar *smeta, device bfloat *output,
                                      device bfloat *aux, device const uint *slots, constant MoeGgufExpertParams &p,
                                      device float *dump, uint2 group, uint simd_lane, uint simd_group,
                                      threadgroup half *stage, threadgroup half2 *tl) {
  if (group.y >= *tile_count) return;
  if (!moe_tile_matches(tiles, group.y, p.tile_execution)) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const MoeGgufSegment s = moe_gguf_segment<Shared>(tile.expert, p, slots, w0, w1, meta, sw0, sw1, smeta);
  device bfloat *x = input + ulong(group.y) * Rows * p.input_size;
  const ulong out = ulong(group.y) * Rows * p.output_size;
  const uint origin = group.x * 128u + simd_group * GGUF_STAGED_COLUMNS;
  const uint thread_index = simd_group * 32 + simd_lane;
  quant_format_switch(s.format, [&](auto format) {
    typedef decltype(format) F;
    quant_pair_table<F>(tl, thread_index, 128u);
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    quant_format_switch(s.format, [&](auto format) {
      typedef decltype(format) F;
      staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
          x, s.w0, s.w1, s.meta, p.input_size, origin, my, tl, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, 0, acc);
    });
    gguf_elements(acc, [&](uint row, uint column, float v) {
      const ulong o = out + ulong(row) * p.output_size + origin + column;
      output[o] = gguf_epilogue<Ep>(v, aux, o);
      if constexpr (Dbg) {
        if (dump) dump[(ulong(group.y) * 8 + row) * p.output_size + origin + column] = v;
      }
    });
  };
  moe_live_rows<Rows>(tile.rows, run);
}

template <ushort Rows, GgufEpilogue Ep, uint Shared>
kernel void moe_expert_gguf(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                            device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                            device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
                            device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
                            device bfloat *output [[buffer(9)]], device bfloat *aux [[buffer(10)]],
                            device const uint *slots [[buffer(11)]], constant MoeGgufExpertParams &p [[buffer(12)]],
                            uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Ep, Shared, false, false, false>(input, tiles, tile_count, w0, w1, meta, sw0, sw1, smeta, output, aux, slots,
                                                             p, nullptr, group, simd_lane, simd_group, stage, tl);
}

template <ushort Rows, GgufEpilogue Ep, uint Shared>
kernel void moe_expert_gguf_b2(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                               device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
                               device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
                               device bfloat *output [[buffer(9)]], device bfloat *aux [[buffer(10)]],
                               device const uint *slots [[buffer(11)]], constant MoeGgufExpertParams &p [[buffer(12)]],
                               uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStagesB2]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Ep, Shared, true, false, false>(input, tiles, tile_count, w0, w1, meta, sw0, sw1, smeta, output, aux, slots,
                                                            p, nullptr, group, simd_lane, simd_group, stage, tl);
}

template <ushort Rows, GgufEpilogue Ep, uint Shared>
kernel void moe_expert_gguf_c128(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                 device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
                                 device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
                                 device bfloat *output [[buffer(9)]], device bfloat *aux [[buffer(10)]],
                                 device const uint *slots [[buffer(11)]], constant MoeGgufExpertParams &p [[buffer(12)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4 * kStagedSimdgroupStage]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile_c128<Rows, Ep, Shared, false>(input, tiles, tile_count, w0, w1, meta, sw0, sw1, smeta, output, aux, slots,
                                                    p, nullptr, group, simd_lane, simd_group, stage, tl);
}

// Debug / Parity kernels for down with FP32 dump
template <ushort Rows, GgufEpilogue Ep, uint Shared, bool B2 = false, bool Sabotage = false>
kernel void moe_expert_gguf_dbg(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
                                device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
                                device bfloat *output [[buffer(9)]], device bfloat *aux [[buffer(10)]],
                                device const uint *slots [[buffer(11)]], constant MoeGgufExpertParams &p [[buffer(12)]],
                                device float *dump [[buffer(13)]],
                                uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[B2 ? kStagedStagesB2 : kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Ep, Shared, B2, Sabotage, true>(input, tiles, tile_count, w0, w1, meta, sw0, sw1, smeta, output, aux, slots,
                                                            p, dump, group, simd_lane, simd_group, stage, tl);
}

template <ushort Rows, GgufEpilogue Ep, uint Shared>
kernel void moe_expert_gguf_c128_dbg(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                     device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                     device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
                                     device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
                                     device bfloat *output [[buffer(9)]], device bfloat *aux [[buffer(10)]],
                                     device const uint *slots [[buffer(11)]], constant MoeGgufExpertParams &p [[buffer(12)]],
                                     device float *dump [[buffer(13)]],
                                     uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4 * kStagedSimdgroupStage]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile_c128<Rows, Ep, Shared, true>(input, tiles, tile_count, w0, w1, meta, sw0, sw1, smeta, output, aux, slots,
                                                   p, dump, group, simd_lane, simd_group, stage, tl);
}

using MoeExpertGgufKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                 device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                 device bfloat *, device bfloat *, device const uint *, constant MoeGgufExpertParams &,
                                 uint2, uint, uint);
using MoeExpertGgufDbgKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                    device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                    device bfloat *, device bfloat *, device const uint *, constant MoeGgufExpertParams &,
                                    device float *, uint2, uint, uint);

template [[host_name("moe_expert_gguf_m8_a")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpNone, 1>;
template [[host_name("moe_expert_gguf_m8_g")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpUpWithGate, 1>;
template [[host_name("moe_expert_gguf_m32_a")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpNone, 1>;
template [[host_name("moe_expert_gguf_m32_g")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpUpWithGate, 1>;
template [[host_name("moe_expert_gguf_m8_a_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpNone, 2>;
template [[host_name("moe_expert_gguf_m8_g_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpUpWithGate, 2>;
template [[host_name("moe_expert_gguf_m32_a_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpNone, 2>;
template [[host_name("moe_expert_gguf_m32_g_s2")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpUpWithGate, 2>;

// Staged MMA Down with 2-step barrier amortization (B2)
template [[host_name("moe_expert_gguf_m8_a_b2")]] kernel MoeExpertGgufKernel moe_expert_gguf_b2<8, EpNone, 1>;
template [[host_name("moe_expert_gguf_m8_a_s2_b2")]] kernel MoeExpertGgufKernel moe_expert_gguf_b2<8, EpNone, 2>;

// Staged MMA Down with 4 simdgroups / 128 columns per TG (c128)
template [[host_name("moe_expert_gguf_m8_a_c128")]] kernel MoeExpertGgufKernel moe_expert_gguf_c128<8, EpNone, 1>;
template [[host_name("moe_expert_gguf_m8_a_s2_c128")]] kernel MoeExpertGgufKernel moe_expert_gguf_c128<8, EpNone, 2>;

// Debug down kernels with FP32 dumps
template [[host_name("moe_expert_gguf_m8_a_dbg")]] kernel MoeExpertGgufDbgKernel moe_expert_gguf_dbg<8, EpNone, 1, false, false>;
template [[host_name("moe_expert_gguf_m8_a_b2_dbg")]] kernel MoeExpertGgufDbgKernel moe_expert_gguf_dbg<8, EpNone, 1, true, false>;
template [[host_name("moe_expert_gguf_m8_a_b2_sab_dbg")]] kernel MoeExpertGgufDbgKernel moe_expert_gguf_dbg<8, EpNone, 1, true, true>;
template [[host_name("moe_expert_gguf_m8_a_c128_dbg")]] kernel MoeExpertGgufDbgKernel moe_expert_gguf_c128_dbg<8, EpNone, 1>;

// The gate and up passes in one (ops/MoE.cpp): threadgroup (x, y) runs a gate simdgroup and an up simdgroup on the same
// 32 columns of tile y, grid (N / 32, tiles), each through its own stage in its own pass's formats, as in
// moe_gguf_expert_tile. Where gate and up share their routed and their shared formats the two read one pair table,
// otherwise (_gate_up_mixed) each its own, a kilobyte more threadgroup memory: two tables on a layer of hidden 2048 and
// 256 experts of width 512, 8 per row (gguf-moe-benchmark), took 1-5% longer to prefill 64- to 2048-row chunks and 0-3%
// to decode on a 20-core M5 Pro (Q4_K/Q5_K/Q8_0), 1-3% on a 12-core M6 (IQ2_XS/IQ3_XXS/Q5_K). Every thread fills the
// tables before one barrier (none without a table), so the simdgroups' walks, of different formats, meet no barrier but
// their own. The gate simdgroup parks bf16(gate) in its stage, which its loop no longer reads, and the up simdgroup
// writes bf16(up) * silu(gate) as the up pass does (gguf_epilogue<EpUpWithGate>), so the intermediate is bitwise the
// two passes'. A pass of few tiles leaves cores idle and every pass ends in a tail; one pass runs gate and up together
// and has one tail. Against the two passes, both on live grids, on a model of that layer's shape in MLX 4-bit and mxfp4
// and in GGUF experts of Q4_K/Q5_K and of IQ2_XS/IQ3_XXS: a 40-core M5 Max decodes 1.1-4.3% faster at two to four lanes
// and prefills chunks of 16 to 512 rows 1.1-5.1% faster, within noise (-1.4..+0.6%) at one lane and on 8-row chunks; a
// 12-core M6 runs 0.5-2.7% and a 40-core M3 Max 0.9-5.5% faster. A GGUF may store a shared expert's gate and up in
// different formats (34 of 48 layers of one 512-expert Q2_0 checkpoint).
// The gate/up pass's column tile (moe_column_tile), out of line. Inlined, its column dots in every format grew the
// 32-row kernel until a 10-core M4 (Apple9) under shader validation summed one element of the staged accumulator
// wrongly (row 0, columns 1, 3, 5 and 7 of each 32-column tile of an F16 shared expert's up; gguf-moe, both shapes),
// the same kernel right without validation, as was the kernel before the column tile and the kernel without its column
// branch.
__attribute__((noinline)) void moe_gate_up_column(device bfloat *x, uint rows, uint K, uint N, MoeGgufSegment s,
                                                  uint origin, uint simd_lane, threadgroup half2 *table, bool up,
                                                  threadgroup bfloat *gate, device bfloat *output, ulong out) {
  float sums[MOE_GGUF_COLUMN_ROWS];
  quant_format_switch(s.format, [&](auto f) {
    column_dot<decltype(f), MOE_GGUF_COLUMN_ROWS>(x, rows, K, s.w0, s.w1, s.meta, origin + simd_lane, 0, K / 32, table,
                                                  sums);
  });
  if (!up)
    for (uint row = 0; row < rows; ++row) gate[row * GGUF_STAGED_COLUMNS + simd_lane] = bfloat(sums[row]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up)
    for (uint row = 0; row < rows; ++row)
      output[out + ulong(row) * N + origin + simd_lane] =
          bfloat(float(bfloat(sums[row])) * splash_silu(float(gate[row * GGUF_STAGED_COLUMNS + simd_lane])));
}
template <ushort Rows, ushort Tables, uint Shared, bool B2 = false, bool Sabotage = false, bool Dbg = false>
inline void moe_expert_gguf_gate_up_body(
    device bfloat *input, device const MoeTileDescriptor *tiles,
    device const uint *tile_count, device uchar *gw0, device uchar *gw1, device uchar *gmeta,
    device uchar *gsw0, device uchar *gsw1, device uchar *gsmeta,
    device uchar *uw0, device uchar *uw1, device uchar *umeta,
    device uchar *usw0, device uchar *usw1, device uchar *usmeta,
    device bfloat *output, device const uint *slots,
    constant MoeGgufGateUpParams &p, device float *dump,
    uint2 group, uint simd_lane, uint simd_group,
    threadgroup half *stage, threadgroup half2 *tl) {
  if (group.y >= *tile_count) return;
  if (!moe_tile_matches(tiles, group.y, p.tile_execution)) return;
  const MoeTileDescriptor tile = tiles[group.y];
  const bool up = simd_group == 1;
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.gate_routed_format,
                                             p.gate_shared_format, slots, gw0, gw1, gmeta, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.up_routed_format,
                                             p.up_shared_format, slots, uw0, uw1, umeta, usw0, usw1, usmeta);
  const uint thread_index = simd_group * 32 + simd_lane;
  bool tables = false;
  quant_format_switch(gs.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    quant_format_switch(us.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  const uint K = p.input_size, N = p.output_size;
  device bfloat *x = input + ulong(group.y) * Rows * K;
  const ulong out = ulong(group.y) * Rows * N;
  const uint origin = group.x * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * (B2 ? kStagedSimdgroupStageB2 : kStagedSimdgroupStage);
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  if (moe_column_tile(tiles, group.y)) {
    moe_gate_up_column(x, tile.rows, K, N, s, origin, simd_lane, table, up, gate, output, out);
    return;
  }
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= (B2 ? kStagedSimdgroupStageB2 : kStagedSimdgroupStage) * sizeof(half),
                  "the gate fits a stage");
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
    gguf_zero(acc);
    quant_format_switch(s.format, [&](auto f) {
      if constexpr (B2) {
        staged_accumulate_b2<decltype(f), R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, Sabotage>(
            x, s.w0, s.w1, s.meta, K, origin, my, table, simd_lane, 0, K / GGUF_STAGED_STEP, 0, acc);
      } else {
        staged_accumulate<decltype(f), R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
            x, s.w0, s.w1, s.meta, K, origin, my, table, simd_lane, 0, K / GGUF_STAGED_STEP, 0, acc);
      }
    });
    if (!up) {
      gguf_elements(acc, [&](uint row, uint column, float v) {
        gate[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
        if constexpr (Dbg) {
          if (dump) dump[((ulong(group.y) * 8 + row) * 2 + 0) * N + origin + column] = v;
        }
      });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
      gguf_elements(acc, [&](uint row, uint column, float v) {
        output[out + ulong(row) * N + origin + column] =
            bfloat(float(bfloat(v)) * splash_silu(float(gate[row * GGUF_STAGED_COLUMNS + column])));
        if constexpr (Dbg) {
          if (dump) dump[((ulong(group.y) * 8 + row) * 2 + 1) * N + origin + column] = v;
        }
      });
    }
  };
  moe_live_rows<Rows>(tile.rows, run);
}

template <ushort Rows, ushort Tables, uint Shared>
kernel void moe_expert_gguf_gate_up(device bfloat *input [[buffer(0)]],
                                    device const MoeTileDescriptor *tiles [[buffer(1)]],
                                    device const uint *tile_count [[buffer(2)]], device uchar *gw0 [[buffer(3)]],
                                    device uchar *gw1 [[buffer(4)]], device uchar *gmeta [[buffer(5)]],
                                    device uchar *gsw0 [[buffer(6)]], device uchar *gsw1 [[buffer(7)]],
                                    device uchar *gsmeta [[buffer(8)]], device uchar *uw0 [[buffer(9)]],
                                    device uchar *uw1 [[buffer(10)]], device uchar *umeta [[buffer(11)]],
                                    device uchar *usw0 [[buffer(12)]], device uchar *usw1 [[buffer(13)]],
                                    device uchar *usmeta [[buffer(14)]], device bfloat *output [[buffer(15)]],
                                    device const uint *slots [[buffer(16)]],
                                    constant MoeGgufGateUpParams &p [[buffer(17)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[Tables * kQuantPairTableEntries];
  moe_expert_gguf_gate_up_body<Rows, Tables, Shared, false, false, false>(
      input, tiles, tile_count, gw0, gw1, gmeta, gsw0, gsw1, gsmeta,
      uw0, uw1, umeta, usw0, usw1, usmeta, output, slots, p, nullptr,
      group, simd_lane, simd_group, stage, tl);
}

template <ushort Rows, ushort Tables, uint Shared>
kernel void moe_expert_gguf_gate_up_b2(device bfloat *input [[buffer(0)]],
                                       device const MoeTileDescriptor *tiles [[buffer(1)]],
                                       device const uint *tile_count [[buffer(2)]], device uchar *gw0 [[buffer(3)]],
                                       device uchar *gw1 [[buffer(4)]], device uchar *gmeta [[buffer(5)]],
                                       device uchar *gsw0 [[buffer(6)]], device uchar *gsw1 [[buffer(7)]],
                                       device uchar *gsmeta [[buffer(8)]], device uchar *uw0 [[buffer(9)]],
                                       device uchar *uw1 [[buffer(10)]], device uchar *umeta [[buffer(11)]],
                                       device uchar *usw0 [[buffer(12)]], device uchar *usw1 [[buffer(13)]],
                                       device uchar *usmeta [[buffer(14)]], device bfloat *output [[buffer(15)]],
                                       device const uint *slots [[buffer(16)]],
                                       constant MoeGgufGateUpParams &p [[buffer(17)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint simd_lane [[thread_index_in_simdgroup]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStagesB2]; threadgroup half2 tl[Tables * kQuantPairTableEntries];
  moe_expert_gguf_gate_up_body<Rows, Tables, Shared, true, false, false>(
      input, tiles, tile_count, gw0, gw1, gmeta, gsw0, gsw1, gsmeta,
      uw0, uw1, umeta, usw0, usw1, usmeta, output, slots, p, nullptr,
      group, simd_lane, simd_group, stage, tl);
}

// Debug Gate/Up kernels with FP32 dump
template <ushort Rows, ushort Tables, uint Shared, bool B2 = false, bool Sabotage = false>
kernel void moe_expert_gguf_gate_up_dbg(device bfloat *input [[buffer(0)]],
                                        device const MoeTileDescriptor *tiles [[buffer(1)]],
                                        device const uint *tile_count [[buffer(2)]], device uchar *gw0 [[buffer(3)]],
                                        device uchar *gw1 [[buffer(4)]], device uchar *gmeta [[buffer(5)]],
                                        device uchar *gsw0 [[buffer(6)]], device uchar *gsw1 [[buffer(7)]],
                                        device uchar *gsmeta [[buffer(8)]], device uchar *uw0 [[buffer(9)]],
                                        device uchar *uw1 [[buffer(10)]], device uchar *umeta [[buffer(11)]],
                                        device uchar *usw0 [[buffer(12)]], device uchar *usw1 [[buffer(13)]],
                                        device uchar *usmeta [[buffer(14)]], device bfloat *output [[buffer(15)]],
                                        device const uint *slots [[buffer(16)]],
                                        constant MoeGgufGateUpParams &p [[buffer(17)]],
                                        device float *dump [[buffer(18)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint simd_lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[B2 ? kStagedStagesB2 : kStagedStages]; threadgroup half2 tl[Tables * kQuantPairTableEntries];
  moe_expert_gguf_gate_up_body<Rows, Tables, Shared, B2, Sabotage, true>(
      input, tiles, tile_count, gw0, gw1, gmeta, gsw0, gsw1, gsmeta,
      uw0, uw1, umeta, usw0, usw1, usmeta, output, slots, p, dump,
      group, simd_lane, simd_group, stage, tl);
}

using MoeExpertGgufGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device uchar *, device bfloat *, device const uint *,
                                       constant MoeGgufGateUpParams &, uint2, uint, uint);
using MoeExpertGgufGateUpDbgKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                          device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                          device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                          device uchar *, device uchar *, device bfloat *, device const uint *,
                                          constant MoeGgufGateUpParams &, device float *, uint2, uint, uint);

template [[host_name("moe_expert_gguf_m8_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 1>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 1, 2>;
template [[host_name("moe_expert_gguf_m32_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 1, 2>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<8, 2, 2>;
template [[host_name("moe_expert_gguf_m32_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up<32, 2, 2>;

// Staged MMA Gate/Up with 2-step barrier amortization (B2)
template [[host_name("moe_expert_gguf_m8_gate_up_b2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up_b2<8, 1, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_b2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up_b2<8, 2, 1>;
template [[host_name("moe_expert_gguf_m8_gate_up_s2_b2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up_b2<8, 1, 2>;
template [[host_name("moe_expert_gguf_m8_gate_up_mixed_s2_b2")]] kernel MoeExpertGgufGateUpKernel
    moe_expert_gguf_gate_up_b2<8, 2, 2>;

// Debug Gate/Up kernels with FP32 dumps
template [[host_name("moe_expert_gguf_m8_gate_up_dbg")]] kernel MoeExpertGgufGateUpDbgKernel
    moe_expert_gguf_gate_up_dbg<8, 1, 1, false, false>;
template [[host_name("moe_expert_gguf_m8_gate_up_b2_dbg")]] kernel MoeExpertGgufGateUpDbgKernel
    moe_expert_gguf_gate_up_dbg<8, 1, 1, true, false>;
template [[host_name("moe_expert_gguf_m8_gate_up_b2_sab_dbg")]] kernel MoeExpertGgufGateUpDbgKernel
    moe_expert_gguf_gate_up_dbg<8, 1, 1, true, true>;

// spec ideas-25tps/52 T1: the 32-row expert passes of an expert-major prefill subset over a host-written list of work
// items (ExpertStore::Impl::subsetFinish, ops::MoE::addRoutedSubset), launched on an indirect grid of exactly the
// subset's items, so no threadgroup of another subset's tile starts and exits. An item is a tile t (MOE_PASS_ITEM_TILE)
// or, with MOE_PASS_ITEM_PAIR, tiles t and t + 1 of one expert, t full (32 rows): each simdgroup dequantizes a step
// of its columns once and runs both tiles' matmuls on it, halving the dequantization of an expert's two tiles. Each
// tile's matmul (rows R of moe_matmul_rows, K step GGUF_STAGED_STEP, lockstep walk) is the one the tile's own pass
// runs, so every row is bitwise the per-tile pass's.
template <class F, ushort R1, ushort R2, class Acc1, class Acc2>
inline void moe_pair_steps(device bfloat *x1, device bfloat *x2, device uchar *w0, device uchar *w1, device uchar *meta,
                           uint K, uint origin, threadgroup half *stage, threadgroup half2 *tl, uint lane,
                           thread Acc1 &acc1, thread Acc2 &acc2) {
  constexpr ushort Cols = GGUF_STAGED_COLUMNS, KS = GGUF_STAGED_STEP;
  static_assert(Cols == 32 && KS == 32, "lane l stages column l, one 32-input group per step");
  constexpr ushort Q2 = R2 ? R2 : 8;
  auto a1 = tensor(x1, dextents<int, 2>{int(K), R1}, array<int, 2>{1, int(K)});
  auto a2 = tensor(x2, dextents<int, 2>{int(K), Q2}, array<int, 2>{1, int(K)});
  constexpr auto d1 = matmul2d_descriptor(R1, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d2 = matmul2d_descriptor(Q2, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<1>> op1;
  matmul2d<d2, execution_simdgroups<1>> op2;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(stage + KS * Cols, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto b0 = bt0.slice<KS, Cols>(0, 0), b1 = bt1.slice<KS, Cols>(0, 0);
  StagedColumn<F> c;
  const uint steps = K / KS;
  c.begin(w0, w1, meta, K, origin, lane, 0, steps > 0);
  // spec 57: Pipelined double-buffering: stage step 0 into buffer 0 before loop
  if (steps > 0) {
    c.stage(0, tl, stage, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (steps > 1) c.load(0, 1);
  }
  for (uint step = 0; step < steps; ++step) {
    const uint curr_buf = step & 1;
    const uint next_buf = 1 - curr_buf;
    const uint next_step = step + 1;

    // Asynchronously stage the NEXT step into next_buf while computing CURRENT step on curr_buf
    if (next_step < steps) {
      c.stage(next_step, tl, stage + next_buf * (KS * Cols), lane);
      if (next_step + 1 < steps) c.load(next_step, next_step + 1);
    }

    auto s1 = a1.template slice<KS, R1>(step * KS, 0);
    if (curr_buf) op1.run(s1, b1, acc1); else op1.run(s1, b0, acc1);
    if constexpr (R2 > 0) {
      auto s2 = a2.template slice<KS, Q2>(step * KS, 0);
      if (curr_buf) op2.run(s2, b1, acc2); else op2.run(s2, b0, acc2);
    }

    if (next_step < steps) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);   // the stage may be reused after the walk
}

// spec ideas-25tps/58 R10: the listed passes' matmul rows of a tile in 8-row steps (8, 16, 24 or 32 rows, the
// tile's live rows rounded up to 8), so a 17-24-row tail runs 24 matmul rows instead of 32. Each row's K steps are the
// same matmul2d walk whatever the tile's rows, so the outputs are bitwise those of the 32-row tile (T9 probe:
// in-process compare at 2048 rows, spec 58 evidence/t9/v5-compare-2048.log; the engine gate checks it end to end).
template <ushort Max, typename Run>
inline void moe_listed_rows(uint rows, Run run) {
  const uint live = min(uint(Max), (rows + 7u) & ~7u);
  if (live <= 8) run(integral_constant<ushort, 8>{});
  else if (live <= 16) run(integral_constant<ushort, 16>{});
  else if (live <= 24) run(integral_constant<ushort, 24>{});
  else run(integral_constant<ushort, 32>{});
}

// Runs run(integral_constant R1, integral_constant R2) for an item's tiles: R1 = moe_listed_rows of a lone tile and
// R2 = 0, or R1 = 32 and R2 = moe_listed_rows of the pair's second tile.
template <typename Run>
inline void moe_item_rows(device const MoeTileDescriptor *tiles, uint item, Run run) {
  const uint t = item & MOE_PASS_ITEM_TILE;
  if (item & MOE_PASS_ITEM_PAIR) {
    moe_listed_rows<32>(tiles[t + 1].rows, [&](auto r2) {
      run(integral_constant<ushort, 32>{}, integral_constant<ushort, decltype(r2)::value>{});
    });
  } else {
    moe_listed_rows<32>(tiles[t].rows, [&](auto r1) {
      run(integral_constant<ushort, decltype(r1)::value>{}, integral_constant<ushort, 0>{});
    });
  }
}

// The down pass (EpNone) over listed items: grid (N / 64, items), two simdgroups of 32 columns as moe_expert_gguf.
template <uint Shared>
kernel void moe_expert_gguf_m32l_a(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                   device const uint *items [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                                   device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
                                   device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
                                   device bfloat *output [[buffer(9)]], device bfloat *aux [[buffer(10)]],
                                   device const uint *slots [[buffer(11)]], constant MoeGgufExpertParams &p [[buffer(12)]],
                                   uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  (void)aux;
  const uint item = items[group.y], t = item & MOE_PASS_ITEM_TILE;
  const MoeGgufSegment s = moe_gguf_segment<Shared>(tiles[t].expert, p, slots, w0, w1, meta, sw0, sw1, smeta);
  const uint K = p.input_size, N = p.output_size;
  device bfloat *x = input + ulong(t) * 32 * K;
  const ulong out = ulong(t) * 32 * N;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  quant_format_switch(s.format, [&](auto format) {
    typedef decltype(format) F;
    quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
    moe_item_rows(tiles, item, [&](auto r1, auto r2) {
      constexpr ushort R1 = decltype(r1)::value, R2 = decltype(r2)::value, Q2 = R2 ? R2 : 8;
      auto acc1 = staged_accumulator<R1, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
      auto acc2 = staged_accumulator<Q2, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
      gguf_zero(acc1);
      if constexpr (R2 > 0) gguf_zero(acc2);
      moe_pair_steps<F, R1, R2>(x, x + 32 * ulong(K), s.w0, s.w1, s.meta, K, origin, my, tl, simd_lane, acc1, acc2);
      gguf_elements(acc1, [&](uint row, uint column, float v) {
        output[out + ulong(row) * N + origin + column] = bfloat(v);
      });
      if constexpr (R2 > 0)
        gguf_elements(acc2, [&](uint row, uint column, float v) {
          output[out + ulong(32 + row) * N + origin + column] = bfloat(v);
        });
    });
  });
}

// Gate and up over listed items: grid (N / 32, items), a gate and an up simdgroup on the same 32 columns as
// moe_expert_gguf_gate_up. The gate simdgroup parks bf16(gate) of the item's (up to 64) rows in its own stage.
template <ushort Tables, uint Shared>
kernel void moe_expert_gguf_m32l_gate_up(device bfloat *input [[buffer(0)]],
                                         device const MoeTileDescriptor *tiles [[buffer(1)]],
                                         device const uint *items [[buffer(2)]], device uchar *gw0 [[buffer(3)]],
                                         device uchar *gw1 [[buffer(4)]], device uchar *gmeta [[buffer(5)]],
                                         device uchar *gsw0 [[buffer(6)]], device uchar *gsw1 [[buffer(7)]],
                                         device uchar *gsmeta [[buffer(8)]], device uchar *uw0 [[buffer(9)]],
                                         device uchar *uw1 [[buffer(10)]], device uchar *umeta [[buffer(11)]],
                                         device uchar *usw0 [[buffer(12)]], device uchar *usw1 [[buffer(13)]],
                                         device uchar *usmeta [[buffer(14)]], device bfloat *output [[buffer(15)]],
                                         device const uint *slots [[buffer(16)]],
                                         constant MoeGgufGateUpParams &p [[buffer(17)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint simd_lane [[thread_index_in_simdgroup]],
                                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[Tables * kQuantPairTableEntries];
  const uint item = items[group.y], t = item & MOE_PASS_ITEM_TILE;
  const uint expert = tiles[t].expert;
  const bool up = simd_group == 1;
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(expert, p.experts, p.input_size, p.output_size, p.gate_routed_format,
                                                     p.gate_shared_format, slots, gw0, gw1, gmeta, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(expert, p.experts, p.input_size, p.output_size, p.up_routed_format,
                                                     p.up_shared_format, slots, uw0, uw1, umeta, usw0, usw1, usmeta);
  const uint thread_index = simd_group * 32 + simd_lane;
  bool tables = false;
  quant_format_switch(gs.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    quant_format_switch(us.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  const uint K = p.input_size, N = p.output_size;
  device bfloat *x = input + ulong(t) * 32 * K;
  const ulong out = ulong(t) * 32 * N;
  const uint origin = group.x * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  moe_item_rows(tiles, item, [&](auto r1, auto r2) {
    constexpr ushort R1 = decltype(r1)::value, R2 = decltype(r2)::value, Q2 = R2 ? R2 : 8;
    static_assert((R1 + 32) * GGUF_STAGED_COLUMNS * sizeof(bfloat) <= kStagedSimdgroupStage * sizeof(half),
                  "the gate of both tiles fits the gate simdgroup's stage");
    auto acc1 = staged_accumulator<R1, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
    auto acc2 = staged_accumulator<Q2, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, K, my);
    gguf_zero(acc1);
    if constexpr (R2 > 0) gguf_zero(acc2);
    quant_format_switch(s.format, [&](auto f) {
      moe_pair_steps<decltype(f), R1, R2>(x, x + 32 * ulong(K), s.w0, s.w1, s.meta, K, origin, my, table, simd_lane,
                                          acc1, acc2);
    });
    if (!up) {
      gguf_elements(acc1, [&](uint row, uint column, float v) { gate[row * GGUF_STAGED_COLUMNS + column] = bfloat(v); });
      if constexpr (R2 > 0)
        gguf_elements(acc2, [&](uint row, uint column, float v) {
          gate[(32 + row) * GGUF_STAGED_COLUMNS + column] = bfloat(v);
        });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
      gguf_elements(acc1, [&](uint row, uint column, float v) {
        output[out + ulong(row) * N + origin + column] =
            bfloat(float(bfloat(v)) * splash_silu(float(gate[row * GGUF_STAGED_COLUMNS + column])));
      });
      if constexpr (R2 > 0)
        gguf_elements(acc2, [&](uint row, uint column, float v) {
          output[out + ulong(32 + row) * N + origin + column] =
              bfloat(float(bfloat(v)) * splash_silu(float(gate[(32 + row) * GGUF_STAGED_COLUMNS + column])));
        });
    }
  });
}

using MoeExpertGgufListKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                     device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                     device bfloat *, device bfloat *, device const uint *, constant MoeGgufExpertParams &,
                                     uint2, uint, uint);
template [[host_name("moe_expert_gguf_m32l_a")]] kernel MoeExpertGgufListKernel moe_expert_gguf_m32l_a<1>;
template [[host_name("moe_expert_gguf_m32l_a_s2")]] kernel MoeExpertGgufListKernel moe_expert_gguf_m32l_a<2>;
template [[host_name("moe_expert_gguf_m32l_gate_up")]] kernel MoeExpertGgufGateUpKernel moe_expert_gguf_m32l_gate_up<1, 1>;
template [[host_name("moe_expert_gguf_m32l_gate_up_mixed")]] kernel MoeExpertGgufGateUpKernel moe_expert_gguf_m32l_gate_up<2, 1>;
template [[host_name("moe_expert_gguf_m32l_gate_up_s2")]] kernel MoeExpertGgufGateUpKernel moe_expert_gguf_m32l_gate_up<1, 2>;
template [[host_name("moe_expert_gguf_m32l_gate_up_mixed_s2")]] kernel MoeExpertGgufGateUpKernel moe_expert_gguf_m32l_gate_up<2, 2>;
