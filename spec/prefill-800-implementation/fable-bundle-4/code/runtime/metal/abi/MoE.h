#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The expert slots of the routing kernels (ops::MoE): a row's router scores
// take this many floats, the block's experts first, and the select and
// grouping kernels run one thread per slot. A MoE block of at most
// SPLASH_MOE_EXPERT_SLOTS experts routes on their instances of that many
// slots, one of more on their wide instances (_e512), so a block routes at
// most SPLASH_MOE_WIDE_EXPERT_SLOTS experts.
#define SPLASH_MOE_EXPERT_SLOTS 256u
#define SPLASH_MOE_WIDE_EXPERT_SLOTS 512u

struct MoeRouteParams {
  uint32_t rows;
  uint32_t input_size;
  uint32_t experts;
  uint32_t top_k;
};

static_assert(sizeof(MoeRouteParams) == 16,
              "MoE routing parameters are 16 bytes on both sides");

// Every row carries top_k routed experts followed by the slices of the shared
// expert, ids `experts` on, whose routing weight is the sigmoid of the
// block's scalar gate or 1 (ops::MoeShape). Routes are sorted by expert: tile
// t covers grouped rows [t * tile_rows, (t + 1) * tile_rows) of one expert;
// padding rows carry the route ~0u.
//
// Written by grouping kernels; the host uses this layout to size storage.
struct MoeTileDescriptor {
  uint32_t expert;
  uint32_t rows;
  // Snapshot of whether the expert was resident when routing grouped it.
  // Shared slices are always resident. ExpertStore encodes routed residency
  // in the high bit of slotTable before this kernel reads it.
  uint32_t resident;
};

static_assert(sizeof(MoeTileDescriptor) == 12,
              "MoE tile descriptors are 12 bytes on both sides");

// Compact per-lane local-error norms written by the optional diagnostic
// kernel. The target combine does not read or depend on this record.
struct MoeResidentErrorSummary {
  uint32_t active_routes;
  uint32_t missing_routes;
  uint32_t valid;
  float full_norm;
  float missing_norm;
  float combined_norm;
};

static_assert(sizeof(MoeResidentErrorSummary) == 24,
              "MoE resident-error summaries are 24 bytes on both sides");

struct MoeResidentErrorParams {
  uint32_t lanes;
  uint32_t rows_per_lane;
  uint32_t hidden_size;
  uint32_t routes_per_row;
  uint32_t tile_rows;
  uint32_t maximum_tiles;
  uint32_t output_offset;
  uint32_t all_resident;
};

static_assert(sizeof(MoeResidentErrorParams) == 32,
              "MoE resident-error parameters are 32 bytes on both sides");

#define MOE_SLOT_RESIDENT_BIT 0x80000000u

enum MoeTileExecution : uint32_t {
  MoeTileExecutionAll = 0,
  MoeTileExecutionResident = 1,
  MoeTileExecutionMissing = 2,
  // spec ideas-25tps/49: execution values from MoeTileExecutionSubsetBase on
  // run the tiles whose `resident` field holds exactly that value. A prefill's
  // expert-major load (model::ExpertStore::addSubsetLoads) writes subset s's
  // tag, MoeTileExecutionSubsetBase + s, into the descriptors of the tiles of
  // subset s after the grouping, so a pass runs one subset's tiles alone.
  MoeTileExecutionSubsetBase = 16,
};

template <typename Tiles>
inline bool moe_tile_matches(Tiles tiles, uint32_t t, uint32_t execution) {
  return execution == MoeTileExecutionAll ||
         (execution == MoeTileExecutionResident && tiles[t].resident != 0) ||
         (execution == MoeTileExecutionMissing && tiles[t].resident == 0) ||
         (execution >= MoeTileExecutionSubsetBase && tiles[t].resident == execution);
}

// The staged GGUF expert passes (kernels/shared/moe_gguf.metal) run an
// expert's only tile of at most this many live rows on the column tile, which
// reads those rows alone, and every other tile on the staged tile's matmuls
// (moe_column_tile): a route's output depends on its expert's rows in the
// step.
#define MOE_GGUF_COLUMN_ROWS 2u

// Whether the staged expert passes run tile t of `tiles`, the grouping's
// MoeTileDescriptors (on the GPU in device memory), on the column tile: at
// most MOE_GGUF_COLUMN_ROWS live rows, its expert's only tile. The kernels,
// the MoE test's expected tile kinds and the MoE benchmark's share of column
// tiles all ask this.
template <typename Tiles>
inline bool moe_column_tile(Tiles tiles, uint32_t t) {
  (void)tiles;
  (void)t;
  return false;
}

// The column tiles of the gate/up and down passes, whose grids the grouping
// writes (MoeTileCount). A verify step's grouping
// (moe_group_routes_verified*) routes only each lane's verify rows (the draft
// selector's, SelectorBatchParams): row r is row r % lane_rows of lane
// r / lane_rows, and the routed routes of a row past its lane's verify rows
// stay out of every tile with the route row ~0u, which the combine skips. The
// other groupings route every row and ignore lane_rows.
struct MoeGroupParams {
  uint32_t rows;
  uint32_t top_k;
  uint32_t tile_rows;
  uint32_t experts;
  uint32_t gate_up_columns;
  uint32_t down_columns;
  uint32_t lane_rows;
};

static_assert(sizeof(MoeGroupParams) == 28,
              "MoE grouping parameters are 28 bytes on both sides");

// What the grouping writes besides the tiles: their count, which every pass
// over them reads first, and the grids (column tiles, tiles, 1) of the
// gate/up and down passes, which they read as an indirect dispatch
// (MTLDispatchThreadgroupsIndirectArguments) to launch the live tiles alone.
struct MoeTileCount {
  uint32_t tiles;
  uint32_t gate_up_grid[3];
  uint32_t down_grid[3];
};

static_assert(sizeof(MoeTileCount) == 28,
              "the MoE tile count is 28 bytes on both sides");

// spec ideas-25tps/52 T1: a work item of the listed 32-row expert passes (moe_expert_gguf_m32l_*): tile
// item & MOE_PASS_ITEM_TILE alone, or, with MOE_PASS_ITEM_PAIR, that tile (full) and the next one of the same expert.
#define MOE_PASS_ITEM_TILE 0x00FFFFFFu
#define MOE_PASS_ITEM_PAIR 0x01000000u
struct MoeGatherParams {
  uint32_t tile_rows;
  uint32_t input_size;
  uint32_t routes_per_row;
  // A MoeTileExecution: the staged gather copies the rows of the tiles it matches alone.
  uint32_t tile_execution;
};

static_assert(sizeof(MoeGatherParams) == 16,
              "MoE gather parameters are 16 bytes on both sides");

// A GGUF expert pass (ops/MoE.cpp): the routed experts of the projection are
// one segment of slots * output_size rows, routed expert e's planes starting
// at tile slots[e] * output_size / QUANT_TILE_ROWS of it, where slots is the
// block's slot table (ops::BlockMoeWeights); the shared expert's slices (ids
// `experts` on) have a segment of their own, slice s's planes from tile
// s * output_size / QUANT_TILE_ROWS on. Formats are GGUF_FMT_*
// (metal/abi/QuantFormat.h).
struct MoeGgufExpertParams {
  uint32_t input_size;
  uint32_t output_size; // per expert
  uint32_t experts;
  uint32_t routed_format;
  uint32_t shared_format;
  uint32_t tile_execution;
};

static_assert(sizeof(MoeGgufExpertParams) == 24,
              "MoE GGUF expert parameters are 24 bytes on both sides");

// The gate and up passes in one (moe_expert_gguf_m<rows>_gate_up[_mixed]): their
// sizes and expert count, as MoeGgufExpertParams holds them, and each pass's
// routed and shared formats.
struct MoeGgufGateUpParams {
  uint32_t input_size;
  uint32_t output_size; // per expert
  uint32_t experts;
  uint32_t gate_routed_format;
  uint32_t gate_shared_format;
  uint32_t up_routed_format;
  uint32_t up_shared_format;
  uint32_t tile_execution;
};

static_assert(sizeof(MoeGgufGateUpParams) == 32,
              "MoE GGUF gate/up parameters are 32 bytes on both sides");

struct MoeTable16PrepareParams {
  uint32_t width;
  uint32_t tile_execution;
};

static_assert(sizeof(MoeTable16PrepareParams) == 8,
              "MoE Table16 prepare parameters are 8 bytes on both sides");

// One projection (gate, up or down) of the experts a load writes into their
// slots (moe_expert_load, model/ExpertStore.cpp): rows x columns in `format`,
// job j's native rows of row_bytes each staged from wherever the job's source
// names, and its plane0, plane1 and meta planes in the arena from planes[i]
// on, slot_bytes[i] bytes per slot.
struct MoeExpertLoadProjection {
  uint32_t format;
  uint32_t rows;
  uint32_t columns;
  uint32_t row_bytes;
  uint64_t planes[3];
  uint64_t slot_bytes[3];
};

static_assert(sizeof(MoeExpertLoadProjection) == 64,
              "MoE expert load projections are 64 bytes on both sides");

// The gate, up and down projections of one load.
struct MoeExpertLoadParams {
  struct MoeExpertLoadProjection projections[3];
};

static_assert(sizeof(MoeExpertLoadParams) == 192,
              "MoE expert load parameters are 192 bytes on both sides");

// The threads of a moe_expert_load threadgroup, each of which repacks one
// (row, 32-wide K group) pair.
#define MOE_EXPERT_LOAD_THREADS 256u

struct MoeCombineParams {
  uint32_t rows;
  uint32_t hidden_size;
  uint32_t routes_per_row;
};

static_assert(sizeof(MoeCombineParams) == 12,
              "MoE combine parameters are 12 bytes on both sides");

// SPLASH_LOOKAHEAD_DEPTH's ceiling: the layers a provisional chain may walk.
#define MOE_MAXIMUM_LOOKAHEAD_DEPTH 6u

// The combine of the resident tiles' routes alone (moe_combine_resident), the
// provisional output of a layer whose missing experts are still loading
// (SPLASH_LOOKAHEAD_PARTIAL).
struct MoeCombineResidentParams {
  uint32_t rows;
  uint32_t hidden_size;
  uint32_t routes_per_row;
  uint32_t tile_rows;
};

static_assert(sizeof(MoeCombineResidentParams) == 16,
              "MoE resident combine parameters are 16 bytes on both sides");
