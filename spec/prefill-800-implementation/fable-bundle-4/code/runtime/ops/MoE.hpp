#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/MoE.h"
#include "metal/abi/QuantFormat.h"
#include "ops/Linear.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>

namespace splash::ops {

// How a MoE block's router weights the top-k experts it selects, the
// highest scores first and the lower expert id among equal scores: Softmax,
// by the softmax of their scores; SigmoidNormalized, by each one's
// sigmoid(score) over the sum of theirs plus 1e-20, in fp32. A sigmoid
// router selects by score as it would by sigmoid(score), which is monotonic.
enum class MoeRouter : uint8_t { Softmax, SigmoidNormalized };

// The routings the MoE kernels compile (kernels/shared/moe.metal,
// kernels/shared/moe_gguf.metal, kernels/decode/linear_gguf_sgmatrix.metal):
// a router with a shared expert of sharedSlices slices behind the block's
// scalar gate or none (MoeShape), and their kernels' name suffixes: the
// selection's, which reads all three, and slicesSuffix of the grouping and
// the expert passes, which read the slices alone.
struct CompiledMoeRouting final {
  MoeRouter router;
  uint32_t sharedSlices;
  bool sharedGate;
  std::string_view selectSuffix;
  std::string_view slicesSuffix;
};
inline constexpr std::array kCompiledMoeRoutings{
    CompiledMoeRouting{MoeRouter::Softmax, 1, true, "", ""},
    // Flint's: a sigmoid router, and an ungated shared expert twice the
    // routed experts' width.
    CompiledMoeRouting{MoeRouter::SigmoidNormalized, 2, false, "_sigmoid_s2", "_s2"},
};

// The shared expert is sharedSlices experts every row visits after its
// routed ones, ids experts to experts + sharedSlices - 1: each has the
// routed experts' intermediate width and runs through the same grouped
// tiles, and a shared expert sharedSlices times that wide is their sum
// (BlockExpertProjection). With sharedGate each slice's routing weight is the
// sigmoid of the row's product with the block's scalar gate, else 1.
struct MoeShape final {
  uint32_t hiddenSize = 0;
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t expertIntermediateSize = 0;
  // The format of most routed expert weights, which picks the expert tile on
  // Apple9 GPUs of more than 10 cores (moeGgufTile).
  uint32_t expertFormat = GGUF_FMT_COUNT;
  // Whether the register tile takes every routed and shared expert weight
  // (quant_register_tensor).
  bool registerFormats = true;
  // Whether the non-MMA decode tile takes every routed and shared expert weight of every block (moeNmRefusal); the
  // model's loader decides it over all blocks, so the tile is the whole model's or none of it.
  bool nmFormats = false;
  MoeRouter router = MoeRouter::Softmax;
  uint32_t sharedSlices = 1;
  bool sharedGate = true;

  [[nodiscard]] constexpr bool valid() const noexcept {
    // Experts the routing kernels' slots hold, of an intermediate width
    // that fills 64-column tiles, routed as a kernel compiles.
    return hiddenSize && hiddenSize % 256 == 0 && experts && experts <= SPLASH_MOE_WIDE_EXPERT_SLOTS &&
           expertsPerToken && expertsPerToken <= experts &&
           expertIntermediateSize && expertIntermediateSize % 64 == 0 && compiledRouting();
  }
  // The compiled routing of the router and the shared slices, or none.
  [[nodiscard]] constexpr const CompiledMoeRouting *compiledRouting() const noexcept {
    for (const CompiledMoeRouting &compiled : kCompiledMoeRoutings)
      if (compiled.router == router && compiled.sharedSlices == sharedSlices && compiled.sharedGate == sharedGate)
        return &compiled;
    return nullptr;
  }
  // The router's scores per row: the expert slots of the select and group
  // kernels that route the block (metal/abi/MoE.h), one thread each.
  [[nodiscard]] constexpr uint32_t routerWidth() const noexcept {
    return experts > SPLASH_MOE_EXPERT_SLOTS ? SPLASH_MOE_WIDE_EXPERT_SLOTS : SPLASH_MOE_EXPERT_SLOTS;
  }
  // Routed experts followed by the shared slices.
  [[nodiscard]] constexpr uint32_t routesPerToken() const noexcept {
    return expertsPerToken + sharedSlices;
  }
  bool operator==(const MoeShape &) const = default;
};

// A GGUF expert projection: the routed experts in one segment of slots * N
// rows, routed expert e's planes from tile slot(e) * N / QUANT_TILE_ROWS on
// (moe_gguf_segment in kernels/common/moe_expert_slab.h, slot(e) from the
// block's slot table), and the shared expert's segment, whose format may
// differ, of its sharedSlices slices' N rows each in their order (the rows
// of slice s of a shared gate or up, rows s * N on; the column window s of a
// shared down, which a planner lays out so: gguf::TensorRows::windows).
struct BlockExpertProjection final {
  QuantizedSegment routed;
  QuantizedSegment shared;
};

struct MoeScratch;
struct MoeBuffers;
class MoePlan;
class MoeExpertStream;
enum class MoePhase : uint8_t { Prefill, Decode };
enum class MoeStreamExecution : uint8_t { FullAfterLoad, ResidentSplitSerial, ResidentSplitOverlap };

// The weights of one sparse MoE block, which the loaded model owns. The
// router and the shared expert's scalar gate are float tensors (llama.cpp
// keeps a GGUF's unquantized; an MLX target's load as their F32 values), and
// they run in fp32; a block without the gate (!MoeShape::sharedGate) leaves
// it empty. The routed segments hold `slots` experts, routed expert e
// in slot slotTable[e] (one uint32 per expert): every expert and the identity
// table when they are all resident, or an expert store's slots and the
// block's table there when they stream (`stream`, the block's index in it
// `streamBlock`). In the streamed table, bit 31 marks a resident slot and the
// low 31 bits hold its index; route grouping snapshots that bit per tile.
struct BlockMoeWeights final {
  QuantizedSegment router;           // [experts][hidden]
  QuantizedSegment sharedScalarGate; // [1][hidden]
  BlockExpertProjection gate;
  BlockExpertProjection up;
  BlockExpertProjection down;
  metal::MetalBuffer slotTable;
  uint32_t slots = 0;
  const MoeExpertStream *stream = nullptr;
  uint32_t streamBlock = 0;
};

// One MoE step of a block a load serves: its plan, and its buffers once the
// grouping wrote their tiles (MoeScratch::tileDescriptors and tileCount).
struct MoeLoadPart final {
  const MoeBuffers *buffers = nullptr;
  const MoePlan *plan = nullptr;
  const BlockMoeWeights *weights = nullptr;
};

// Routed experts that stream into the slots of a store (model::ExpertStore),
// which owns the blocks' slot tables. addLoad adds, after the grouping of
// block `block`'s steps `parts` (all of one phase). It reads and claims their
// missing experts while the GPU computes the resident expert tiles, then
// repacks the missing experts before their remaining passes; it may read a
// step's input (MoeBuffers::input).
// Several steps' parts load the union of their experts at once.
class MoeExpertStream {
public:
  virtual ~MoeExpertStream() = default;
  [[nodiscard]] virtual MoeStreamExecution executionMode() const noexcept = 0;
  virtual void addLoad(metal::CommandGraph &graph, std::span<const MoeLoadPart> parts, uint32_t block) const = 0;
  // spec ideas-25tps/49 (expert-major prefill): when the store runs a prefill
  // block's routed work in subsets of experts, adds all of it for `parts` (the
  // gather, each subset's load and expert passes, the ordered combine) and
  // returns true; the caller then adds neither addLoad nor addRouted. False
  // (the default) leaves everything to addLoad and addRouted.
  virtual bool addSubsetLoads(metal::CommandGraph &, std::span<const MoeLoadPart>, uint32_t) const { return false; }
  // Every streamed store defines whether/how it publishes previously read
  // candidates before routing. Keep this pure virtual so a missing override
  // cannot silently disable the production prefetch path.
  virtual void addPrefetch(metal::CommandGraph &graph, uint32_t block) const = 0;
  // A decode cycle's first host step, before block 0's mixer: the cycle's input
  // token ids (a uint32 per row, final once the draft ran) and verify rows.
  // The default does nothing; the store's token table reads block 0 early.
  virtual void addCycleStart(metal::CommandGraph &, const metal::MetalBuffer & /*tokens*/,
                             const metal::MetalBuffer & /*verifyRows*/, uint32_t /*rows*/) const {}
};

// Grouped-row scratch. Routes are sorted by expert into tiles of tileRows
// rows; every routed expert may leave one partially filled tile and no tile
// is empty, and each shared slice fills one tile per tileRows rows. The gate
// pass parks its output in expertOutput before the down pass overwrites it,
// so that field spans the wider of the two widths.
[[nodiscard]] constexpr uint32_t moeMaximumTiles(uint32_t rows, MoeShape shape,
                                                 uint32_t tileRows) noexcept {
  const uint32_t routed = rows * shape.expertsPerToken;
  return std::min(routed / tileRows + shape.experts, routed) +
         shape.sharedSlices * ((rows + tileRows - 1) / tileRows);
}

struct MoeWorkspace final {
  uint64_t selectedExpertsBytes = 0;
  uint64_t routingWeightsBytes = 0;
  uint64_t tileDescriptorsBytes = 0;
  uint64_t tileCountBytes = 0;
  uint64_t groupedRoutesBytes = 0;
  uint64_t routeRowsBytes = 0;
  uint64_t groupedInputBytes = 0;
  uint64_t expertIntermediateBytes = 0;
  uint64_t expertOutputBytes = 0;
  // The row sums of the Table16 tiles the GGUF register expert tile reads.
  uint64_t groupedSumsBytes = 0;
  bool operator==(const MoeWorkspace &) const = default;
};

// The scratch buffers of one MoE dispatch, sized by a plan's MoeWorkspace.
struct MoeScratch final {
  // rows * routesPerToken() routes: expert ids and fp32 routing weights.
  metal::MetalBuffer selectedExperts;
  metal::MetalBuffer routingWeights;
  // Sized by moeMaximumTiles(): tile descriptors, the tile count with the
  // expert passes' grids (MoeTileCount), the route at each grouped row,
  // each route's grouped row, and the grouped rows' inputs, intermediates and
  // outputs. The router parks its fp32 scores in groupedInput until the
  // gather claims it.
  metal::MetalBuffer tileDescriptors;
  metal::MetalBuffer tileCount;
  metal::MetalBuffer groupedRoutes;
  metal::MetalBuffer routeRows;
  metal::MetalBuffer groupedInput;
  metal::MetalBuffer expertIntermediate;
  metal::MetalBuffer expertOutput;
  // GGUF register plans: the row sums of the Table16 tiles in groupedInput.
  metal::MetalBuffer groupedSums;
};

// Each scratch buffer with the workspace field that sizes it, in field order.
struct MoeScratchField final {
  metal::MetalBuffer MoeScratch::*buffer;
  uint64_t MoeWorkspace::*bytes;
  const char *name;
};
inline constexpr std::array<MoeScratchField, 10> kMoeScratchFields{{
    {&MoeScratch::selectedExperts, &MoeWorkspace::selectedExpertsBytes, "MoE selected experts"},
    {&MoeScratch::routingWeights, &MoeWorkspace::routingWeightsBytes, "MoE routing weights"},
    {&MoeScratch::tileDescriptors, &MoeWorkspace::tileDescriptorsBytes, "MoE tile descriptors"},
    {&MoeScratch::tileCount, &MoeWorkspace::tileCountBytes, "MoE tile count"},
    {&MoeScratch::groupedRoutes, &MoeWorkspace::groupedRoutesBytes, "MoE grouped routes"},
    {&MoeScratch::routeRows, &MoeWorkspace::routeRowsBytes, "MoE route rows"},
    {&MoeScratch::groupedInput, &MoeWorkspace::groupedInputBytes, "MoE grouped input"},
    {&MoeScratch::expertIntermediate, &MoeWorkspace::expertIntermediateBytes, "MoE expert intermediate"},
    {&MoeScratch::expertOutput, &MoeWorkspace::expertOutputBytes, "MoE expert output"},
    {&MoeScratch::groupedSums, &MoeWorkspace::groupedSumsBytes, "MoE grouped sums"},
}};
static_assert(sizeof(MoeWorkspace) == kMoeScratchFields.size() * sizeof(uint64_t) &&
              sizeof(MoeScratch) == kMoeScratchFields.size() * sizeof(metal::MetalBuffer),
              "every scratch buffer is in kMoeScratchFields");
// The workspace fields of kMoeScratchFields, in its order.
inline constexpr auto kMoeWorkspaceFields = [] {
  std::array<uint64_t MoeWorkspace::*, kMoeScratchFields.size()> fields{};
  for (size_t i = 0; i < fields.size(); ++i) fields[i] = kMoeScratchFields[i].bytes;
  return fields;
}();

// The tile applies to grouping, gather and the expert passes together;
// changing it never changes the physical rows in a command. Plans run their
// passes on M8 tiles, or on M32 tiles to prefill (moeGgufPrefillTile).
enum class MoeExpertTile : uint8_t { M8 = 8, M32 = 32 };

// The expert tile of GGUF plans, which run grouped passes (gate, up with
// silu(gate), down; the staged tile runs gate and up in one pass) over the
// GGUF image: the half-staged tiles of
// kernels/shared/moe_gguf.metal, or Register, the exact register tile of
// kernels/decode/linear_gguf_sgmatrix.metal over Table16 tiles of the
// grouped rows (8-row tiles only). Apple9 GPUs of more than 10 cores run
// Register in both phases but for experts mostly in a format they stage. In
// decode, as Apple9's dense GGUF projections do (LinearGguf.cpp): its matrix
// operations share the FP32 pipe, where the register tile beats staging. In
// prefill it keeps the decode numerics at a cost: the staged 32-row tiles run
// long chunks faster.
// Hybrid uses the register/Table16 tile for the two gate/up projections and
// the staged tile for down. It is useful when down's K does not fill a whole
// register coefficient unit, while gate/up do.
// NonMma (SPLASH_MOE_TILE=nm, decode plans only, default off) runs the Table16 plan's gate/up (one fused pass) and down
// on the non-MMA fp32 kernels of kernels/common/moe_nm.h, which decode each weight once and dot it against the tile's
// live rows (1-4 per pass): faster than staged or the MMA register tile on the thin tiles of decode, and one kernel
// family for every decode tile, so a row's result does not depend on its tile or on how many rows the step has.
enum class MoeGgufTile : uint8_t {
  Staged,
  Register,
  Hybrid,
  NonMma,
  StagedB2,
  StagedC128,
  StagedB2C128,
};

[[nodiscard]] constexpr bool isStagedFamily(MoeGgufTile tile) noexcept {
  return tile == MoeGgufTile::Staged || tile == MoeGgufTile::StagedB2 ||
         tile == MoeGgufTile::StagedC128 || tile == MoeGgufTile::StagedB2C128;
}

// The formats the non-MMA tile takes (kernels/decode/linear_gguf_sgmatrix.metal instantiates a gate/up kernel per
// routed gate/up format and a down kernel per routed down format; the shared expert runs on the register kernels): the formats of Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S.
[[nodiscard]] constexpr bool moeNmRoutedGateUpFormat(uint32_t f) noexcept {
  return f == GGUF_FMT_IQ3XXS || f == GGUF_FMT_IQ3S || f == GGUF_FMT_IQ2S || f == GGUF_FMT_IQ4XS;
}
[[nodiscard]] constexpr bool moeNmRoutedDownFormat(uint32_t f) noexcept {
  return f == GGUF_FMT_IQ4NL || f == GGUF_FMT_Q20;
}
[[nodiscard]] constexpr bool moeNmSharedGateUpFormat(uint32_t f) noexcept {
  return f == GGUF_FMT_Q4K || f == GGUF_FMT_Q5K || f == GGUF_FMT_Q6K || f == GGUF_FMT_IQ4XS || f == GGUF_FMT_Q80;
}
// The shared expert runs on the register kernels (moe_expert_gguf_sg_*_sh). Its down format must be one that reads no row
// sums (Q8_0): the plan's sums for the Table16 tiles live in expertOutput, which the down dispatches overwrite.
[[nodiscard]] constexpr bool moeNmSharedDownFormat(uint32_t f) noexcept { return f == GGUF_FMT_Q80; }
// Whether a tensor of `columns` inputs in `format` is whole 64-input spans (Table16's) of whole meta units.
[[nodiscard]] constexpr bool moeNmRows(uint32_t format, uint64_t columns) noexcept {
  return format < GGUF_FMT_COUNT && columns % 64 == 0 && (columns / 32) % kQuantFormats[format].meta_groups == 0;
}
// Why the non-MMA tile does not take a block whose six expert tensors (routed/shared gate, up, down) are in `formats`
// of K = hidden/intermediate inputs; empty when it does. A block's gate and up routed formats must agree (one fused
// kernel), and so must nothing else.
[[nodiscard]] constexpr std::string_view moeNmRefusal(const std::array<uint32_t, 6> &formats, uint32_t hidden,
                                                      uint32_t intermediate, uint32_t sharedSlices) noexcept {
  if (sharedSlices != 1) return "the shared expert is not one slice";
  const auto [routedGate, sharedGate, routedUp, sharedUp, routedDown, sharedDown] = formats;
  if (routedGate != routedUp) return "gate and up routed experts are in different formats";
  if (!moeNmRoutedGateUpFormat(routedGate) || !moeNmRoutedGateUpFormat(routedUp)) return "routed gate/up format not supported";
  if (!moeNmRoutedDownFormat(routedDown)) return "routed down format not supported";
  if (!moeNmSharedGateUpFormat(sharedGate) || !moeNmSharedGateUpFormat(sharedUp)) return "shared gate/up format not supported";
  if (!moeNmSharedDownFormat(sharedDown)) return "shared down format not supported";
  if (!moeNmRows(routedGate, hidden) || !moeNmRows(routedDown, intermediate))
    return "a routed expert row is not whole spans of whole meta units";
  if (!quant_register_tensor(sharedGate, hidden) || !quant_register_tensor(sharedUp, hidden) ||
      !quant_register_tensor(sharedDown, intermediate))
    return "a shared expert row does not fit the register tile";
  return {};
}

// Apple9 stages experts mostly in a format apple9StagesFormat names: one
// 35B-shaped layer on a 40-core M3 Max decodes UD-Q2_K_XL's IQ2_XS and
// IQ3_XXS experts, and the IQ2, IQ3_XXS and IQ1 formats alone, 4-21% faster
// staged at B1-B4, where Q4_K/Q5_K, Q2_K and IQ4_XS experts take 3-34% longer.
// Apple9 GPUs of 10 cores or fewer (the base M3 and M4) stage experts in every
// format, in both phases: on a 10-core M4 such a layer in each of the 25
// formats the register tile takes, and one of Flash-Next's shape in 4-bit
// formats, take 12-45% less time staged at B1-B4 with rows routed at random,
// up to 17% less with each lane's rows routed among few experts (IQ4_NL at B1:
// 1% more) and 7-28% less on a 2048-row chunk (at most 4% more on 128- to
// 512-row chunks). The M3 Max's numbers predate the staged tile's one gate/up
// pass and its column tile for an expert's lone tile of one or two rows: at
// their code the M4 too ran Q4_K/Q5_K, Q2_K and IQ4_XS experts 2-15% faster on
// the register tile, so larger GPUs, unmeasured since, keep it.
// SPLASH_MOE_TILE=nm picks NonMma for decode plans when the whole model's expert formats are supported
// (shape.nmFormats); otherwise, and for prefill plans, the choice is the one without the variable.
[[nodiscard]] inline MoeGgufTile moeGgufTile(GpuFamilyClass family, uint32_t cores, MoeShape shape,
                                             MoePhase phase = MoePhase::Decode) noexcept {
  if (const char *tileEnv = std::getenv("SPLASH_MOE_TILE")) {
    if (std::string_view(tileEnv) == "staged") return MoeGgufTile::Staged;
    if (std::string_view(tileEnv) == "register") return MoeGgufTile::Register;
    if (std::string_view(tileEnv) == "hybrid") return MoeGgufTile::Hybrid;
    if (std::string_view(tileEnv) == "nm" && phase == MoePhase::Decode && shape.nmFormats) return MoeGgufTile::NonMma;
    if (std::string_view(tileEnv) == "staged_b2") return MoeGgufTile::StagedB2;
    if (std::string_view(tileEnv) == "staged_c128") return MoeGgufTile::StagedC128;
    if (std::string_view(tileEnv) == "staged_b2_c128") return MoeGgufTile::StagedB2C128;
  }
  return family == GpuFamilyClass::Apple9 && cores > 10 && shape.registerFormats &&
                 !apple9StagesFormat(shape.expertFormat)
             ? MoeGgufTile::Register
             : MoeGgufTile::Staged;
}

// The rows of a GGUF prefill plan's tiles on the device's `tile`: 8 on the
// register tile. Staged: 8-row tiles while the chunk's routes average at most
// one row per expert (rows * topK <= experts), where the two tiles take the
// same time, and 32-row tiles beyond, which stream an expert's weights once
// for up to 32 of its rows (its tiles run 8-, 16- or 32-row matmuls by their
// live rows, moe_live_rows).
[[nodiscard]] constexpr MoeExpertTile moeGgufPrefillTile(MoeShape shape, uint32_t rows,
                                                         MoeGgufTile tile) noexcept {
  return !isStagedFamily(tile) ||
                 uint64_t{rows} * shape.expertsPerToken <= shape.experts
             ? MoeExpertTile::M8
             : MoeExpertTile::M32;
}

// The device's policy for a MoE plan, which the execution plans derive.
struct MoeConfig final {
  // M8 for decode plans; a prefill plan takes moeGgufPrefillTile's.
  MoeExpertTile expertTile = MoeExpertTile::M8;
  // The execution plans derive it from the GPU family, its planned core count
  // and the expert formats (moeGgufTile).
  MoeGgufTile ggufTile = MoeGgufTile::Staged;
  // The tile of the F32 router; the execution plans derive it from the
  // device and the plan's rows (Linear::ggufFloatTile).
  FloatTile ggufRouterTile = FloatTile::Simdgroup;
  // Force mixed gate/up kernel (_gate_up_mixed) even when formats match (for microbenchmarks)
  bool forceMixed = false;
  bool operator==(const MoeConfig &) const = default;
};

// Constructed by the operator so workspace sizing and encoding use the same plan.
class MoePlan final {
public:
  [[nodiscard]] MoeShape shape() const noexcept { return shape_; }
  [[nodiscard]] uint32_t rows() const noexcept { return rows_; }
  [[nodiscard]] MoePhase phase() const noexcept { return phase_; }
  [[nodiscard]] MoeConfig configuration() const noexcept { return config_; }
  [[nodiscard]] uint32_t tileRows() const noexcept {
    return static_cast<uint32_t>(config_.expertTile);
  }
  [[nodiscard]] uint32_t maximumTiles() const noexcept { return maximumTiles_; }
  [[nodiscard]] const MoeWorkspace &workspace() const noexcept {
    return workspace_;
  }

private:
  friend struct MoE;
  MoePlan(MoeShape shape, uint32_t rows, MoeConfig config, MoePhase phase);

  MoeShape shape_;
  uint32_t rows_;
  MoePhase phase_;
  MoeConfig config_;
  uint32_t maximumTiles_;
  MoeWorkspace workspace_;
};

// SPLASH_LOOKAHEAD_PARTIAL's chained router inputs: the rows layer L+d's
// router reads after the provisional chain carried layer L's output through
// layers L+1..L+d, one entry per depth d = 1..count. `rows` is the row count
// each entry holds (a single-lane step computes one row).
struct MoeLookahead final {
  std::array<metal::MetalBuffer, MOE_MAXIMUM_LOOKAHEAD_DEPTH> inputs{};
  uint32_t count = 0;
  uint32_t rows = 0;
};

struct MoeBuffers final {
  // Diagnostic-only identity for the input rows; not read by any kernel.
  struct TraceRow final {
    uint64_t requestId = 0;
    uint64_t cycle = 0;
    uint32_t lane = 0;
    uint64_t logicalPosition = 0;
  };
  metal::MetalBuffer input;
  metal::MetalBuffer residual;
  metal::MetalBuffer output;
  MoeScratch scratch;
  // A verify step's lanes' verify rows, a uint32 per lane (the draft
  // selector's, ops::DraftSelector::addVerifyRows): its routing routes each lane's verify
  // rows alone (moe_group_routes_verified*), and a streamed load predicts the
  // next block's experts from them. Empty, every row routes.
  metal::MetalBuffer verifyRows;
  std::span<const TraceRow> traceRows{};
  // Per-block/per-lane compact diagnostics, read only after command completion.
  metal::MetalBuffer residentErrorSummaries;
  // A decode verify step's input token ids, a uint32 per row (host-readable
  // once the step's draft ran): the streamed store's token table reads them.
  // Empty when the step does not carry them.
  metal::MetalBuffer inputTokens;
  // SPLASH_LOOKAHEAD_PARTIAL: adds, into a streamed block's deferred interval
  // and after `output` holds the resident-only combine of the block, the
  // dispatches that carry that provisional output through the next block's
  // mixers (and, with SPLASH_LOOKAHEAD_DEPTH > 1, its resident-only MoE) up to
  // the rows each deeper layer's router reads, and returns those rows.
  // Provisional values only: every buffer the dispatches write is rewritten by
  // the exact pass before it is read. Empty: no lookahead.
  std::function<MoeLookahead(metal::CommandGraph &)> lookahead{};
  // Set by the load when it added addRoutedResidentOutput: the resident tiles' down
  // projection is done (same kernel, same inputs, so the same rows), and
  // addRouted runs the down of the missing tiles alone.
  mutable bool residentDownDone = false;
  // spec ideas-25tps/52 T4: a prefill step's rows whose MoE output is read, a uint32 per row (1 live, 0 not): the
  // routing leaves the routed experts of the other rows out (moe_group_routes_verified* with one row a lane), whose
  // MoE output is then the shared expert's alone. A prefill's last layer reads only each sequence's last row.
  // Empty, every row routes.
  metal::MetalBuffer liveRows{};
};

// Routes and executes grouped experts from immutable weight views.
struct MoE final {
  [[nodiscard]] static bool traceEnabled();
  [[nodiscard]] static bool residentErrorTraceEnabled();
  static void completeResidentErrorTrace();
  static void finishResidentErrorTrace();
  static void discardResidentErrorTrace() noexcept;
  [[nodiscard]] static bool predictionTraceEnabled();
  static void tracePrediction(uint32_t producerBlock, uint32_t demandBlock, MoeShape shape, uint32_t rows,
                              std::span<const float> scores, std::span<const uint32_t> predictedRoutes,
                              std::span<const uint32_t> verifyRows,
                              std::span<const MoeBuffers::TraceRow> rowContexts);
  [[nodiscard]] static MoePlan prefillPlan(MoeShape shape, uint32_t rows, MoeConfig config);
  [[nodiscard]] static MoePlan decodePlan(MoeShape shape, uint32_t lanes, MoeConfig config);
  // A decode plan of exactly `rows` rows, which a provisional lookahead
  // chain uses to run one verify row instead of every lane's tile.
  [[nodiscard]] static MoePlan lookaheadPlan(MoeShape shape, uint32_t rows, MoeConfig config);
  // A step's routing (addRouting: the router, the selection and the
  // grouping into tiles), the load of its streamed experts, and its routed
  // work (addRouted: the gather, the expert passes and the combine). Steps
  // that share a load run their routings, one load of the union, then their
  // routed work, each in its own scratch.
  static void add(metal::CommandGraph &graph, const MoeBuffers &buffers,
                  const BlockMoeWeights &weights, const MoePlan &plan);
  static void addRouting(metal::CommandGraph &graph, const MoeBuffers &buffers,
                         const BlockMoeWeights &weights, const MoePlan &plan);
  static void addRouted(metal::CommandGraph &graph, const MoeBuffers &buffers,
                        const BlockMoeWeights &weights, const MoePlan &plan);
  // spec ideas-25tps/49: addRouted split for expert-major prefill. The gather of
  // the gather of the tiles of subset `subset` and their gate/up and down passes (tiles whose descriptor
  // `resident` field is MoeTileExecutionSubsetBase + subset (the host step of
  // the subset's load writes the tags); and the ordered combine of every route's
  // output, whose per-row order is addRouted's.
  // `gatherList` and `gatherGrid` are the host step's list of the subset's tile indices and the grid of their count.
  // spec ideas-25tps/52 T1: with `passList` and `passGrid` (listedPassMode(plan) > 0), the subset's gate/up and down
  // passes run over the host step's list of work items (MOE_PASS_ITEM_*: a tile, or two of one expert under mode 2)
  // on the grids in passGrid (a MoeTileCount: the item count, the gate/up and the down grids) instead of every tile.
  static void addRoutedSubset(metal::CommandGraph &graph, const MoeBuffers &buffers,
                              const BlockMoeWeights &weights, const MoePlan &plan, uint32_t subset,
                              const metal::MetalBuffer &gatherList, const metal::MetalBuffer &gatherGrid,
                              const metal::MetalBuffer *passList = nullptr, const metal::MetalBuffer *passGrid = nullptr);
  // SPLASH_PREFILL_MOE_LIST: 0 (default) the subset passes run every tile's threadgroups, which exit unless the tile
  // is the subset's; 1 they run a list of the subset's tiles; 2 the list pairs an expert's full tile with its next
  // tile (moe_expert_gguf_m32l_*). Only plans on the staged 32-row tile take a list: 0 for every other plan.
  [[nodiscard]] static uint32_t listedPassMode(const MoePlan &plan);
  static void addCombine(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan);
  // The gather and the resident expert tiles of a streamed MoE part. The
  // ExpertStore inserts this in the deferred-read interval; missing tiles and
  // the ordered combine remain in addRouted after the reads and repacks.
  static void addRoutedResident(metal::CommandGraph &graph, const MoeBuffers &buffers,
                               const BlockMoeWeights &weights, const MoePlan &plan);
  // The down projection of the resident tiles over their intermediate
  // (addRoutedResident wrote it) and the combine of their routes alone into
  // buffers.output: the provisional output of a block whose missing experts
  // have not loaded. Nothing it writes is read by the exact pass before the
  // exact pass rewrites it.
  static void addRoutedResidentOutput(metal::CommandGraph &graph, const MoeBuffers &buffers,
                                      const BlockMoeWeights &weights, const MoePlan &plan);
  // The routing of `rows` rows of `input` by a block's `router` and
  // `sharedScalarGate` (unread without shape.sharedGate): the router's fp32
  // scores in `scores` (rows of shape.routerWidth()), then each row's top-k
  // experts and the shared slices with their routing weights in `selected`
  // and `routingWeights` (shape.routesPerToken() per row).
  static void addRoutes(metal::CommandGraph &graph, const metal::MetalBuffer &input, const QuantizedSegment &router,
                        const QuantizedSegment &sharedScalarGate, const metal::MetalBuffer &scores,
                        const metal::MetalBuffer &selected, const metal::MetalBuffer &routingWeights, uint32_t rows,
                        MoeShape shape, FloatTile routerTile);
  // A streamed experts' load (MoeExpertStream::addLoad): the gate, up and
  // down projections of up to `jobs` experts, job j's projection z's native
  // rows in `staging` from sources[3j + z] (bytes) on, repacked into the
  // planes of slot slots[j] of `arena` as `params` lays them out. The host
  // step before it writes the sources, the slots and the grid
  // (expertLoadGroups threadgroups, the jobs it staged, 3) into `grid`.
  static void addExpertLoad(metal::CommandGraph &graph, const metal::MetalBuffer &staging,
                            const metal::MetalBuffer &arena, const metal::MetalBuffer &slots,
                            const metal::MetalBuffer &sources, const MoeExpertLoadParams &params, uint32_t jobs,
                            const metal::IndirectGrid &grid);
  // The threadgroups that repack one job's largest projection.
  [[nodiscard]] static uint32_t expertLoadGroups(const MoeExpertLoadParams &params) noexcept;
};

} // namespace splash::ops
