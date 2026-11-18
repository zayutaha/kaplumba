#include "model/ExpertStore.hpp"
#include "model/PackedMerge.hpp"
#include "model/PrefillExpertMajor.hpp"

#include "BoundedTrace.hpp"
#include "LoadTrace.hpp"
#include "E1Ledger.hpp"
#include "metal/abi/MoE.h"
#include "model/CandidateReservationRollback.hpp"
#include "model/ExpertBlockPolicy.hpp"
#include "model/ExpertOracle.hpp"
#include "model/ExpertLookahead.hpp"
#include "model/ExpertCandidateSelector.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/ColdScorePredictor.hpp"
#include "model/ExpertPredictor.hpp"
#include "model/Model.hpp"
#include "model/SlotRecycler.hpp"
#include "model/TokenExpertTable.hpp"
#include "model/SsdReadRequests.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"
#include <cstdio>
#include <unordered_map>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <cmath>
#include <limits>
#include <exception>
#include <iomanip>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#include <unistd.h>

namespace splash::model {
#if defined(SPLASH_EXPERT_STORE_TEST_HOOKS)
namespace expert_store_test {
namespace {
std::atomic<ReadHook> readHook{nullptr};
std::atomic<void *> readHookContext{nullptr};
} // namespace

void setReadHook(ReadHook hook, void *context) noexcept {
  readHookContext.store(context, std::memory_order_relaxed);
  readHook.store(hook, std::memory_order_release);
}

void beforeRead(uint32_t block, uint32_t expert, uint32_t projection, bool speculative) {
  if (const ReadHook hook = readHook.load(std::memory_order_acquire))
    hook(readHookContext.load(std::memory_order_relaxed), block, expert, projection, speculative);
}
} // namespace expert_store_test
#endif
namespace {
// Copies every (destination, source, bytes) in pieces of at most 16 MiB on up to SPLASH_RESIZE_COPY_THREADS
// threads (default 8; 1 copies on the caller alone). Each byte is copied once, as memcpy would.
void parallelCopy(std::span<const std::tuple<char *, const char *, uint64_t>> copies) {
  static const unsigned threads = [] {
    const char *value = std::getenv("SPLASH_RESIZE_COPY_THREADS");
    const unsigned long n = value && *value ? std::strtoul(value, nullptr, 10) : 8ul;
    return static_cast<unsigned>(std::clamp<unsigned long>(n, 1, 16));
  }();
  constexpr uint64_t kPiece = 16ull << 20;
  std::vector<std::tuple<char *, const char *, uint64_t>> pieces;
  for (const auto &[to, from, bytes] : copies)
    for (uint64_t at = 0; at < bytes; at += kPiece) pieces.emplace_back(to + at, from + at, std::min(kPiece, bytes - at));
  std::atomic<size_t> next{0};
  const auto work = [&] {
    for (size_t index; (index = next.fetch_add(1)) < pieces.size();) {
      const auto &[to, from, bytes] = pieces[index];
      std::memcpy(to, from, bytes);
    }
  };
  std::vector<std::thread> helpers;
  for (unsigned t = 1; t < std::min<size_t>(threads, pieces.size()); ++t) helpers.emplace_back(work);
  work();
  for (std::thread &helper : helpers) helper.join();
}

class ExpertSlotTrace final {
public:
  static std::shared_ptr<ExpertSlotTrace> fromEnvironment() {
    const char *path = std::getenv("SPLASH_EXPERT_SLOT_TRACE");
    if (!path || !*path) return {};
    uint64_t limit = 512ull << 20;
    if (const char *text = std::getenv("SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES"); text && *text) {
      limit = BoundedTrace::parseLimit(text, "SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES");
    }
    return std::shared_ptr<ExpertSlotTrace>(new ExpertSlotTrace(path, limit));
  }

  ~ExpertSlotTrace() { finish(); }

  void event(std::string fields) {
    const std::lock_guard lock(mutex_);
    if (finished_ || truncated_) return;
    const uint64_t timestamp = monotonicNanoseconds();
    std::ostringstream line;
    line << "{\"type\":\"event\",\"sequence\":" << sequence_++ << ",\"timestamp_ns\":" << timestamp
         << ',' << fields << "}\n";
    const std::string encoded = line.str();
    constexpr uint64_t footerReserve = 128;
    if (bytes_ > limit_ - footerReserve || encoded.size() > limit_ - footerReserve - bytes_) {
      truncated_ = true;
      return;
    }
    file_.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
    if (!file_) throw std::runtime_error("expert slot trace write failed");
    bytes_ += encoded.size();
    ++events_;
  }

  void eventNoexcept(std::string fields) noexcept {
    try {
      event(std::move(fields));
    } catch (...) {
    }
  }

  void shadowPrediction(uint64_t sourceRoute, uint32_t producerBlock, uint32_t demandBlock,
                        std::span<const ops::MoeBuffers::TraceRow> rowContexts,
                        std::span<const uint32_t> verifyRows,
                        const std::vector<std::vector<uint32_t>> &candidates, uint64_t scoreElapsedNanoseconds) {
    if (rowContexts.size() != candidates.size())
      throw std::invalid_argument("shadow prediction row count differs from contexts");
    std::ostringstream fields;
    fields << "\"kind\":\"shadow_prediction\",\"source_route\":" << sourceRoute
           << ",\"producer_block\":" << producerBlock << ",\"demand_block\":" << demandBlock
           << ",\"rows\":" << rowContexts.size() << ",\"score_elapsed_ns\":" << scoreElapsedNanoseconds
           << ",\"score_ns_per_row\":" << (rowContexts.empty() ? 0 : scoreElapsedNanoseconds / rowContexts.size())
           << ",\"verify_rows\":[";
    for (size_t i = 0; i < verifyRows.size(); ++i) {
      if (i) fields << ',';
      fields << verifyRows[i];
    }
    fields << "],\"row_contexts\":[";
    for (size_t i = 0; i < rowContexts.size(); ++i) {
      if (i) fields << ',';
      const auto &row = rowContexts[i];
      fields << '[' << row.requestId << ',' << row.cycle << ',' << row.lane << ',' << row.logicalPosition << ']';
    }
    fields << "],\"candidates\":[";
    for (size_t row = 0; row < candidates.size(); ++row) {
      if (row) fields << ',';
      fields << '[';
      for (size_t i = 0; i < candidates[row].size(); ++i) {
        if (i) fields << ',';
        fields << candidates[row][i];
      }
      fields << ']';
    }
    fields << ']';
    event(fields.str());
  }

  void candidateSelection(uint64_t sourceRoute, uint32_t producerBlock, uint32_t demandBlock, uint32_t pool,
                          const ExpertCandidateSelection &selection, ExpertAdmissionBudget budget) {
    std::ostringstream fields;
    fields << "\"kind\":\"candidate_selection\",\"source_route\":" << sourceRoute
           << ",\"producer_block\":" << producerBlock << ",\"demand_block\":" << demandBlock
           << ",\"pool\":" << pool << ",\"union_size\":" << selection.rankedUnion.size()
           << ",\"available_slots\":" << budget.availableSlots << ",\"expert_cap\":" << budget.experts
           << ",\"byte_cap\":" << budget.bytes << ",\"admitted_count\":" << selection.admitted.size()
           << ",\"admitted_bytes\":" << selection.admittedBytes
           << ",\"skipped_resident\":" << selection.skippedResident
           << ",\"skipped_in_flight\":" << selection.skippedInFlight
           << ",\"rejected_budget\":" << selection.rejectedByBudget << ",\"admitted\":[";
    for (size_t i = 0; i < selection.admitted.size(); ++i) {
      if (i) fields << ',';
      fields << selection.admitted[i].expert;
    }
    fields << ']';
    event(fields.str());
  }

  void finish() noexcept {
    const std::lock_guard lock(mutex_);
    if (finished_) return;
    finished_ = true;
    if (file_.is_open()) {
      file_ << "{\"type\":\"end\",\"events\":" << events_ << ",\"truncated\":"
            << (truncated_ ? "true" : "false") << "}\n";
      file_.flush();
      file_.close();
    }
  }

private:
  ExpertSlotTrace(const char *path, uint64_t limit) : file_(path, std::ios::out | std::ios::trunc), limit_(limit) {
    if (!file_) throw std::runtime_error("cannot open SPLASH_EXPERT_SLOT_TRACE");
    const std::string header = "{\"type\":\"begin\",\"version\":1,\"pid\":" +
                               std::to_string(::getpid()) + ",\"limit_bytes\":" +
                               std::to_string(limit_) + "}\n";
    file_.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!file_) throw std::runtime_error("cannot write expert slot trace header");
    bytes_ = header.size();
  }

  static uint64_t monotonicNanoseconds() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  std::mutex mutex_;
  std::ofstream file_;
  const uint64_t limit_;
  uint64_t sequence_ = 0, events_ = 0, bytes_ = 0;
  bool truncated_ = false, finished_ = false;
};

std::string slotEvent(const char *kind, uint64_t route, uint32_t block, uint32_t pool, uint32_t expert,
                      uint32_t slot, uint64_t generation, uint64_t request, uint64_t cycle,
                      const char *extra = "") {
  std::ostringstream fields;
  fields << "\"kind\":\"" << kind << "\",\"route\":" << route << ",\"block\":" << block
         << ",\"pool\":" << pool << ",\"expert\":" << expert << ",\"slot\":" << slot
         << ",\"generation\":" << generation << ",\"request\":" << request << ",\"cycle\":" << cycle;
  if (*extra) fields << ',' << extra;
  return fields.str();
}

std::string hexDigest(std::span<const uint8_t> digest) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string result;
  result.reserve(digest.size() * 2);
  for (uint8_t byte : digest) {
    result.push_back(digits[byte >> 4]);
    result.push_back(digits[byte & 0x0f]);
  }
  return result;
}

bool environmentFlag(const char *name) {
  const char *value = std::getenv(name);
  if (!value || !*value || std::string_view(value) == "0") return false;
  if (std::string_view(value) == "1") return true;
  throw std::invalid_argument(std::string(name) + " must be 0 or 1");
}

constexpr uint32_t kLookaheadSentinel = 0xFFFFFFFFu;

uint64_t environmentUnsigned(const char *name, uint64_t fallback, uint64_t maximum) {
  const char *text = std::getenv(name);
  if (!text || !*text) return fallback;
  const char *end = text;
  while (*end) ++end;
  uint64_t value = 0;
  const auto [after, error] = std::from_chars(text, end, value);
  if (error != std::errc{} || after != end || !value || value > maximum)
    throw std::invalid_argument(std::string(name) + " is invalid");
  return value;
}

// Like environmentUnsigned, but zero is a meaningful value rather than an
// omission (SPLASH_LOOKAHEAD_WAIT_US=0 must select the no-wait default).
uint64_t environmentUnsignedOrZero(const char *name, uint64_t maximum) {
  const char *text = std::getenv(name);
  if (!text || !*text) return 4000;
  const char *end = text;
  while (*end) ++end;
  uint64_t value = 0;
  const auto [after, error] = std::from_chars(text, end, value);
  if (error != std::errc{} || after != end || value > maximum)
    throw std::invalid_argument(std::string(name) + " is invalid");
  return value;
}

constexpr uint32_t kNoSlot = UINT32_MAX;
constexpr uint32_t kResidentBit = MOE_SLOT_RESIDENT_BIT;
// The most bytes one read of a read-ahead reads (Impl::Piece), and the
// readers that read ahead: what the round that stops a read-ahead waits for
// is the pieces its readers took. An M5 Max's SSD reads 460 KiB pieces
// at 7.25 GB/s from four threads and at 7.41 GB/s from eighteen, but each
// then takes 276 us instead of 1223 us.
constexpr uint64_t kAheadPieceBytes = 1024 << 10;
constexpr unsigned kAheadReaders = 8;
// Apple silicon's pages: a read the kernel does straight into memory
// (F_NOCACHE without the buffer cache) starts and ends on them in the file
// and in memory. With its ends elsewhere it goes through the buffer cache:
// on an M5 Pro, four threads read 460 KiB pieces at 8.1 GB/s that way and
// at 9.3 GB/s (of the pieces' bytes) widened to whole pages, with 0.04
// instead of 0.09 CPU seconds per GB.
constexpr uint64_t kPageBytes = 16 << 10;

// SPLASH_EXPERT_PACKED=<prefix>: <prefix>.bin holds every expert's projections
// next to each other (each 16 KiB aligned), <prefix>.idx maps each expert
// projection's GGUF file offset to its packed offset. Same bytes, read adjacent.
// Unset: <model>/../splash-iq3-packed/experts is used when its index exists.
// Missing files fall back to the GGUF reads with one log line (R2).
struct PackedExperts final {
  std::unique_ptr<WeightSource> file;
  std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> at; // src -> (packed, bytes)
  mutable std::atomic<uint64_t> hits{0}, misses{0};
};
std::atomic<bool> packedExpertIndex{false};
PackedExperts *openPackedExperts(const std::string &prefix) {
  std::error_code error;
  if (!std::filesystem::exists(prefix + ".idx", error) || !std::filesystem::exists(prefix + ".bin", error)) {
    std::fprintf(stderr, "packed experts: %s.idx or .bin is missing, reading the GGUF\n", prefix.c_str());
    return nullptr;
  }
  auto *p = new PackedExperts;
  p->file = std::make_unique<WeightSource>(prefix + ".bin");
  std::ifstream index(prefix + ".idx");
  uint64_t src = 0, dst = 0, bytes = 0;
  while (index >> src >> dst >> bytes) p->at.emplace(src, std::make_pair(dst, bytes));
  if (p->at.empty()) {
    std::fprintf(stderr, "packed experts: %s.idx is empty, reading the GGUF\n", prefix.c_str());
    delete p;
    return nullptr;
  }
  std::fprintf(stderr, "packed experts: %zu projections from %s.bin\n", p->at.size(), prefix.c_str());
  return p;
}
// <model>/../splash-iq3-packed/experts, the layout the installer and the
// stack bench use; empty when neither candidate has an index.
std::string defaultPackedPrefix(const std::string &modelDirectory) {
  if (modelDirectory.empty()) return {};
  const std::filesystem::path directory(modelDirectory);
  for (const std::filesystem::path &candidate :
       {directory.parent_path() / "splash-iq3-packed" / "experts", directory / "splash-iq3-packed" / "experts"}) {
    std::error_code error;
    if (std::filesystem::exists(candidate.string() + ".idx", error)) return candidate.string();
  }
  return {};
}
// A decode cycle's most rows: every lane's verify rows.
constexpr uint32_t kCycleRows = ExecutionLimits::maximumBatchWidth * ExecutionLimits::targetVerifyRows;

// The rows a sizing call stages: a decode cycle's most rows for the lanes the
// runtime runs. The default is the compile-time ceiling; a single-user runtime
// sets SPLASH_EXPERT_STAGING_LANES=1 so the staging holds one lane's places
// instead of four. Read at every call so plan, construction and growth agree;
// it must not change while a store lives.
uint32_t stagingCycleRows() {
  const char *environment = std::getenv("SPLASH_EXPERT_STAGING_LANES");
  if (!environment || !*environment) return kCycleRows;
  char *end = nullptr;
  errno = 0;
  const unsigned long lanes = std::strtoul(environment, &end, 10);
  if (errno || !end || *end || lanes < 1 || lanes > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("SPLASH_EXPERT_STAGING_LANES must be an integer from 1 to " +
                                std::to_string(ExecutionLimits::maximumBatchWidth));
  return static_cast<uint32_t>(lanes) * ExecutionLimits::targetVerifyRows;
}

// A fixed slot table for the shared per-layout pool, when the profile sets
// one: comma-separated slot counts in layout order. Empty means the planner's
// block-weighted binary search. Read per call, like the staging lanes; it must
// not change while a store lives.
std::vector<uint32_t> expertSlotsByLayout() {
  const char *environment = std::getenv("SPLASH_EXPERT_SLOTS_BY_LAYOUT");
  if (!environment || !*environment) return {};
  std::vector<uint32_t> table;
  const char *at = environment;
  for (;;) {
    char *end = nullptr;
    errno = 0;
    const unsigned long value = std::strtoul(at, &end, 10);
    if (errno || end == at || value == 0 || value > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYOUT must be comma-separated positive integers");
    table.push_back(static_cast<uint32_t>(value));
    if (*end == '\0') return table;
    if (*end != ',')
      throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYOUT must be comma-separated positive integers");
    at = end + 1;
  }
}

std::vector<uint32_t> expertSlotsByLayer() {
  const char *environment = std::getenv("SPLASH_EXPERT_SLOTS_BY_LAYER");
  if (!environment || !*environment) return {};
  if (std::string_view(environment) == "optimal") {
    // 48-layer greedy allocation scaled to 4,187 slots (matches 9200M budget with 8359 MiB arena)
    return {
        108, 114, 105, 71,  89, 99, 108, 99,  79, 73, 77,  83,
        110, 89,  88,  64,  69, 88, 115, 88,  97, 90, 121, 72,
        84,  70,  76,  80,  93, 87, 80,  58,  65, 84, 101, 86,
        87,  99,  143, 58,  59, 79, 105, 68,  83, 86, 77,  83
    };
  }
  std::vector<uint32_t> table;
  const char *at = environment;
  for (;;) {
    char *end = nullptr;
    errno = 0;
    const unsigned long value = std::strtoul(at, &end, 10);
    if (errno || end == at || value == 0 || value > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYER must be comma-separated positive integers or 'optimal'");
    table.push_back(static_cast<uint32_t>(value));
    if (*end == '\0') return table;
    if (*end != ',')
      throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYER must be comma-separated positive integers or 'optimal'");
    at = end + 1;
  }
}
// A prefill chunk is long when its rows route at least this many times as
// many experts as a block has: routed evenly, that many routes leave about
// e^-3, 5%, of the experts unrouted, so it routes nearly every expert.
constexpr uint64_t kLongChunkRoutes = 3;

// SPLASH_PREFILL_CARRY_AHEAD=1 (spec ideas-25tps/52): a long expert-major prefill command's read-ahead keeps what it
// read. Each subset's plan reads ahead, into the staging's free places, the block's experts its later subsets load
// and then the next block's missing experts (a long command routes nearly all of them); a new plan keeps the groups
// the last one read whole (Impl::carried) instead of dropping them, and a stage keeps the places of the groups a
// later subset or the next block loads. The command gets one empty subset more, so its last host step finds the last
// subset repacked and its places free for the next block.
bool carryAhead() {
  static const bool on = [] {
    const char *value = std::getenv("SPLASH_PREFILL_CARRY_AHEAD");
    return !value || *value != '0';
  }();
  return on;
}
// SPLASH_PREFILL_DEEP_AHEAD=1 (spec ideas-25tps/49): a prefill command's subsets read ahead through the staging's free
// places, not one subset ahead.
bool deepAhead() noexcept {
  static const bool on = [] {
    const char *value = std::getenv("SPLASH_PREFILL_DEEP_AHEAD");
    return value && std::string_view(value) == "1";
  }();
  return on;
}

// ExpertStoreStats::uses and Impl::stepTimes hold a use per ops::MoePhase,
// at its value.
static_assert(static_cast<size_t>(ops::MoePhase::Prefill) == 0 && static_cast<size_t>(ops::MoePhase::Decode) == 1);

constexpr uint64_t alignUp(uint64_t value, uint64_t alignment) noexcept {
  return (value + alignment - 1) / alignment * alignment;
}

// One projection of an expert of some size: rows x columns in format, its
// native rows rowBytes each, and the bytes of its planes.
struct ProjectionLayout final {
  uint32_t format = 0;
  uint64_t rows = 0;
  uint64_t columns = 0;
  uint64_t rowBytes = 0;
  std::array<uint64_t, 3> planes{}; // plane0, plane1, meta
  [[nodiscard]] uint64_t nativeBytes() const noexcept { return rows * rowBytes; }
  bool operator==(const ProjectionLayout &) const = default;
};
using ExpertLayout = std::array<ProjectionLayout, 3>; // gate, up, down

ExpertLayout expertLayout(const gguf::StreamedExperts &experts, ops::MoeShape shape) {
  const uint64_t intermediate = shape.expertIntermediateSize, hidden = shape.hiddenSize;
  const std::array<uint64_t, 3> rows{intermediate, intermediate, hidden}, columns{hidden, hidden, intermediate};
  ExpertLayout layout;
  for (size_t z = 0; z < layout.size(); ++z) {
    const gguf::Repack &repack = experts.projections[z];
    if (repack.format >= GGUF_FMT_COUNT || repack.rows != shape.experts * rows[z] || repack.columns != columns[z])
      throw std::invalid_argument("streamed experts do not match the MoE shape");
    const QuantFormat &format = kQuantFormats[repack.format];
    const GgufPlaneBytes planes = ggufPlaneBytes(format, rows[z], columns[z]);
    layout[z] = {repack.format, rows[z], columns[z], ggufRowBytes(format, columns[z]),
                 {planes.plane0, planes.plane1, planes.meta}};
  }
  return layout;
}

// The arena bytes of `slots` experts of a layout: each projection's planes
// in a region of their own.
uint64_t arenaBytes(const ExpertLayout &layout, uint64_t slots) noexcept {
  uint64_t bytes = 0;
  for (const ProjectionLayout &projection : layout)
    for (const uint64_t plane : projection.planes) bytes += alignWeightOffset(slots * plane);
  return bytes;
}

// Places of experts in the staging: place p's rows of projection z from
// at(p, z) on, in width[z] bytes, projection after projection, place after
// place. A place is a page wider than its expert's rows widened to whole
// pages, so that the rows of a run of consecutive experts in consecutive
// places, read widened to whole pages from the first place on, fit in them
// (Impl::Run), and every place starts on a page.
struct Places final {
  std::array<uint64_t, 3> base{}, width{};
  uint32_t count = 0;

  Places() = default;
  Places(const std::array<uint64_t, 3> &nativeBytes, uint32_t places) : count(places) {
    uint64_t at = 0;
    for (size_t z = 0; z < 3; ++z) {
      base[z] = at;
      width[z] = alignUp(nativeBytes[z], kPageBytes) + kPageBytes;
      at += uint64_t{places} * width[z];
    }
  }
  [[nodiscard]] uint64_t at(uint32_t place, uint32_t z) const noexcept { return base[z] + place * width[z]; }
  [[nodiscard]] uint64_t bytes() const noexcept { return base[2] + uint64_t{count} * width[2]; }
};

// What a store's blocks alone decide (the store and ExpertStore::
// fixedBytes): each block's layout, the layouts and their blocks, and the
// native bytes of each projection of a place, the most of a streamed
// layout's expert (of any layout's when none streams: the staging then only
// reads the sizes of one block, Impl::fill).
struct Geometry final {
  std::vector<uint32_t> layoutOf;
  std::vector<ExpertLayout> layouts;
  std::vector<uint32_t> blocks;
  std::array<uint64_t, 3> nativeBytes{};
  bool streamAll = false;

  // A layout of several blocks streams; one of one block holds every expert (unless streamAll is true).
  [[nodiscard]] bool streams(uint32_t layout) const noexcept { return streamAll || blocks[layout] > 1; }
};

Geometry geometryOf(const StreamedBlocks &streamed, ops::MoeShape shape) {
  if (!shape.valid() || streamed.blocks.empty()) throw std::invalid_argument("invalid expert store");
  Geometry g;
  for (const gguf::StreamedExperts &experts : streamed.blocks) {
    const ExpertLayout layout = expertLayout(experts, shape);
    const auto found = std::ranges::find(g.layouts, layout);
    const uint32_t index = static_cast<uint32_t>(found - g.layouts.begin());
    if (found == g.layouts.end()) {
      g.layouts.push_back(layout);
      g.blocks.push_back(0);
    }
    ++g.blocks[index];
    g.layoutOf.push_back(index);
  }
  for (uint32_t layout = 0; layout < g.layouts.size(); ++layout)
    for (size_t z = 0; z < 3; ++z)
      g.nativeBytes[z] = std::max(g.nativeBytes[z], g.layouts[layout][z].nativeBytes());
  return g;
}

// The staging: the experts of a block a decode cycle's rows may route, and
// at least two places, of which a round of a load that is not a decode
// step's stages one half.
Places stagingOf(const Geometry &g, ops::MoeShape shape) {
  return {g.nativeBytes,
          static_cast<uint32_t>(std::max<uint64_t>(
              2, std::min<uint64_t>(shape.experts, uint64_t{stagingCycleRows()} * shape.expertsPerToken)))};
}

struct FixedBytesBreakdown final {
  uint64_t staging = 0;
  uint64_t slotTable = 0;
  uint64_t other = 0;
  [[nodiscard]] uint64_t total() const noexcept { return staging + slotTable + other; }
};

FixedBytesBreakdown fixedBytesBreakdownOf(const Geometry &g, uint32_t blocks, ops::MoeShape shape) {
  const uint64_t prediction =
      uint64_t{kCycleRows} * (shape.routerWidth() + 2ULL * shape.routesPerToken()) * sizeof(float);
  return {.staging = stagingOf(g, shape).bytes(),
          .slotTable = uint64_t{blocks} * shape.experts * sizeof(uint32_t),
          .other = uint64_t{shape.experts} * (sizeof(uint32_t) + 3 * sizeof(uint64_t)) +
                   4 * sizeof(uint32_t) + prediction};
}

uint64_t fixedBytesOf(const Geometry &g, uint32_t blocks, ops::MoeShape shape) {
  return fixedBytesBreakdownOf(g, blocks, shape).total();
}

// Minimum streamed slots for a size/layout: in decode, a cycle routes at most
// kCycleRows * shape.expertsPerToken (8 * 10 = 80). At least 128 slots allows
// double-buffering and recycling without forcing all 512 experts to reside simultaneously,
// bounded above by shape.experts.
inline uint64_t minimumStreamedSlots(ops::MoeShape shape, uint32_t blockCount) noexcept {
  const uint64_t all = uint64_t{blockCount} * shape.experts;
  const uint64_t minFloor = blockCount == 1 ? 64ULL : 128ULL;
  const uint64_t minDecode = std::min<uint64_t>(
      shape.experts,
      std::max<uint64_t>(uint64_t{kCycleRows} * shape.expertsPerToken, minFloor));
  return std::min<uint64_t>(all, minDecode);
}

// The smallest store (ExpertStore::minimumBytes): its fixed bytes and an
// arena of each layout of a block's experts, which for a layout of one block
// are all of its experts, or minimumStreamedSlots when multiple layouts stream.
uint64_t minimumBytesOf(const Geometry &g, uint32_t blocks, ops::MoeShape shape) {
  const bool isolateBlocks = model::expertBlockIsolationEnabled();
  uint64_t bytes = fixedBytesOf(g, blocks, shape);
  const uint32_t requiredIsolatedSlots =
      model::isolatedRequiredSlots(shape.experts, shape.expertsPerToken, ExecutionLimits::targetVerifyRows);
  for (uint32_t layout = 0; layout < g.layouts.size(); ++layout) {
    if (isolateBlocks) {
      bytes += uint64_t{g.blocks[layout]} * arenaBytes(g.layouts[layout], requiredIsolatedSlots);
    } else {
      const uint64_t all = uint64_t{g.blocks[layout]} * shape.experts;
      uint64_t minSlots = shape.experts;
      if (g.streams(layout) && g.layouts.size() > 1) {
        minSlots = minimumStreamedSlots(shape, g.blocks[layout]);
      } else if (!g.streams(layout)) {
        minSlots = all;
      }
      bytes += arenaBytes(g.layouts[layout], minSlots);
    }
  }
  return bytes;
}

inline Geometry makeGeometry(const StreamedBlocks &streamed, ops::MoeShape shape,
                            const ExpertStoreOptions &options) {
  Geometry g = geometryOf(streamed, shape);
  const uint32_t blocks = static_cast<uint32_t>(streamed.blocks.size());
  if (options.streamAllBlocks || model::expertBlockIsolationEnabled() ||
      (options.memoryBytes != 0 && options.memoryBytes < minimumBytesOf(g, blocks, shape))) {
    g.streamAll = true;
  }
  return g;
}

struct PlannedPool final {
  uint32_t layout = 0;
  std::vector<uint32_t> blocks;
  bool streams = false;
  uint32_t slots = 0;
  uint64_t arenaBytes = 0;
};

ExpertStoreCapacityPlan capacityPlanOf(const Geometry &geometry, ops::MoeShape shape, uint32_t blockCount,
                                       uint64_t memoryBytes, uint64_t bufferCapBytes, bool allowTable = true) {
  if (!memoryBytes) throw std::invalid_argument("expert memory must be positive");
  if (!bufferCapBytes) throw std::invalid_argument("expert arena buffer cap must be positive");

  const bool isolateBlocks = model::expertBlockIsolationEnabled();
  const uint64_t minimum = minimumBytesOf(geometry, blockCount, shape);
  if (memoryBytes < minimum)
    throw std::invalid_argument("expert memory of " + std::to_string(memoryBytes >> 20) +
                                " MiB holds fewer slots than the smallest store (" + std::to_string(minimum >> 20) +
                                " MiB): a block's experts of each size and every expert of a size of one block, "
                                "beside the staging and tables");

  const FixedBytesBreakdown fixed = fixedBytesBreakdownOf(geometry, blockCount, shape);
  const uint64_t arenaBudget = memoryBytes > fixed.total() ? memoryBytes - fixed.total() : 0;
  const uint32_t requiredIsolatedSlots =
      model::isolatedRequiredSlots(shape.experts, shape.expertsPerToken, ExecutionLimits::targetVerifyRows);
  std::vector<uint32_t> parts(geometry.layouts.size(), 1);
  if (isolateBlocks)
    for (uint32_t layout = 0; layout < geometry.layouts.size(); ++layout) parts[layout] = geometry.blocks[layout];

  std::vector<PlannedPool> pools;
  double low = 0.0;
  for (;;) {
    pools.clear();
    for (uint32_t layout = 0; layout < geometry.layouts.size(); ++layout) {
      std::vector<uint32_t> members;
      for (uint32_t block = 0; block < blockCount; ++block)
        if (geometry.layoutOf[block] == layout) members.push_back(block);
      for (uint32_t part = 0; part < parts[layout]; ++part) {
        const size_t from = members.size() * part / parts[layout];
        const size_t to = members.size() * (part + 1) / parts[layout];
        pools.push_back({.layout = layout,
                         .blocks = std::vector<uint32_t>(members.begin() + static_cast<std::ptrdiff_t>(from),
                                                         members.begin() + static_cast<std::ptrdiff_t>(to)),
                         .streams = isolateBlocks ? true : geometry.streams(layout)});
      }
    }

    const std::vector<uint32_t> slotsByLayout = expertSlotsByLayout();
    if (allowTable && !slotsByLayout.empty()) {
      if (isolateBlocks)
        throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYOUT needs the shared per-layout pool");
      if (slotsByLayout.size() != pools.size())
        throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYOUT must name one slot count per layout");
      uint64_t bytes = 0;
      for (size_t i = 0; i < pools.size(); ++i) {
        PlannedPool &pool = pools[i];
        const uint64_t all = uint64_t{pool.blocks.size()} * shape.experts;
        const uint64_t minSlots = pool.streams
                                      ? (geometry.layouts.size() > 1 ? minimumStreamedSlots(shape, pool.blocks.size())
                                                                     : shape.experts)
                                      : all;
        if (slotsByLayout[i] < minSlots || slotsByLayout[i] > all)
          throw std::invalid_argument(
              "SPLASH_EXPERT_SLOTS_BY_LAYOUT slot count is outside its layout's range"
              " (layout " + std::to_string(i) + ", slots " + std::to_string(slotsByLayout[i]) +
              ", blocks " + std::to_string(pool.blocks.size()) + ", all " + std::to_string(all) +
              ", minimum " + std::to_string(minSlots) + ")");
        pool.slots = slotsByLayout[i];
        pool.arenaBytes = arenaBytes(geometry.layouts[pool.layout], pool.slots);
        if (pool.arenaBytes > bufferCapBytes)
          throw std::invalid_argument(
              "SPLASH_EXPERT_SLOTS_BY_LAYOUT needs more than the device's largest buffer");
        bytes += pool.arenaBytes;
      }
      if (bytes > arenaBudget)
        throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYOUT needs " + std::to_string(bytes) +
                                    " bytes but the arena budget holds " +
                                    std::to_string(arenaBudget));
      break;
    }

    const std::vector<uint32_t> slotsByLayer = expertSlotsByLayer();
    if (allowTable && !slotsByLayer.empty()) {
      if (!isolateBlocks)
        throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYER requires block isolation (SPLASH_EXPERT_ISOLATE_BLOCKS=1)");
      if (slotsByLayer.size() != blockCount)
        throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYER must name exactly " + std::to_string(blockCount) + " slot counts (one per layer)");
      uint64_t bytes = 0;
      const uint32_t minAllowedSlots = std::min<uint32_t>(shape.experts, shape.expertsPerToken * 4);
      for (PlannedPool &pool : pools) {
        if (pool.blocks.empty()) continue;
        const uint32_t block = pool.blocks[0];
        if (block >= slotsByLayer.size())
          throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYER block index out of range");
        const uint32_t slots = slotsByLayer[block];
        if (slots < minAllowedSlots || slots > shape.experts)
          throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYER slot count for layer " + std::to_string(block) +
                                      " is out of range (" + std::to_string(slots) + ", min " +
                                      std::to_string(minAllowedSlots) + ", max " + std::to_string(shape.experts) + ")");
        pool.slots = slots;
        pool.arenaBytes = arenaBytes(geometry.layouts[pool.layout], pool.slots);
        if (pool.arenaBytes > bufferCapBytes)
          throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYER layer " + std::to_string(block) + " needs more than the device's largest buffer");
        bytes += pool.arenaBytes;
      }
      if (bytes > arenaBudget)
        throw std::invalid_argument("SPLASH_EXPERT_SLOTS_BY_LAYER needs " + std::to_string(bytes) +
                                    " bytes but the arena budget holds " + std::to_string(arenaBudget));
      break;
    }

    const auto slotsAt = [&](const PlannedPool &pool, double share) {
      const uint64_t poolBlocks = pool.blocks.size();
      const uint64_t all = poolBlocks * shape.experts;
      if (!pool.streams) return all;
      const uint64_t minSlots = isolateBlocks
                                    ? uint64_t{requiredIsolatedSlots} * poolBlocks
                                    : (geometry.layouts.size() > 1 ? minimumStreamedSlots(shape, poolBlocks)
                                                                  : shape.experts);
      return std::clamp<uint64_t>(static_cast<uint64_t>(share * double(all)), minSlots, all);
    };
    const auto bytesAt = [&](double share) {
      uint64_t bytes = 0;
      for (const PlannedPool &pool : pools)
        bytes += arenaBytes(geometry.layouts[pool.layout], slotsAt(pool, share));
      return bytes;
    };

    if (bytesAt(0.0) > arenaBudget)
      throw std::invalid_argument("expert memory of " + std::to_string(memoryBytes >> 20) +
                                  " MiB holds fewer slots (" + std::to_string(bytesAt(0.0) >> 20) +
                                  " MiB) than a block's experts of each size and arena and every expert of a size "
                                  "of one block, beside the staging and tables (" +
                                  std::to_string(fixed.total() >> 20) + " MiB)");
    double high = 1.0;
    low = 0.0;
    if (bytesAt(high) <= arenaBudget) low = high;
    for (int step = 0; step < 64 && low < high; ++step) {
      const double middle = (low + high) / 2;
      (bytesAt(middle) <= arenaBudget ? low : high) = middle;
    }
    size_t over = 0;
    while (over < pools.size() && arenaBytes(geometry.layouts[pools[over].layout],
                                             slotsAt(pools[over], low)) <= bufferCapBytes)
      ++over;
    if (over == pools.size()) {
      for (PlannedPool &pool : pools) {
        pool.slots = static_cast<uint32_t>(slotsAt(pool, low));
        pool.arenaBytes = arenaBytes(geometry.layouts[pool.layout], pool.slots);
      }
      break;
    }
    if (pools[over].blocks.size() == 1)
      throw std::invalid_argument("a block's experts take more than the device's largest buffer");
    ++parts[pools[over].layout];
  }

  ExpertStoreCapacityPlan plan;
  plan.memoryBytes = memoryBytes;
  plan.bufferCapBytes = bufferCapBytes;
  plan.minimumBytes = minimum;
  plan.fixedBytes = fixed.total();
  plan.stagingBytes = fixed.staging;
  plan.slotTableBytes = fixed.slotTable;
  plan.otherFixedBytes = fixed.other;
  plan.arenaBudgetBytes = arenaBudget;
  plan.blockIsolation = isolateBlocks;
  plan.streamAllBlocks = geometry.streamAll;
  plan.pools.reserve(pools.size());
  for (uint32_t id = 0; id < pools.size(); ++id) {
    const PlannedPool &pool = pools[id];
    const ExpertLayout &layout = geometry.layouts[pool.layout];
    plan.arenaBytes += pool.arenaBytes;
    plan.pools.push_back({.id = id,
                          .layoutId = pool.layout,
                          .formats = {layout[0].format, layout[1].format, layout[2].format},
                          .blocks = pool.blocks,
                          .slots = pool.slots,
                          .streams = pool.streams,
                          .arenaBytes = pool.arenaBytes});
  }
  plan.unusedArenaBudgetBytes = arenaBudget - plan.arenaBytes;
  return plan;
}

} // namespace

bool packedExpertsAvailable() noexcept {
  return packedExpertIndex.load(std::memory_order_relaxed);
}

struct ExpertStore::Impl {
  // A run of the rows of projection z of consecutive experts in consecutive
  // places, from staging byte `at` on: read straight from `file` that stores
  // them, `bytes` of it from `offset` on (the rows widened to whole pages),
  // the first expert's rows `inPage` bytes in; or, without a file, built by
  // readRepackRows into `bytes` bytes.
  struct Run final {
    const WeightSource *file = nullptr;
    uint64_t at = 0, offset = 0, bytes = 0, inPage = 0;
  };
  // `count` consecutive experts of block `block` from `expert` on, in
  // consecutive places from `place` on, and each projection's run of them.
  struct Group final {
    uint32_t block = 0, expert = 0, count = 0, place = 0;
    std::array<Run, 3> runs;
  };
  // A read of bytes [from, to) of group `group`'s run of projection z.
  struct Piece final {
    uint32_t group = 0, z = 0;
    uint64_t from = 0, to = 0;
    // Packed expert file (SPLASH_EXPERT_PACKED): where the piece's bytes are.
    uint64_t fileAt = UINT64_MAX;
    // SPLASH_PACKED_MERGE: one read of expert k's three projections (z = 0,
    // [from, to) the bytes read in all, `gap` the padding after 0 and 1).
    bool merged = false;
    uint32_t k = 0;
    std::array<uint64_t, 2> gap{};
  };
  struct Reads final {
    std::vector<Group> groups;
    std::vector<Piece> pieces;
  };
  // The experts of one layout in one arena (of some of its blocks, when the
  // layout's would exceed the largest buffer): their slots, a streamed
  // size's recycled in its order (SlotRecycler).
  struct Size final {
    ExpertLayout layout;
    uint32_t blocks = 0;
    // Whether its layout is of several blocks (Geometry::streams).
    bool streams = false;
    uint32_t slots = 0;
    // Projection z's plane i from regions[z][i] of the arena on.
    std::array<std::array<uint64_t, 3>, 3> regions{};
    metal::MetalBuffer arena;
    // The repack of its staged rows into slots.
    MoeExpertLoadParams load{};
    uint32_t loadGroups = 0;
    // Which slot a load's missing expert takes.
    SlotRecycler recycling{0};
    std::vector<uint32_t> ownerBlock, ownerExpert; // kNoSlot when free
    std::vector<uint8_t> populated; // a slot's last repack completed on the GPU
  };
  struct Block final {
    uint32_t size = 0;
    gguf::StreamedExperts experts;
    std::vector<uint32_t> slot; // each expert's, kNoSlot when not resident
    // Its router and shared-expert gate (bind), which predict its routes.
    ops::QuantizedSegment router, scalarGate;
    // The weights bind() pointed at this block's arena, which grow() points at
    // the larger one; null until the block is bound.
    ops::BlockMoeWeights *bound = nullptr;
  };
  // A step's tiles (ops::MoeLoadPart): the grouping's descriptors and count.
  struct PartTiles final {
    metal::MetalBuffer descriptors, count;
    std::vector<ops::MoeBuffers::TraceRow> rowContexts;
    bool capturePrediction = false;
    // The step's exact routed experts per row, its input token ids (the token
    // table learns from them), its verify rows, and whether its deferred
    // interval carries the lookahead (SPLASH_LOOKAHEAD_PARTIAL).
    metal::MetalBuffer selected, tokens, verifyRows;
    bool lookahead = false;
    // spec ideas-25tps/52 T1: the step's pass item list and grids (ops::MoE::listedPassMode, 0: none).
    metal::MetalBuffer passList, passGrid;
    uint32_t passMode = 0;
  };
  // One immutable snapshot of the distinct routed experts for one addLoad()
  // call. The command's host-step closures retain it through GPU completion;
  // its owner keeps the recycler storage alive until the leases drain.
  struct RoutedJob final {
    struct SlotRef final {
      uint32_t block = 0, expert = 0, slot = 0;
      uint64_t generation = 0;
      bool claimed = false;
    };

    explicit RoutedJob(std::shared_ptr<Impl> owner) : owner(std::move(owner)) {}
    ~RoutedJob();

    std::shared_ptr<Impl> owner;
    std::vector<SlotRef> refs;
    std::vector<SlotRecycler::Lease> leases;
    uint64_t routeSerial = 0;
    bool routed = false;
    bool released = false;
    bool abandoned = false;
  };
  struct CandidateReservation final {
    uint32_t block = 0, expert = 0, slot = 0;
    uint64_t generation = 0;
    ExpertStoreStats::Use *use = nullptr;
    SlotRecycler::Lease lease;

    CandidateReservation(uint32_t block, uint32_t expert, uint32_t slot, uint64_t generation,
                         ExpertStoreStats::Use *use, SlotRecycler::Lease lease)
        : block(block), expert(expert), slot(slot), generation(generation), use(use), lease(std::move(lease)) {}
  };

  Impl(metal::MetalBackend &backend, ops::MoeShape shape, Geometry geometry, std::shared_ptr<SsdReaders> readers,
       ExpertCachePolicy replacementPolicy, ExpertReadAheadPolicy readAheadPolicy,
       ops::MoeStreamExecution executionMode, bool collectServiceTiming, bool decodeHostStepGpuAwake)
      : backend(backend), shape(shape), geometry(std::move(geometry)), readers(std::move(readers)),
        replacementPolicy(replacementPolicy), readAheadPolicy(readAheadPolicy), executionMode(executionMode),
        collectServiceTiming(collectServiceTiming), decodeHostStepGpuAwake(decodeHostStepGpuAwake),
        tracePredictions(ops::MoE::predictionTraceEnabled()),
        slotTrace(ExpertSlotTrace::fromEnvironment()) {
    validateExpertReadAheadPolicy(readAheadPolicy);
    ahead.groupByExpert.assign(shape.experts, -1);
    candidateResidentScratch.assign(shape.experts, 0);
    candidateInFlightScratch.assign(shape.experts, 0);
    candidateExpertBytesScratch.assign(shape.experts, 0);
    candidateSelectedScratch.reserve(shape.experts);
  }
  // The readers of a read-ahead read into this store's memory: they end the
  // pieces they took before it goes.
  ~Impl() {
    lookaheadReport(true);
    if (ahead.batch) readers->stop(*ahead.batch);
  }

  struct SubsetPlan;
  // Round `round` of the `rounds` of block `block`'s load (addLoad) of `rows`
  // rows in the tiles of `parts`; `predicted` when the step predicted the
  // next block's routes (predictionRoutes and predictionWeights), from the
  // rows `verifyRows` names when the step routes its verify rows alone
  // (ops::MoeBuffers::verifyRows).
  void load(uint32_t block, ops::MoePhase phase, uint32_t rows, bool predicted, std::span<const PartTiles> parts,
            const std::shared_ptr<RoutedJob> &job, uint32_t round, uint32_t rounds,
            const metal::MetalBuffer &verifyRows, SubsetPlan *subset = nullptr, uint32_t subsetIndex = 0);
  // spec ideas-25tps/49 (expert-major prefill): the routed experts of one
  // block's prefill command run in subsets, each its own load (RoutedJob): the
  // block's resident experts first (no read), then its missing experts in
  // expert order, at most `capacity` of them a subset, so that no more slots
  // than one subset's are claimed at once and each expert is read at most once
  // a command. Planned at subset 0's host step, from the grouping's tiles.
  struct SubsetPlan final {
    uint32_t capacity = 0;  // missing experts a subset loads
    uint32_t maximum = 0;   // subsets the graph encodes
    uint32_t residentSubsets = 0;
    bool planned = false;
    bool longChunk = false;
    std::vector<std::vector<uint32_t>> experts;  // per subset, ascending
    std::vector<uint16_t> subsetOf;              // per expert; kNoSubset when not routed
    std::vector<std::vector<MoeTileDescriptor>> tiles;  // per part, the subset's tiles
  };
  static constexpr uint16_t kNoSubset = 0xFFFF;
  void planSubsets(SubsetPlan &plan, uint32_t index, std::span<const std::span<const MoeTileDescriptor>> full);
  void subsetTiles(SubsetPlan &plan, uint32_t subset, uint32_t index, std::span<const PartTiles> parts);
  void subsetFinish(SubsetPlan &plan, uint32_t subset, uint32_t index, std::span<const PartTiles> parts,
                    ExpertStoreStats::Use &use);
  void route(uint32_t block, std::span<const std::span<const MoeTileDescriptor>> parts, ops::MoePhase phase,
             uint32_t rows, uint64_t request, uint64_t cycle, ExpertStoreStats::Use &use, RoutedJob &job);
  void validateJob(const RoutedJob &job) const;
  void completeStaged();
  struct SourceAvailability final {
    bool predicted = false;
    bool ready = false;
  };
  [[nodiscard]] SourceAvailability sourceAvailability(uint32_t block, uint32_t expert) const;
  void releaseJob(RoutedJob &job);
  void prepareCandidatePrefetch(uint32_t block) noexcept;
  void publishCandidatePrefetch(uint32_t block) noexcept;
  void releaseCandidateReservations(uint32_t block, bool discardUnpublished = false) noexcept;
  void discardAbandonedClaims(RoutedJob &job);
  void abandonFailed(RoutedJob &job);
  void drainJob(RoutedJob &job) noexcept;
  // Whether a load of `rows` rows of `phase` is a long prefill chunk's,
  // which routes nearly every expert of its block.
  [[nodiscard]] bool longChunk(ops::MoePhase phase, uint32_t rows) const noexcept {
    return phase == ops::MoePhase::Prefill &&
           uint64_t{rows} * shape.expertsPerToken >= kLongChunkRoutes * shape.experts;
  }
  // The experts a load of `rows` rows may route.
  [[nodiscard]] uint64_t routable(uint32_t rows) const noexcept {
    return std::min<uint64_t>(shape.experts, uint64_t{rows} * shape.expertsPerToken);
  }
  // The places a round of a load of `phase` that may route `routable`
  // experts stages: every place for a decode step's that they hold, else
  // half of them.
  [[nodiscard]] uint32_t roundPlaces(ops::MoePhase phase, uint64_t routable) const noexcept {
    return phase == ops::MoePhase::Decode && routable <= places.count ? places.count : places.count / 2;
  }
  [[nodiscard]] bool streams(uint32_t block) const noexcept { return sizes[blocks[block].size].streams; }
  [[nodiscard]] std::vector<SsdReaders::ScheduledTask>
  scheduledTasks(const Reads &reads, SsdReaders::Priority priority) const;
  // Adds to `reads` a group of the experts from `expert` on at the places
  // from `place` on of `staged`, `count` of them, read in pieces of at most
  // pieceBytes (whole pages, or whole rows for a built run), and returns it.
  const Group &addGroup(Reads &reads, uint32_t block, uint32_t expert, uint32_t count, uint32_t place,
                        const Places &staged, uint64_t pieceBytes, bool speculative = false) const;
  // Where expert k of `group` starts in the staging, its projection z.
  [[nodiscard]] uint64_t expertAt(const Group &group, uint32_t k, uint32_t z) const noexcept {
    const Run &run = group.runs[z];
    return run.at + run.inPage + k * sizes[blocks[group.block].size].layout[z].nativeBytes();
  }
  void readPiece(const Group &group, const Piece &piece, bool speculative) const;
  void stage(uint32_t block, uint32_t capacity, ExpertStoreStats::Use &use);
  std::span<const uint32_t> predictedExperts(uint32_t rows, const metal::MetalBuffer &verifyRows);
  // SPLASH_EXPERT_TOKEN_TABLE: at a covered block's load, scores what the
  // table predicts from the cycle's live rows against what they routed, then
  // learns the routes (tokenTableObserve).
  void tokenTableObserve(uint32_t block, uint32_t rows, std::span<const PartTiles> parts,
                         const metal::MetalBuffer &verifyRows);
  // Puts first into `experts` (up to `limit`) the not-yet-resident experts the
  // table predicts for covered `block` from this cycle's live-row tokens.
  void tokenTableSeed(uint32_t block, size_t limit, std::vector<uint32_t> &experts);
  // The cycle's first host step: reads block 0's table experts early.
  void tokenCycleStart(const metal::MetalBuffer &tokens, const metal::MetalBuffer &verifyRows, uint32_t rows);
  void planAhead(uint32_t block, std::span<const uint32_t> experts, ExpertStoreStats::Use &use,
                 bool speculative = false, bool candidateAdmission = false,
                 std::span<const uint32_t> deep = {}, std::span<const uint32_t> blocks = {});
  [[nodiscard]] size_t aheadKey(uint32_t blk, uint32_t exp) const noexcept {
    return size_t{blk} * shape.experts + exp;
  }
  [[nodiscard]] bool planCandidateAdmissions(uint32_t demandBlock, ExpertStoreStats::Use &use);
  [[nodiscard]] bool planColdScoreAdmissions(uint32_t demandBlock, uint32_t rows,
                                            const metal::MetalBuffer &verifyRows, ExpertStoreStats::Use &use);
  void startAhead();
  void startAheadLocked();
  // SPLASH_EXPERT_EARLY_AHEAD=1: start the next block's predicted reads while
  // this block's demand reads run (stage), two blocks' reads in flight.
  struct EarlyAhead final {
    bool want = false;
    uint32_t rows = 0, nextBlock = 0;
    metal::MetalBuffer verifyRows;
  } early;
  bool earlyStarted = false;
  // The host step after a long chunk's load: block `block`'s experts that
  // are not resident read ahead into the whole staging.
  void readBlockAhead(uint32_t block, ops::MoePhase phase);
  void countAhead(size_t group, size_t from, size_t to, bool consumed);
  void retireAhead();
  void evict(Size &size, uint32_t slot);
  void abandon();
  void fill();
  void publish();

  metal::MetalBackend &backend;
  const ops::MoeShape shape;
  const Geometry geometry;
  const std::shared_ptr<SsdReaders> readers;
  const ExpertCachePolicy replacementPolicy;
  // SPLASH_EXPERT_LRFU_HALF_LIFE (read, and rejected if invalid, only under lrfu).
  const double lrfuHalfLife =
      replacementPolicy == ExpertCachePolicy::Lrfu ? expertLrfuHalfLifeFromEnvironment() : kDefaultLrfuHalfLife;
  const ExpertReadAheadPolicy readAheadPolicy;
  const ops::MoeStreamExecution executionMode;
  const bool collectServiceTiming;
  const bool decodeHostStepGpuAwake;
  const bool tracePredictions;
  const std::shared_ptr<ExpertSlotTrace> slotTrace;
  std::shared_ptr<ExpertPredictor> predictor;
  bool predictorAdmissionEnabled = false;
  bool candidateAdmissionEnabled = true;
  bool isolateBlocks = false;
  // DIAGNOSTIC clairvoyant mode (ExpertOracle.hpp); null unless
  // SPLASH_EXPERT_ORACLE_ROUTES names a routes.jsonl.
  std::unique_ptr<ExpertOracle> oracle;
  bool oraclePrefetch = false, oraclePrefetchAll = false, oracleEvict = false;
  // The non-resident experts of `block`'s upcoming oracle route (at most
  // `limit` unless oraclePrefetchAll), or none when the oracle is off for
  // prefetch or exhausted for that block (the caller then keeps its own).
  [[nodiscard]] bool oracleNextRoute(uint32_t block, size_t limit, std::vector<uint32_t> &out) const {
    if (!oracle || !oraclePrefetch) return false;
    const std::span<const uint32_t> upcoming = oracle->upcoming(block);
    if (upcoming.empty()) return false;
    out.clear();
    for (const uint32_t expert : upcoming) {
      if (blocks[block].slot[expert] != kNoSlot) continue;
      out.push_back(expert);
      if (!oraclePrefetchAll && out.size() >= limit) break;
    }
    return true;
  }
  void armOracleEviction(SlotRecycler &recycler) const {
    if (oracle && oracleEvict) recycler.setNextUse(&ExpertOracle::nextUseOfKey, oracle.get());
  }
  uint32_t predictorAdmissionExperts = 0;
  uint64_t predictorAdmissionBytes = 0;
  // What holds the sources open, and their checks (StreamedBlocks).
  std::shared_ptr<const void> files;
  std::vector<std::function<void()>> checks;
  std::vector<Size> sizes;
  std::vector<Block> blocks;
  // The packed expert file (SPLASH_EXPERT_PACKED or the model's sibling
  // splash-iq3-packed), resolved before the first read.
  std::unique_ptr<PackedExperts> packed;
  void resolvePacked(const StreamedBlocks &streamed) {
    const char *value = std::getenv("SPLASH_EXPERT_PACKED");
    std::string prefix;
    if (value) {
      const std::string_view selected(value);
      if (!selected.empty() && selected != "0" && selected != "off") prefix = value;
    } else if (!streamed.blocks.empty()) {
      // The first GGUF's <model>/target/file names the model directory.
      std::string model;
      for (const gguf::StreamedExperts &block : streamed.blocks) {
        for (const gguf::Repack &projection : block.projections)
          if (const auto stored = storedRepackRows(projection, 0, 1)) {
            model = stored->file->path().parent_path().parent_path().string();
            break;
          }
        if (!model.empty()) break;
      }
      prefix = defaultPackedPrefix(model);
    }
    if (!prefix.empty()) packed.reset(openPackedExperts(prefix));
    packedExpertIndex.store(packed != nullptr, std::memory_order_relaxed);
  }
  // The staging's places, and which of them the round being staged holds.
  Places places;
  std::vector<uint8_t> taken;
  // Slot tables (blocks x experts), the staging, a round's jobs' slots and
  // their projections' sources (MoE::addExpertLoad's), and its grid
  // (MTLDispatchThreadgroupsIndirectArguments), all Shared.
  metal::MetalBuffer tables, staging, jobs, sources, grid;
  // A decode step's prediction of the next block's routes (addLoad): its
  // router's fp32 scores of this block's input, then each row's experts and
  // routing weights as the routing selects them (ops::MoE::addRoutes), for
  // up to a cycle's rows; each expert's summed weight over the rows (negative
  // when none) orders the experts it names (predictedExperts).
  metal::MetalBuffer predictionScores, predictionRoutes, predictionWeights;
  // SPLASH_LOOKAHEAD_PARTIAL: depth d's prediction for block b lives in slot
  // b % (MOE_MAXIMUM_LOOKAHEAD_DEPTH + 1), written by producer b-d. No other
  // block writes that slot while b's prediction is live, so depths 1..N can
  // each be read later (the next block's prefetch merges them).
  static constexpr uint32_t kLookaheadSlots = MOE_MAXIMUM_LOOKAHEAD_DEPTH + 1;
  struct LookaheadSet final {
    metal::MetalBuffer scores, routes, weights;
  };
  LookaheadSet lookaheadSets[MOE_MAXIMUM_LOOKAHEAD_DEPTH][kLookaheadSlots];
  // A score of a prediction against the exact routes: sums of the true
  // positives, predictions and actual members over rows (per row, all
  // experts and the experts not resident) and over the step (the not-resident
  // experts a read-ahead of at most the prefetch limit would name).
  struct LookaheadScore final {
    uint64_t rowTp = 0, rowPred = 0, rowAct = 0, missTp = 0, missPred = 0, missAct = 0;
    uint64_t unionTp = 0, unionPred = 0, unionAct = 0, steps = 0;
  };
  // Depth d at [d-1], and today's prediction (the next block's router over
  // this block's input), in total and per block.
  LookaheadScore lookaheadScore[MOE_MAXIMUM_LOOKAHEAD_DEPTH];
  std::vector<LookaheadScore> lookaheadLayer[MOE_MAXIMUM_LOOKAHEAD_DEPTH];
  LookaheadScore lookaheadBaseline;
  std::vector<LookaheadScore> lookaheadBaselineLayer;
  uint32_t lookaheadFor = kNoSlot, lookaheadRows = 0;
  std::vector<uint32_t> baselineRoutes;
  std::vector<float> baselineWeights;
  uint64_t lookaheadReported = 0;
  bool lookaheadLog = false;
  std::span<const uint32_t> rankedExperts(const uint32_t *selected, const float *weights, uint32_t rows,
                                          const metal::MetalBuffer &verifyRows);
  void lookaheadCompare(uint32_t block, uint32_t rows, const PartTiles &part);
  // The experts depth `depth` names for `block`, ranked, once the GPU wrote
  // them; today's router prediction when depth 1 did not arrive in time and
  // `fallback`. Empty when a deeper set is not ready.
  std::span<const uint32_t> lookaheadRanked(uint32_t depth, uint32_t block, uint32_t rows,
                                            const metal::MetalBuffer &verifyRows, bool fallback);
  // Appends the depth 1..N experts for `block` to `experts`, depth 1 first
  // and deeper ones only up to SPLASH_LOOKAHEAD_DEEP_LIMIT; those it appended
  // from depth >= 2 go to `deep` too.
  void appendLookahead(uint32_t block, uint32_t rows, const metal::MetalBuffer &verifyRows,
                       std::vector<uint32_t> &experts, std::vector<uint32_t> &deep);
  bool lookaheadActive = false;
  uint32_t lookaheadDepthActive = 0;
  uint64_t lookaheadUsed = 0, lookaheadLate = 0, lookaheadWaitNs = 0;
  uint64_t lookaheadUsedDepth[MOE_MAXIMUM_LOOKAHEAD_DEPTH]{};
  uint64_t lookaheadLateDepth[MOE_MAXIMUM_LOOKAHEAD_DEPTH]{};
  void lookaheadReport(bool final);
  std::vector<float> predictionSum;
  std::vector<uint32_t> everyExpert, predictionOrder;
  std::vector<std::vector<uint32_t>> predictionCandidates;
  std::vector<uint8_t> predictionRowActive;
  // Frozen `cold-score-v1` call-level admission, disabled by default: the exact
  // eight-row maximum feature for the next demand block, masked by the
  // pre-route resident, in-flight and prior-plan state.
  std::shared_ptr<ColdScorePredictor> coldScore;
  bool coldScoreAdmissionEnabled = false;
  uint32_t coldScoreExperts = 0;
  uint64_t coldScoreBytes = 0;
  bool coldScorePending = false;
  uint32_t coldScoreProducerBlock = kNoSlot;
  std::vector<float> coldScoreScores;
  std::vector<uint8_t> coldScoreEligible, coldScoreResident, coldScoreInFlight, coldScorePlan;
  std::vector<uint32_t> coldScoreMerged;
  std::vector<std::vector<uint32_t>> coldScoreRows;
  // Reused by planCandidateAdmissions(), which runs once per routed block.
  // Keeping these masks and byte weights here avoids per-block vector
  // allocation; inactive predictor rows are compacted in place.
  std::vector<uint8_t> candidateResidentScratch, candidateInFlightScratch;
  std::vector<uint64_t> candidateExpertBytesScratch;
  std::vector<uint32_t> candidateSelectedScratch;
  std::vector<std::vector<uint32_t>> recentRouted;
  // SPLASH_EXPERT_TOKEN_TABLE (default off): the first `tokenTableLayers`
  // blocks' token -> experts table, allocated once, and scratch for scoring it.
  std::unique_ptr<TokenExpertTable> tokenTable;
  uint32_t tokenTableLayers = 0;
  std::vector<uint8_t> tokenRouted, tokenMark;
  std::vector<uint32_t> tokenPredicted;
  // This cycle's live rows' tokens (set at block 0's load) and, per covered
  // block, the experts the table had read early for it, scored at its load.
  std::vector<uint32_t> tokenRows;
  std::vector<std::vector<uint32_t>> tokenIssued;
  size_t tokenTableLimit = 0;
  // A read-ahead (startAhead) of block `block`'s experts, one a group, on the
  // readers (`batch`), until the next round halts it (stage takes what it
  // read) and the next read-ahead retires it (retireAhead); its use counts
  // each group once (`counted`). And the read-ahead a step plans
  // (planAhead), which its `then` starts: block `block`'s experts, most
  // likely first, counted in `use`.
  struct Ahead final {
    uint32_t block = kNoSlot;
    bool speculative = false, candidateAdmission = false;
    Reads reads;
    std::vector<int32_t> groupByExpert;
    std::vector<std::pair<size_t, size_t>> pieceRanges;
    std::shared_ptr<SsdReaders::Batch> batch;
    ExpertStoreStats::Use *use = nullptr;
    std::vector<uint8_t> counted;
    // Parallel to `reads.groups`: the group is a depth >= 2 read in flight.
    std::vector<uint8_t> deep;
  } ahead;
  // SPLASH_PREFILL_CARRY_AHEAD: groups of block `block` an earlier read-ahead read whole into their places, not yet
  // staged; `active` while the loads are a long expert-major command's subsets, `stagedPlaces` the places the last
  // stage staged into (the GPU repacks them after its host step).
  struct Carried final {
    uint32_t block = kNoSlot;
    bool active = false;
    std::vector<Group> groups;
    // Each group's bytes, counted useful when it was carried; a group dropped unstaged moves them to unused.
    std::vector<uint64_t> bytes;
    ExpertStoreStats::Use *use = nullptr;
    std::vector<uint32_t> stagedPlaces;
    void drop(size_t at) {
      if (use) {
        use->usefulPrefetchBytes -= bytes[at];
        use->unusedPrefetchBytes += bytes[at];
      }
      groups.erase(groups.begin() + static_cast<std::ptrdiff_t>(at));
      bytes.erase(bytes.begin() + static_cast<std::ptrdiff_t>(at));
    }
    void clear() {
      while (!groups.empty()) drop(groups.size() - 1);
      block = kNoSlot;
    }
  } carried;
  struct Plan final {
    uint32_t block = kNoSlot;
    bool speculative = false, candidateAdmission = false;
    // Places the read-ahead leaves free for the next stage's own reads (SPLASH_PREFILL_DEEP_AHEAD).
    uint32_t reserve = 0;
    std::vector<uint32_t> experts;
    std::vector<uint32_t> blocks;
    // Parallel to `experts`: the entry came from depth >= 2's prediction.
    std::vector<uint8_t> deep;
    ExpertStoreStats::Use *use = nullptr;
  } plan;
  // Depth >= 2 expert reads issued and not yet counted (completed or
  // cancelled), capped by SPLASH_LOOKAHEAD_DEEP_INFLIGHT.
  uint32_t deepInFlight = 0;
  std::vector<CandidateReservation> candidateReservations;
  uint64_t arenaTotal = 0;
  // The budget the arenas were built with (ExpertStoreOptions::memoryBytes),
  // which grow() raises, and the largest arena buffer its capacity plans clamp
  // to.
  uint64_t capacityBytes = 0;
  uint64_t loadCapacityBytes = 0;
  // Per step of an expert-major command, the list of the tiles a subset's gather launches and its grid (the subset's
  // host step writes them, its gather reads them), allocated on first use.
  std::vector<metal::MetalBuffer> gatherLists, gatherGrids;
  // spec ideas-25tps/52 T1: per step, the subset passes' item lists and their grids (PartTiles::passMode).
  std::vector<metal::MetalBuffer> passLists, passGrids;
  // The slot counts of the pools before lendSlots, empty when none is lent.
  std::vector<uint32_t> lentFrom;
  // The staging's places before lendSlots grew it (spec ideas-25tps/52), 0 when it was not grown.
  uint32_t stagingLentFrom = 0;
  // Replaces the staging with one of `count` places (nothing reads or repacks from it: the store is quiesced).
  void resizeStaging(uint32_t count, const metal::AllocationAdmission &admit) {
    quiesce();
    const Places next(geometry.nativeBytes, count);
    backend.releaseMemory(staging);
    metal::MetalBuffer buffer;
    const metal::AllocationResult admitted = admit(next.bytes(), [&] {
      buffer = backend.allocateBuffer(next.bytes(), metal::BufferStorage::Shared, "experts/staging");
    });
    if (!admitted) {
      backend.restoreMemory(staging);
      throw metal::MetalAllocationError(std::string("unable to resize the expert staging: ") +
                                            metal::allocationFailureName(admitted.failure),
                                        admitted.failure);
    }
    staging = std::move(buffer);
    places = next;
    taken.assign(places.count, 0);
    counters.stagingBytes = staging.sizeBytes();
  }
  // The fewest slots of a streaming pool as constructed (loadMinimumSlots()).
  uint64_t loadMinimumSlots = 0;
  uint64_t bufferCapBytes = 0;
  // Points the block's bound weights at its arena's current slots, its slot
  // table and its load; the same views bind() gives them.
  void bindBlock(uint32_t block, ExpertStore &store);
  // Ends every user of the slots (job claims, candidate reservations,
  // read-ahead, unfinished loads) and keeps what is resident.
  void quiesce();

  // A load and release() or restore(), which never overlap (no command is in
  // flight while the store releases or restores its memory), hand the state
  // below between their threads under `mutex`. stats() reads `published`, a
  // copy of the counters each of them leaves under statsMutex, and released()
  // the engine thread's own flag: neither waits for a load's reads.
  mutable std::mutex mutex;
  uint64_t serial = 0;
  // The routed experts of block pendingBlock's load that were not resident
  // and are not staged yet (`waiting`), in expert order, with the slots they
  // claimed, and those the round being staged stages: their slots hold no
  // expert until its repack ran.
  std::vector<std::pair<uint32_t, uint32_t>> pending, staged;
  std::vector<uint8_t> waiting;
  uint32_t pendingBlock = kNoSlot;
  std::weak_ptr<RoutedJob> activeJob;
  // A round's reads.
  Reads now;
  // The tiles of the load being routed, one span per step it serves.
  std::vector<std::span<const MoeTileDescriptor>> partTiles;
  // The load that last routed each expert of the block being loaded.
  std::vector<uint64_t> routedIn;
  std::string failure;
  ExpertStoreStats counters;
  mutable std::mutex statsMutex;
  ExpertStoreStats published;
  bool released = false;
  // Per ops::MoePhase, the round trips of the loads' host steps, which their
  // commands' completions add from Metal's thread.
  struct StepTimes final {
    LatencyHistogram pickup, work, resume;
  };
  std::array<StepTimes, 2> stepTimes;
};

ExpertStore::Impl::RoutedJob::~RoutedJob() {
  if (owner && (!released || abandoned)) owner->drainJob(*this);
}

// The expert in a slot, if any, is no longer resident.
void ExpertStore::Impl::evict(Size &size, uint32_t slot) {
  const uint32_t owner = size.ownerBlock[slot];
  if (owner == kNoSlot) {
    size.populated[slot] = 0;
    return;
  }
  const uint32_t expert = size.ownerExpert[slot];
  blocks[owner].slot[expert] = kNoSlot;
  // A table entry of no resident expert names slot 0, which is inside the
  // arena: the kernels read only routed experts' entries, which a load set,
  // so it is never used.
  static_cast<uint32_t *>(tables.contents())[uint64_t{owner} * shape.experts + expert] = 0;
  size.ownerBlock[slot] = size.ownerExpert[slot] = kNoSlot;
  size.populated[slot] = 0;
  --counters.resident;
}

// The previous host callback follows the GPU repack of its staged slots.
// Publish population only at this point, after the producer is known complete.
void ExpertStore::Impl::completeStaged() {
  if (staged.empty()) return;
  if (pendingBlock == kNoSlot) throw std::runtime_error("staged experts have no owning block");
  Block &block = blocks[pendingBlock];
  Size &size = sizes[block.size];
  for (const auto &[expert, slot] : staged) {
    if (expert >= block.slot.size() || slot >= size.slots || block.slot[expert] != slot ||
        size.ownerBlock[slot] != pendingBlock || size.ownerExpert[slot] != expert || waiting[expert] ||
        size.populated[slot]) {
      const std::string details = "expert=" + std::to_string(expert) + " slot=" + std::to_string(slot) +
                                  " block=" + std::to_string(pendingBlock) +
                                  " block_slot=" +
                                  (expert < block.slot.size() ? std::to_string(block.slot[expert]) : "out-of-range") +
                                  " owner_block=" +
                                  (slot < size.ownerBlock.size() ? std::to_string(size.ownerBlock[slot]) :
                                                                  "out-of-range") +
                                  " owner_expert=" +
                                  (slot < size.ownerExpert.size() ? std::to_string(size.ownerExpert[slot]) :
                                                                   "out-of-range") +
                                  " waiting=" +
                                  (expert < waiting.size() ? std::to_string(waiting[expert]) : "out-of-range") +
                                  " populated=" +
                                  (slot < size.populated.size() ? std::to_string(size.populated[slot]) :
                                                                 "out-of-range");
      throw std::runtime_error("a staged expert lost its slot before its repack completed: " + details);
    }
    size.populated[slot] = 1;
    if (slotTrace) {
      std::ostringstream fields;
      fields << "\"kind\":\"slot_published\",\"block\":" << pendingBlock << ",\"pool\":"
             << block.size << ",\"expert\":" << expert << ",\"slot\":" << slot << ",\"generation\":"
             << size.recycling.generationAt(slot);
      slotTrace->event(fields.str());
    }
  }
}

// Check the still-owned read-ahead staging before a miss claims a new slot.
// An untaken, incomplete or failed group is never source-ready.
ExpertStore::Impl::SourceAvailability ExpertStore::Impl::sourceAvailability(uint32_t index,
                                                                            uint32_t expert) const {
  SourceAvailability availability;
  const size_t key = aheadKey(index, expert);
  if (ahead.block != index || !ahead.batch || key >= ahead.groupByExpert.size()) return availability;
  const int32_t groupAt = ahead.groupByExpert[key];
  if (groupAt < 0 || static_cast<size_t>(groupAt) >= ahead.reads.groups.size()) return availability;
  const size_t groupIndex = static_cast<size_t>(groupAt);
  if (groupIndex >= ahead.pieceRanges.size()) return availability;
  const Group &group = ahead.reads.groups[groupIndex];
  if (expert < group.expert || expert >= group.expert + group.count) return availability;
  availability.predicted = ahead.speculative;
  const auto [from, to] = ahead.pieceRanges[groupIndex];
  availability.ready = from < to && ahead.batch->allSucceeded(from, to);
  return availability;
}

// Routes block `index`'s load: the experts its tiles name, each once; those
// resident keep their slots, and the others claim one each, in expert order
// (stage reads consecutive experts together).
void ExpertStore::Impl::route(uint32_t index, std::span<const std::span<const MoeTileDescriptor>> parts,
                              ops::MoePhase phase, uint32_t rows, uint64_t request, uint64_t cycle,
                              ExpertStoreStats::Use &use, RoutedJob &job) {
  if (job.routed || job.owner.get() != this || !job.refs.empty() || !job.leases.empty())
    throw std::logic_error("an expert route job was reused or belongs to another store");
  if (isolateBlocks && phase == ops::MoePhase::Decode &&
      rows > model::maximumDecodeRowsForExpertPolicy(
                 model::kIsolatedMaximumBatchWidth,
                 ExecutionLimits::targetVerifyRows)) {
    throw std::invalid_argument("decode rows exceed isolated expert store capacity");
  }
  for (uint32_t stale = 0; stale < blocks.size(); ++stale)
    if (stale != index) releaseCandidateReservations(stale, true);
  Block &block = blocks[index];
  Size &size = sizes[block.size];
  const bool chunk = longChunk(phase, rows);
  ++serial;
  job.routeSerial = serial;
  if (slotTrace) {
    std::ostringstream fields;
    fields << "\"kind\":\"route_begin\",\"route\":" << serial << ",\"block\":" << index
           << ",\"pool\":" << block.size << ",\"phase\":\""
           << (phase == ops::MoePhase::Decode ? "decode" : "prefill") << "\",\"rows\":" << rows
           << ",\"request\":" << request << ",\"cycle\":" << cycle;
    slotTrace->event(fields.str());
  }
  pendingBlock = index;
  std::vector<uint32_t> oracleLive;
  const bool oracleObserve = oracle && phase == ops::MoePhase::Decode;
  for (std::span<const MoeTileDescriptor> tiles : parts)
    for (const MoeTileDescriptor &tile : tiles) {
      // Past the routed experts' tiles come the shared expert's (id experts).
      const uint32_t expert = tile.expert;
      if (expert >= shape.experts || routedIn[expert] == serial) continue;
      routedIn[expert] = serial;
      if (oracleObserve) oracleLive.push_back(expert);
      if (index < recentRouted.size()) {
        std::vector<uint32_t> &recent = recentRouted[index];
        if (std::find(recent.begin(), recent.end(), expert) == recent.end()) {
          if (recent.size() >= 32) recent.erase(recent.begin());
          recent.push_back(expert);
        }
      }
      ++use.routed;
      const bool wasResident = block.slot[expert] != kNoSlot;
      if ((tile.resident != 0) != wasResident)
        throw std::runtime_error("a routed expert tile's residency snapshot differs from the cache");
      if (const uint32_t slot = block.slot[expert]; wasResident) {
        if (slot >= size.slots)
          throw std::runtime_error("a routed resident expert names an out-of-range slot");
        if (size.ownerBlock[slot] != index || size.ownerExpert[slot] != expert)
          throw std::runtime_error("a resident expert's slot owner does not match its route");
        const uint32_t encodedSlot =
            static_cast<const uint32_t *>(tables.contents())[uint64_t{index} * shape.experts + expert];
        if ((encodedSlot & kResidentBit) == 0 || (encodedSlot & ~kResidentBit) != slot)
          throw std::runtime_error("a resident expert's GPU slot table lost its residency bit");
        if (!size.populated[slot])
          throw std::runtime_error("a routed resident expert's packed weights are not complete");
        size.recycling.touch(slot, serial, chunk, phase == ops::MoePhase::Decode);
        job.leases.push_back(size.recycling.acquireLease(slot));
        job.refs.push_back({index, expert, slot, job.leases.back().generation(), false});
        if (slotTrace) {
          std::ostringstream fields;
          fields << "\"kind\":\"lease_acquire\",\"route\":" << serial << ",\"block\":" << index
                 << ",\"pool\":" << block.size << ",\"expert\":" << expert << ",\"slot\":" << slot
                 << ",\"generation\":" << job.leases.back().generation() << ",\"request\":" << request
                 << ",\"cycle\":" << cycle;
          slotTrace->event(fields.str());
        }
        if (slotTrace)
          slotTrace->event(slotEvent("route_hit", serial, index, block.size, expert, slot,
                                    job.leases.back().generation(), request, cycle));
        ++use.residentHits;
        ++use.computeReadyHits;
        continue;
      }
      const SourceAvailability source = sourceAvailability(index, expert);
      if (source.ready)
        ++use.sourceReadyHits;
      else if (source.predicted)
        ++use.correctButLatePredictions;
      if (slotTrace) {
        std::ostringstream fields;
        fields << "\"kind\":\"route_miss_source\",\"route\":" << serial << ",\"block\":" << index
               << ",\"pool\":" << block.size << ",\"expert\":" << expert << ",\"request\":" << request
               << ",\"cycle\":" << cycle << ",\"predicted\":"
               << (source.predicted ? "true" : "false") << ",\"source_ready\":"
               << (source.ready ? "true" : "false");
        slotTrace->event(fields.str());
      }
      pending.push_back({expert, kNoSlot});
    }
  if (oracleObserve) {
    const std::string first = oracle->observe(index, std::move(oracleLive));
    if (!first.empty()) std::fprintf(stderr, "[expert-oracle] %s\n", first.c_str());
  }
  // Candidate slots stay leased until this exact router result has acquired
  // its own leases for every candidate hit. Unused candidates then become
  // normal evictable residents before the native sorted miss claims.
  releaseCandidateReservations(index);
  // Consecutive experts read together (stage).
  std::ranges::sort(pending);
  uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
  for (auto &[expert, slot] : pending) {
    slot = size.recycling.claim(uint64_t{index} << 32 | expert, serial, chunk, phase == ops::MoePhase::Decode);
    const uint32_t oldOwner = size.ownerBlock[slot], oldExpert = size.ownerExpert[slot];
    const uint64_t generation = size.recycling.generationAt(slot);
    if (slotTrace) {
      std::ostringstream fields;
      fields << "\"kind\":\"slot_claim\",\"route\":" << serial << ",\"block\":" << index
             << ",\"pool\":" << block.size << ",\"expert\":" << expert << ",\"slot\":" << slot
             << ",\"generation\":" << generation << ",\"evicted_block\":" << oldOwner
             << ",\"evicted_expert\":" << oldExpert << ",\"request\":" << request << ",\"cycle\":"
             << cycle;
      slotTrace->event(fields.str());
    }
    evict(size, slot);
    size.ownerBlock[slot] = index;
    size.ownerExpert[slot] = expert;
    size.populated[slot] = 0;
    block.slot[expert] = slot;
    if (slot >= kResidentBit) throw std::runtime_error("an expert slot exceeds the slot-table encoding");
    table[expert] = slot | kResidentBit;
    waiting[expert] = 1;
    ++counters.resident;
    job.leases.push_back(size.recycling.acquireLease(slot));
    job.refs.push_back({index, expert, slot, job.leases.back().generation(), true});
    if (slotTrace) {
      std::ostringstream fields;
      fields << "\"kind\":\"lease_acquire\",\"route\":" << serial << ",\"block\":" << index
             << ",\"pool\":" << block.size << ",\"expert\":" << expert << ",\"slot\":" << slot
             << ",\"generation\":" << job.leases.back().generation() << ",\"request\":" << request
             << ",\"cycle\":" << cycle;
      slotTrace->event(fields.str());
    }
    if (slotTrace)
      slotTrace->event(slotEvent("route_miss", serial, index, block.size, expert, slot,
                                job.leases.back().generation(), request, cycle));
  }
  if (slotTrace) {
    std::ostringstream fields;
    fields << "\"kind\":\"route_end\",\"route\":" << serial << ",\"block\":" << index
           << ",\"pool\":" << block.size << ",\"request\":" << request << ",\"cycle\":" << cycle
           << ",\"demand_count\":" << job.refs.size();
    slotTrace->event(fields.str());
  }
  job.routed = true;
  use.read += pending.size();
}

void ExpertStore::Impl::validateJob(const RoutedJob &job) const {
  if (job.owner.get() != this || !job.routed || job.released || job.abandoned ||
      job.refs.size() != job.leases.size())
    throw std::runtime_error("a routed expert job is incomplete or no longer leased");
  const auto *table = static_cast<const uint32_t *>(tables.contents());
  for (size_t index = 0; index < job.refs.size(); ++index) {
    const RoutedJob::SlotRef &ref = job.refs[index];
    if (ref.block >= blocks.size() || ref.expert >= shape.experts || ref.slot >= sizes[blocks[ref.block].size].slots)
      throw std::runtime_error("a routed expert job contains an out-of-range slot reference");
    const Size &size = sizes[blocks[ref.block].size];
    const SlotRecycler::Lease &lease = job.leases[index];
    if (lease.slot() != ref.slot || lease.generation() != ref.generation || !size.recycling.validates(lease) ||
        !size.recycling.generationMatches(ref.slot, ref.generation) || size.ownerBlock[ref.slot] != ref.block ||
        size.ownerExpert[ref.slot] != ref.expert || blocks[ref.block].slot[ref.expert] != ref.slot ||
        table[uint64_t{ref.block} * shape.experts + ref.expert] != (ref.slot | kResidentBit))
      throw std::runtime_error("a routed expert job lost its slot owner or generation before repack");
  }
}

void ExpertStore::Impl::releaseJob(RoutedJob &job) {
  if (job.released) return;
  if (job.refs.size() != job.leases.size())
    throw std::logic_error("a routed expert job's references and leases differ");
  for (size_t index = 0; index < job.leases.size(); ++index) {
    SlotRecycler::Lease &lease = job.leases[index];
    if (!lease.active()) continue;
    const RoutedJob::SlotRef &ref = job.refs[index];
    Size &size = sizes[blocks[ref.block].size];
    if (slotTrace) {
      std::ostringstream fields;
      fields << "\"kind\":\"lease_release\",\"route\":" << job.routeSerial << ",\"block\":" << ref.block
             << ",\"pool\":" << blocks[ref.block].size << ",\"expert\":" << ref.expert << ",\"slot\":"
             << ref.slot << ",\"generation\":" << ref.generation;
      slotTrace->event(fields.str());
    }
    size.recycling.release(lease);
  }
  job.released = true;
}

void ExpertStore::Impl::discardAbandonedClaims(RoutedJob &job) {
  if (!job.abandoned) return;
  for (const RoutedJob::SlotRef &ref : job.refs) {
    if (!ref.claimed) continue;
    Block &block = blocks[ref.block];
    Size &size = sizes[block.size];
    if (block.slot[ref.expert] != ref.slot || size.ownerBlock[ref.slot] != ref.block ||
        size.ownerExpert[ref.slot] != ref.expert)
      continue;
    block.slot[ref.expert] = kNoSlot;
    static_cast<uint32_t *>(tables.contents())[uint64_t{ref.block} * shape.experts + ref.expert] = 0;
    size.ownerBlock[ref.slot] = size.ownerExpert[ref.slot] = kNoSlot;
    size.populated[ref.slot] = 0;
    waiting[ref.expert] = 0;
    size.recycling.free(ref.slot);
    --counters.resident;
  }
  job.abandoned = false;
}

void ExpertStore::Impl::abandonFailed(RoutedJob &job) {
  job.abandoned = true;
  if (pendingBlock != kNoSlot) {
    Block &block = blocks[pendingBlock];
    Size &size = sizes[block.size];
    uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{pendingBlock} * shape.experts;
    const auto leasedByJob = [&](uint32_t expert, uint32_t slot) {
      for (size_t index = 0; index < job.refs.size() && index < job.leases.size(); ++index)
        if (job.refs[index].block == pendingBlock && job.refs[index].expert == expert &&
            job.refs[index].slot == slot && job.leases[index].active())
          return true;
      return false;
    };
    for (const std::vector<std::pair<uint32_t, uint32_t>> *list : {&pending, &staged})
      for (const auto &[expert, slot] : *list) {
        waiting[expert] = 0;
        if (slot == kNoSlot || block.slot[expert] != slot || leasedByJob(expert, slot)) continue;
        block.slot[expert] = kNoSlot;
        table[expert] = 0;
        size.ownerBlock[slot] = size.ownerExpert[slot] = kNoSlot;
        size.populated[slot] = 0;
        size.recycling.free(slot);
        --counters.resident;
      }
  }
  pending.clear();
  staged.clear();
  pendingBlock = kNoSlot;
}

void ExpertStore::Impl::drainJob(RoutedJob &job) noexcept {
  try {
    std::lock_guard lock(mutex);
    releaseJob(job);
    discardAbandonedClaims(job);
    if (const std::shared_ptr<RoutedJob> active = activeJob.lock(); active.get() == &job) activeJob.reset();
    publish();
  } catch (const std::exception &error) {
    try {
      std::lock_guard lock(mutex);
      if (failure.empty()) failure = std::string("expert slot job cleanup failed: ") + error.what();
      publish();
    } catch (...) {
    }
  } catch (...) {
    try {
      std::lock_guard lock(mutex);
      if (failure.empty()) failure = "expert slot job cleanup failed";
      publish();
    } catch (...) {
    }
  }
}

const ExpertStore::Impl::Group &ExpertStore::Impl::addGroup(Reads &reads, uint32_t index, uint32_t expert,
                                                            uint32_t count, uint32_t place, const Places &staged,
                                                            uint64_t pieceBytes, bool speculative) const {
  const Block &block = blocks[index];
  Group &group = reads.groups.emplace_back(Group{index, expert, count, place, {}});
  // "1": every read is merged; "spec": only speculative read-ahead (demand
  // keeps three pieces per expert, so its concurrency and cancellation
  // granularity stay as without the merge).
  static const PackedMergeMode mergeMode = parsePackedMergeMode(std::getenv("SPLASH_PACKED_MERGE"));
  const bool merge = packedMergeApplies(mergeMode, speculative);
  const uint32_t groupAt = static_cast<uint32_t>(reads.groups.size() - 1);
  std::array<bool, 3> deferred{};
  std::vector<std::array<uint64_t, 3>> mergeWhere(merge ? count : 0);
  const auto emitPacked = [&](uint32_t z, const uint64_t *where) {
    const uint64_t native = sizes[block.size].layout[z].nativeBytes();
    for (uint32_t k = 0; k < count; ++k) {
      const uint64_t from = uint64_t{k} * native;
      const uint64_t to = k + 1 == count ? from + alignUp(native, kPageBytes) : from + native;
      // SPLASH_SPEC_PIECE_BYTES=<n>: a speculative projection in pieces of at
      // most n bytes into the same staging span, so its unstarted tail can be
      // cancelled when demand routes the expert. Readiness is allSucceeded
      // over the group's piece range, so piece order does not matter.
      static const uint64_t specPieceBytes = environmentUnsigned("SPLASH_SPEC_PIECE_BYTES", 0, 64 << 20);
      // SPLASH_DEMAND_PIECE_BYTES=<n>: the same for demand reads (default 0:
      // one piece). Demand pieces are never cancelled (only an unstarted
      // speculative batch is), and stage() checks every piece of a group.
      static const uint64_t demandPieceBytes = environmentUnsigned("SPLASH_DEMAND_PIECE_BYTES", 0, 64 << 20);
      for (const ReadSpan &part :
           splitReadPieces(from, to, readPieceLimit(speculative, specPieceBytes, demandPieceBytes), kPageBytes)) {
        Piece piece{groupAt, z, part.from, part.to};
        piece.fileAt = where[k] + (part.from - from);
        reads.pieces.push_back(piece);
      }
    }
  };
  for (uint32_t z = 0; z < 3; ++z) {
    const ProjectionLayout &projection = sizes[block.size].layout[z];
    const uint64_t bytes = count * projection.nativeBytes();
    Run &run = group.runs[z];
    run.at = staged.at(place, z);
    run.bytes = bytes;
    uint64_t piece = pieceBytes / projection.rowBytes * projection.rowBytes;
    if (const PackedExperts *packed = this->packed.get()) {
      if (const auto stored = storedRepackRows(block.experts.projections[z], uint64_t{expert} * projection.rows,
                                               uint64_t{count} * projection.rows)) {
        const uint64_t native = projection.nativeBytes();
        std::array<uint64_t, 64> where{};
        bool found = count <= where.size();
        for (uint32_t k = 0; found && k < count; ++k) {
          const auto entry = packed->at.find(stored->offset + uint64_t{k} * native);
          found = entry != packed->at.end() && entry->second.second == native;
          if (found) where[k] = entry->second.first;
        }
        if (found) {
          ++packed->hits;
          run.file = packed->file.get();
          run.offset = 0;
          run.inPage = 0;
          run.bytes = uint64_t{count - 1} * native + alignUp(native, kPageBytes);
          if (merge) {
            deferred[z] = true;
            for (uint32_t k = 0; k < count; ++k) mergeWhere[k][z] = where[k];
            continue;
          }
          emitPacked(z, where.data());
          continue;
        }
        if (packed->misses++ == 0) std::fprintf(stderr, "packed experts: lookup missed, reading the GGUF\n");
      }
    }
    if (const auto stored = storedRepackRows(block.experts.projections[z], uint64_t{expert} * projection.rows,
                                             uint64_t{count} * projection.rows)) {
      const uint64_t start = stored->offset / kPageBytes * kPageBytes;
      run.file = stored->file;
      run.offset = start;
      run.inPage = stored->offset - start;
      run.bytes = std::min(alignUp(stored->offset + bytes, kPageBytes), stored->file->bytes()) - start;
      piece = pieceBytes;
    }
    piece = std::max(piece, projection.rowBytes);
    for (uint64_t from = 0; from < run.bytes; from += piece)
      reads.pieces.push_back(
          {static_cast<uint32_t>(reads.groups.size() - 1), z, from, std::min(from + piece, run.bytes)});
  }
  if (merge && (deferred[0] || deferred[1] || deferred[2])) {
    if (deferred[0] && deferred[1] && deferred[2]) {
      std::array<uint64_t, 3> native, aligned;
      for (uint32_t z = 0; z < 3; ++z) {
        native[z] = sizes[block.size].layout[z].nativeBytes();
        aligned[z] = alignUp(native[z], kPageBytes);
      }
      for (const PackedExpertRead &read : planPackedReads(count, native, aligned, mergeWhere, kPageBytes)) {
        if (read.merged) {
          Piece piece{groupAt, 0, 0, read.total()};
          piece.fileAt = read.fileAt;
          piece.merged = true;
          piece.k = read.k;
          piece.gap = read.gap;
          reads.pieces.push_back(piece);
          continue;
        }
        for (uint32_t z = 0; z < 3; ++z) {
          const uint64_t from = uint64_t{read.k} * native[z];
          Piece piece{groupAt, z, from, read.k + 1 == count ? from + aligned[z] : from + native[z]};
          piece.fileAt = mergeWhere[read.k][z];
          reads.pieces.push_back(piece);
        }
      }
    } else {
      for (uint32_t z = 0; z < 3; ++z) {
        if (!deferred[z]) continue;
        std::vector<uint64_t> where(count);
        for (uint32_t k = 0; k < count; ++k) where[k] = mergeWhere[k][z];
        emitPacked(z, where.data());
      }
    }
  }
  return group;
}

std::vector<SsdReaders::ScheduledTask>
ExpertStore::Impl::scheduledTasks(const Reads &reads, SsdReaders::Priority priority) const {
  return makeSsdReadTasksFrom(reads.pieces, priority, [](const Piece &piece) {
    if (piece.to <= piece.from) throw std::logic_error("an expert read piece has no bytes");
    return piece.to - piece.from;
  });
}

void ExpertStore::Impl::readPiece(const Group &group, const Piece &piece, bool speculative) const {
  const Run &run = group.runs[piece.z];
  const std::span<uint8_t> to{static_cast<uint8_t *>(staging.contents()) + run.at + (piece.merged ? 0 : piece.from),
                              piece.to - piece.from};
#if defined(SPLASH_EXPERT_STORE_TEST_HOOKS)
  expert_store_test::beforeRead(group.block, group.expert, piece.z, speculative);
#endif
  if (slotTrace) {
    std::ostringstream fields;
    fields << "\"kind\":\"read_start\",\"block\":" << group.block << ",\"pool\":"
           << blocks[group.block].size << ",\"expert_first\":" << group.expert << ",\"expert_count\":"
           << group.count << ",\"projection\":" << piece.z << ",\"piece_from\":" << piece.from
           << ",\"bytes\":" << to.size() << ",\"speculative\":" << (speculative ? "true" : "false");
    slotTrace->event(fields.str());
  }
  try {
    if (piece.merged) {
      // Projection z of expert k at its place in the run; the gaps after
      // projections 0 and 1 land in the run's tail slack, which nothing reads.
      std::array<std::span<uint8_t>, 5> parts;
      uint64_t left = piece.to - piece.from;
      size_t n = 0;
      for (uint32_t z = 0; z < 3; ++z) {
        const uint64_t native = sizes[blocks[group.block].size].layout[z].nativeBytes();
        uint8_t *base = static_cast<uint8_t *>(staging.contents()) + group.runs[z].at;
        const uint64_t bytes = z < 2 ? native : left;
        parts[n++] = {base + uint64_t{piece.k} * native, std::min(bytes, left)};
        left -= std::min(bytes, left);
        if (z < 2 && piece.gap[z]) {
          parts[n++] = {base + group.runs[z].bytes, piece.gap[z]};
          left -= std::min(piece.gap[z], left);
        }
      }
      group.runs[0].file->readFileGather(piece.fileAt, std::span<const std::span<uint8_t>>(parts.data(), n));
    } else if (piece.fileAt != UINT64_MAX) {
      run.file->readFile(piece.fileAt, to);
    } else if (run.file) {
      run.file->readFile(run.offset + piece.from, to);
    } else {
      const ProjectionLayout &projection = sizes[blocks[group.block].size].layout[piece.z];
      readRepackRows(blocks[group.block].experts.projections[piece.z],
                     uint64_t{group.expert} * projection.rows + piece.from / projection.rowBytes,
                     to.size() / projection.rowBytes, to.data());
    }
  } catch (...) {
    if (slotTrace) {
      std::ostringstream fields;
      fields << "\"kind\":\"read_error\",\"block\":" << group.block << ",\"pool\":"
             << blocks[group.block].size << ",\"expert_first\":" << group.expert << ",\"expert_count\":"
             << group.count << ",\"projection\":" << piece.z << ",\"piece_from\":" << piece.from
             << ",\"bytes\":" << to.size() << ",\"speculative\":" << (speculative ? "true" : "false");
      slotTrace->event(fields.str());
    }
    throw;
  }
  e1ledger::read(group.block, group.count, to.size(), speculative);
  if (slotTrace) {
    std::ostringstream fields;
    fields << "\"kind\":\"read_finish\",\"block\":" << group.block << ",\"pool\":"
           << blocks[group.block].size << ",\"expert_first\":" << group.expert << ",\"expert_count\":"
           << group.count << ",\"projection\":" << piece.z << ",\"piece_from\":" << piece.from
           << ",\"bytes\":" << to.size() << ",\"speculative\":" << (speculative ? "true" : "false");
    slotTrace->event(fields.str());
  }
}

// Stages a round of block `index`'s load: first the experts it routes that
// the read-ahead began, where they are, reading what the readers had not or
// failed to; then the others waiting, in expert order, in the lowest places
// left, up to `capacity` in all, each projection's runs of consecutive
// experts in consecutive places in reads of at most kLoadStepBytes. It
// writes their repack's jobs and grid.
void ExpertStore::Impl::stage(uint32_t index, uint32_t capacity, ExpertStoreStats::Use &use) {
  std::ranges::fill(taken, uint8_t{0});
  now.groups.clear();
  now.pieces.clear();
  auto *jobSlots = static_cast<uint32_t *>(jobs.contents());
  auto *jobSources = static_cast<uint64_t *>(sources.contents());
  const auto addJob = [&](const Group &group, uint32_t k) {
    const uint32_t expert = group.expert + k;
    const size_t job = staged.size();
    jobSlots[job] = blocks[index].slot[expert];
    for (uint32_t z = 0; z < 3; ++z) jobSources[3 * job + z] = expertAt(group, k, z);
    staged.push_back({expert, jobSlots[job]});
    waiting[expert] = 0;
  };
  // SPLASH_PREFILL_CARRY_AHEAD: a carried group this round loads stages from its place; one a later subset or the
  // next block loads keeps its place; any other is dropped.
  if (!carried.active) carried.clear();
  for (size_t at = 0; at < carried.groups.size();) {
    const Group group = carried.groups[at];
    const bool mine = group.block == index;
    if (mine && waiting[group.expert]) {
      taken[group.place] = 1;
      now.groups.push_back(group);
      addJob(now.groups.back(), 0);
      ++use.prefetched;
      carried.groups.erase(carried.groups.begin() + static_cast<std::ptrdiff_t>(at));
      carried.bytes.erase(carried.bytes.begin() + static_cast<std::ptrdiff_t>(at));
      continue;
    }
    const uint32_t horizon = prefillLookaheadLayers();
    const bool inHorizon = !mine && group.block > index && group.block <= index + horizon;
    if ((mine && blocks[index].slot[group.expert] == kNoSlot) || inHorizon) {
      taken[group.place] = 1;
      ++at;
      continue;
    }
    carried.drop(at);
  }
  // The read-ahead's groups read whole and kept for a later subset or the next block (carry mode): uncounted until
  // the next plan carries them (or the retire counts them unused); a shortage of places below drops them first.
  struct Kept final { uint32_t at; size_t from, to; };
  std::vector<Kept> kept;
  const size_t carriedStaged = now.groups.size();
  // A read-ahead's group is one expert, and its pieces follow one another.
  // Of the pieces its readers still read (it is halted), the round waits for
  // those of an expert it stages, a few hundred us at most, and keeps the
  // places of the others.
  const std::vector<Piece> &aheadPieces = ahead.reads.pieces;
  const SsdReaders::Batch *batch = ahead.batch.get();
  static const bool deferAhead = [] {
    const char *value = std::getenv("SPLASH_EXPERT_DEFER_AHEAD_WAIT");
    return value && std::string_view(value) == "1";
  }();
  struct Deferred final { uint32_t at; size_t from, to; uint32_t group; };
  std::vector<Deferred> deferred;
  // A scheduled task still queued is pending even though it is not admitted.
  // Treating it as finished can release and overwrite its staging span while
  // the worker later starts writing into it.
  const auto reading = [&](size_t piece) { return !batch->ended(piece); };
  for (size_t piece = 0, end = 0; batch && piece < aheadPieces.size(); piece = end) {
    const uint32_t at = aheadPieces[piece].group;
    const Group &group = ahead.reads.groups[at];
    while (end < aheadPieces.size() && aheadPieces[end].group == at) ++end;
    const size_t key = aheadKey(group.block, group.expert);
    if (key >= ahead.groupByExpert.size() || ahead.groupByExpert[key] != static_cast<int32_t>(at))
      continue;
    const bool routed = group.block == index && waiting[group.expert];
    // If a speculative task has not started by the time demand routes its
    // expert, remove it from the queue. In-flight reads cannot be interrupted
    // safely, so wait for those before reusing the staging span.
    if (routed && ahead.speculative)
      for (size_t rest = piece; rest < end; ++rest)
        if (!batch->admitted(rest) && !batch->ended(rest))
          static_cast<void>(readers->cancelScheduled(*ahead.batch, rest));
    bool ended = true;
    for (size_t rest = piece; rest < end; ++rest) {
      if (!deferAhead) while (routed && reading(rest)) std::this_thread::yield();
      ended = ended && !reading(rest);
    }
    if (!ended && routed && deferAhead) {
      // SPLASH_EXPERT_DEFER_AHEAD_WAIT=1: start the demand reads first and wait
      // for this expert's in-flight pieces afterwards (before the GPU uses them).
      taken[group.place] = 1;
      now.groups.push_back(group);
      deferred.push_back({at, piece, end, static_cast<uint32_t>(now.groups.size() - 1)});
      addJob(now.groups.back(), 0);
      continue;
    }
    if (!ended) {
      taken[group.place] = 1;
      continue;
    }
    // A completed prediction for another block may have been overwritten by
    // the current stage below. Account it as unused and remove its lookup so
    // a later stage cannot treat stale staging bytes as a cache hit.
    const uint32_t horizon = prefillLookaheadLayers();
    const bool inHorizon = !routed && group.block > index && group.block <= index + horizon;
    if (!routed && carried.active &&
        (inHorizon || (group.block == index && blocks[index].slot[group.expert] == kNoSlot))) {
      // Read whole for future blocks or later subsets: the place stays.
      taken[group.place] = 1;
      kept.push_back({at, piece, end});
      continue;
    }
    if (!routed && group.block != index) {
      countAhead(at, piece, end, false);
      for (uint32_t offset = 0; offset < group.count; ++offset) {
        const size_t k = aheadKey(group.block, group.expert + offset);
        if (k < ahead.groupByExpert.size()) ahead.groupByExpert[k] = -1;
      }
      continue;
    }
    countAhead(at, piece, end, routed);
    // SPLASH_PREFILL_DEEP_AHEAD: an expert of this block a later subset of the command routes keeps its place.
    if (!routed && deepAhead() && ahead.block == index &&
        blocks[index].slot[group.expert] == kNoSlot)
      taken[group.place] = 1;
    if (!routed) continue;
    taken[group.place] = 1;
    now.groups.push_back(group);
    bool whole = true;
    for (size_t rest = piece; rest < end; ++rest)
      if (!ssdReadSucceeded(*batch, rest)) {
        const Piece &unread = aheadPieces[rest];
        Piece again = unread;
        again.group = static_cast<uint32_t>(now.groups.size() - 1);
        now.pieces.push_back(again);
        whole = false;
      }
    use.prefetched += whole;
    addJob(now.groups.back(), 0);
  }
  const uint64_t left = std::ranges::count_if(pending, [&](const auto &entry) { return waiting[entry.first]; });
  const uint64_t due = std::max<uint64_t>(staged.size(), std::min<uint64_t>(capacity, staged.size() + left));
  if (carried.active) {
    // The round's own reads come first: kept carried groups give their places up, the latest first.
    uint64_t free = static_cast<uint64_t>(std::ranges::count(taken, uint8_t{0}));
    for (; free < due - staged.size() && !kept.empty(); ++free) {
      const Kept last = kept.back();
      kept.pop_back();
      const Group &group = ahead.reads.groups[last.at];
      countAhead(last.at, last.from, last.to, false);
      const size_t k = aheadKey(group.block, group.expert);
      if (k < ahead.groupByExpert.size()) ahead.groupByExpert[k] = -1;
      taken[group.place] = 0;
    }
    for (; free < due - staged.size() && !carried.groups.empty(); ++free) {
      taken[carried.groups.back().place] = 0;
      carried.drop(carried.groups.size() - 1);
    }
  }
  uint32_t place = 0;
  for (size_t at = 0; at < pending.size() && staged.size() < due;) {
    if (!waiting[pending[at].first]) {
      ++at;
      continue;
    }
    while (place < places.count && taken[place]) ++place;
    if (place == places.count) throw std::logic_error("an expert load's round has fewer places than experts due");
    // Consecutive experts waiting, in consecutive free places, read together.
    uint32_t count = 1;
    while (at + count < pending.size() && staged.size() + count < due &&
           pending[at + count].first == pending[at].first + count && waiting[pending[at + count].first] &&
           place + count < places.count && !taken[place + count])
      ++count;
    const Group &group = addGroup(now, index, pending[at].first, count, place, places, kLoadStepBytes);
    for (uint32_t k = 0; k < count; ++k) {
      taken[place + k] = 1;
      addJob(group, k);
    }
    at += count;
  }
  std::atomic<uint64_t> bytes = 0;
  const auto readTask = [&](size_t task) {
    const Piece &piece = now.pieces[task];
    readPiece(now.groups[piece.group], piece, false);
    bytes += piece.to - piece.from;
  };
  {
    const std::shared_ptr<SsdReaders::Batch> demand = readers->startScheduled(
        scheduledTasks(now, SsdReaders::Priority::Demand), readTask, readers->readers(), {}, collectServiceTiming);
    Reads again;
    if (!deferred.empty()) {
      again.groups = now.groups;
      for (const Deferred &wait : deferred) {
        for (size_t rest = wait.from; rest < wait.to; ++rest)
          while (reading(rest)) std::this_thread::yield();
        countAhead(wait.at, wait.from, wait.to, true);
        bool whole = true;
        for (size_t rest = wait.from; rest < wait.to; ++rest)
          if (!ssdReadSucceeded(*batch, rest)) {
            Piece retry = aheadPieces[rest];
            retry.group = wait.group;
            again.pieces.push_back(retry);
            whole = false;
          }
        use.prefetched += whole;
      }
    }
    if (early.want) {
      early.want = false;
      const size_t maxPrefetch = environmentUnsigned("SPLASH_EXPERT_PREFETCH_LIMIT", 6, 16);
      std::vector<uint32_t> experts, deepExperts;
      if (!oracleNextRoute(early.nextBlock, maxPrefetch, experts)) {
        // Token-table experts first, then the router prediction (the lookahead's when active).
        tokenTableSeed(early.nextBlock, std::max<size_t>(maxPrefetch, tokenTableLimit), experts);
        if (lookaheadActive) {
          appendLookahead(early.nextBlock, lookaheadRows ? lookaheadRows : early.rows, early.verifyRows, experts,
                          deepExperts);
        } else {
          for (const uint32_t expert : predictedExperts(early.rows, early.verifyRows)) {
            if (blocks[early.nextBlock].slot[expert] == kNoSlot &&
                std::find(experts.begin(), experts.end(), expert) == experts.end()) {
              if (experts.size() >= std::max<size_t>(maxPrefetch, tokenTable ? tokenTableLimit : 0)) break;
              experts.push_back(expert);
            }
          }
        }
      }
      early.verifyRows = {};
      if (!experts.empty()) {
        retireAhead();
        planAhead(early.nextBlock, experts, use, true, false, deepExperts);
        startAheadLocked();
        earlyStarted = ahead.batch != nullptr && ahead.block == early.nextBlock;
      }
    }
    readers->finish(*demand);
    if (!again.pieces.empty()) {
      const auto againTask = [&](size_t task) {
        const Piece &piece = again.pieces[task];
        readPiece(again.groups[piece.group], piece, false);
        bytes += piece.to - piece.from;
      };
      const std::shared_ptr<SsdReaders::Batch> retry = readers->startScheduled(
          scheduledTasks(again, SsdReaders::Priority::Demand), againTask, readers->readers(), {}, false);
      readers->finish(*retry);
      if (const std::exception_ptr failure = retry->failure()) std::rethrow_exception(failure);
      for (size_t task = 0; task < again.pieces.size(); ++task)
        if (!ssdReadSucceeded(*retry, task))
          throw std::runtime_error("an expert read-ahead retry expired or was cancelled before completion");
    }
    const SsdReaders::Timing timing = demand->timing();
    if (collectServiceTiming) {
      ++use.readBatches;
      use.readTasks += timing.tasksStarted;
      use.readAttempts += timing.attempts;
      use.readElapsedNanoseconds += timing.elapsedNanoseconds;
      use.readQueuedNanoseconds += timing.queuedNanoseconds;
      use.readServiceNanoseconds += timing.serviceNanoseconds;
    }
    if (const std::exception_ptr failure = demand->failure()) std::rethrow_exception(failure);
    for (size_t task = 0; task < now.pieces.size(); ++task)
      if (!ssdReadSucceeded(*demand, task))
        throw std::runtime_error("an expert demand read expired or was cancelled before completion");
  }
  use.readBytes += bytes;
  use.demandReadBytes += bytes;
  // What the load read is the sources' as they were opened.
  if (!staged.empty())
    for (const std::function<void()> &check : checks) check();
  std::erase_if(pending, [&](const auto &entry) { return !waiting[entry.first]; });
  carried.stagedPlaces.clear();
  for (const Group &group : now.groups)
    for (uint32_t k = 0; k < group.count; ++k) carried.stagedPlaces.push_back(group.place + k);
  (void)carriedStaged;
  auto *threadgroups = static_cast<uint32_t *>(grid.contents());
  threadgroups[0] = sizes[blocks[index].size].loadGroups;
  threadgroups[1] = static_cast<uint32_t>(staged.size());
  threadgroups[2] = 3;
}

// The next block's experts a decode step's prediction names for its `rows`
// rows, or those of them below their lanes' verify rows when the step routes
// them alone, by their summed routing weights, the largest first.
std::span<const uint32_t> ExpertStore::Impl::predictedExperts(uint32_t rows, const metal::MetalBuffer &verifyRows) {
  return rankedExperts(static_cast<const uint32_t *>(predictionRoutes.contents()),
                       static_cast<const float *>(predictionWeights.contents()), rows, verifyRows);
}

std::span<const uint32_t> ExpertStore::Impl::rankedExperts(const uint32_t *selected, const float *weights,
                                                           uint32_t rows, const metal::MetalBuffer &verifyRows) {
  // The selector wrote them before the step's GPU work ran up to this load.
  const auto *verified = static_cast<const uint32_t *>(verifyRows.contents());
  const uint32_t routes = shape.routesPerToken();
  predictionOrder.clear();
  for (uint64_t row = 0; row < rows; ++row) {
    if (verified && row % SPLASH_TARGET_VERIFY_ROWS >= verified[row / SPLASH_TARGET_VERIFY_ROWS]) continue;
    for (uint32_t route = 0; route < shape.expertsPerToken; ++route) {
      const uint64_t at = row * routes + route;
      const uint32_t expert = selected[at];
      if (expert >= shape.experts) continue;
      float &sum = predictionSum[expert];
      if (sum < 0) {
        sum = 0;
        predictionOrder.push_back(expert);
      }
      sum += weights[at] + 100.0f;
    }
  }



  std::ranges::stable_sort(predictionOrder, std::ranges::greater{},
                           [&](uint32_t expert) { return predictionSum[expert]; });
  for (const uint32_t expert : predictionOrder) predictionSum[expert] = -1;
  return predictionOrder;
}

// SPLASH_LOOKAHEAD_PARTIAL: scores each depth's prediction of block `block`
// (producer block-d's router over its provisional output, kept in ring slot
// block % kLookaheadSlots) and today's prediction of it against the block's
// exact routes in `part.selected`, before the block's load routes.
void ExpertStore::Impl::lookaheadCompare(uint32_t block, uint32_t rows, const PartTiles &part) {
  if (!lookaheadLog || !part.selected) return;
  const uint32_t routes = shape.routesPerToken();
  const auto *actual = static_cast<const uint32_t *>(part.selected.contents());
  const auto *verified = static_cast<const uint32_t *>(part.verifyRows.contents());
  if (!actual || baselineRoutes.size() < uint64_t{rows} * routes) return;
  const size_t maxPrefetch = environmentUnsigned("SPLASH_EXPERT_PREFETCH_LIMIT", 6, 16);
  const Block &b = blocks[block];
  const auto resident = [&](uint32_t expert) { return b.slot[expert] != kNoSlot; };
  // The chain computed `lookaheadRows` rows (one for a single-lane step); the
  // exact routes of those rows are the first rows of `part.selected`.
  const uint32_t scoredRows = std::clamp<uint32_t>(lookaheadRows ? lookaheadRows : rows, 1u, rows);
  std::vector<uint8_t> actualMiss(shape.experts, 0), mark(shape.experts, 0);
  std::vector<uint32_t> actualRow, predictedRow;
  uint64_t actualMissCount = 0;
  const auto active = [&](uint64_t row) {
    return !verified || row % SPLASH_TARGET_VERIFY_ROWS < verified[row / SPLASH_TARGET_VERIFY_ROWS];
  };
  for (uint64_t row = 0; row < scoredRows; ++row) {
    if (!active(row)) continue;
    for (uint32_t k = 0; k < shape.expertsPerToken; ++k) {
      const uint32_t expert = actual[row * routes + k];
      if (expert < shape.experts && !resident(expert) && !actualMiss[expert]) {
        actualMiss[expert] = 1;
        ++actualMissCount;
      }
    }
  }
  const auto score = [&](const uint32_t *predicted, const float *predictedWeights, uint32_t predictedRows,
                         LookaheadScore &total, LookaheadScore &layer) {
    LookaheadScore step;
    const uint32_t limit = std::min(predictedRows, scoredRows);
    for (uint64_t row = 0; row < limit; ++row) {
      if (!active(row)) continue;
      actualRow.clear();
      predictedRow.clear();
      for (uint32_t k = 0; k < shape.expertsPerToken; ++k) {
        const uint32_t a = actual[row * routes + k], p = predicted[row * routes + k];
        if (a < shape.experts) actualRow.push_back(a);
        if (p < shape.experts) predictedRow.push_back(p);
      }
      for (const uint32_t expert : actualRow) mark[expert] = 1;
      for (const uint32_t expert : predictedRow) {
        const bool hit = mark[expert];
        step.rowPred += 1;
        step.rowTp += hit;
        if (!resident(expert)) {
          step.missPred += 1;
          step.missTp += hit;
        }
      }
      for (const uint32_t expert : actualRow) {
        mark[expert] = 0;
        step.rowAct += 1;
        if (!resident(expert)) step.missAct += 1;
      }
    }
    const auto ranked = rankedExperts(predicted, predictedWeights, limit, part.verifyRows);
    size_t named = 0;
    for (const uint32_t expert : ranked) {
      if (resident(expert)) continue;
      ++named;
      step.unionPred += 1;
      step.unionTp += actualMiss[expert];
      if (named >= maxPrefetch) break;
    }
    step.unionAct = actualMissCount;
    for (LookaheadScore *target : {&total, &layer}) {
      target->rowTp += step.rowTp; target->rowPred += step.rowPred; target->rowAct += step.rowAct;
      target->missTp += step.missTp; target->missPred += step.missPred; target->missAct += step.missAct;
      target->unionTp += step.unionTp; target->unionPred += step.unionPred; target->unionAct += step.unionAct;
      ++target->steps;
    }
  };
  if (lookaheadLayer[0].size() != blocks.size()) {
    for (uint32_t depth = 0; depth < MOE_MAXIMUM_LOOKAHEAD_DEPTH; ++depth)
      lookaheadLayer[depth].assign(blocks.size(), {});
    lookaheadBaselineLayer.assign(blocks.size(), {});
  }
  const uint32_t depths = std::min<uint32_t>({lookaheadDepth(), block, MOE_MAXIMUM_LOOKAHEAD_DEPTH});
  for (uint32_t depth = 0; depth < depths; ++depth) {
    const LookaheadSet &set = lookaheadSets[depth][block % kLookaheadSlots];
    const auto *sets = static_cast<const uint32_t *>(set.routes.contents());
    const auto *setWeights = static_cast<const float *>(set.weights.contents());
    if (!sets || !setWeights || sets[0] == kLookaheadSentinel) continue;
    score(sets, setWeights, lookaheadRows, lookaheadScore[depth], lookaheadLayer[depth][block]);
  }
  score(baselineRoutes.data(), baselineWeights.data(), rows, lookaheadBaseline, lookaheadBaselineLayer[block]);
  const uint64_t steps = std::max(lookaheadScore[0].steps, lookaheadBaseline.steps);
  if (steps - lookaheadReported >= 4800) lookaheadReport(false);
}

std::span<const uint32_t> ExpertStore::Impl::lookaheadRanked(uint32_t depth, uint32_t block, uint32_t rows,
                                                             const metal::MetalBuffer &verifyRows, bool fallback) {
  if (depth < 1 || depth > MOE_MAXIMUM_LOOKAHEAD_DEPTH) return {};
  const LookaheadSet &set = lookaheadSets[depth - 1][block % kLookaheadSlots];
  const auto *routes = static_cast<const volatile uint32_t *>(set.routes.contents());
  const auto *weights = static_cast<const volatile uint32_t *>(set.weights.contents());
  if (!routes || !weights) return fallback ? predictedExperts(rows, verifyRows) : std::span<const uint32_t>{};
  const uint64_t count = uint64_t{rows} * shape.routesPerToken();
  // R5: the default wait is 4000 us because it was measured not to cost time
  // (it lets predictions land, cutting reads by ~70 MB/token and running ~8%
  // faster); 0 remains selectable and is the no-blocking control.
  static const uint64_t maxWaitUs = environmentUnsignedOrZero("SPLASH_LOOKAHEAD_WAIT_US", 1000000);
  const auto start = std::chrono::steady_clock::now();
  bool ready = routes[0] != kLookaheadSentinel && weights[0] != kLookaheadSentinel;
  for (uint64_t i = 0; ready && i < count; ++i)
    ready = routes[i] != kLookaheadSentinel && weights[i] != kLookaheadSentinel;
  if (!ready && maxWaitUs) {
    do {
      ready = true;
      for (uint64_t i = 0; i < count && ready; ++i)
        ready = routes[i] != kLookaheadSentinel && weights[i] != kLookaheadSentinel;
      if (ready) break;
    } while (std::chrono::steady_clock::now() - start <= std::chrono::microseconds(maxWaitUs));
  }
  lookaheadWaitNs += static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
  if (!ready) {
    ++lookaheadLate;
    ++lookaheadLateDepth[depth - 1];
    return fallback ? predictedExperts(rows, verifyRows) : std::span<const uint32_t>{};
  }
  ++lookaheadUsed;
  ++lookaheadUsedDepth[depth - 1];
  return rankedExperts(const_cast<const uint32_t *>(reinterpret_cast<const volatile uint32_t *>(routes)),
                       reinterpret_cast<const float *>(const_cast<const uint32_t *>(
                           reinterpret_cast<const volatile uint32_t *>(weights))),
                       rows, verifyRows);
}

// Appends the depth 1..N experts for `block` to `experts`, depth 1 first and
// deeper opinions only up to SPLASH_LOOKAHEAD_DEEP_LIMIT.
void ExpertStore::Impl::appendLookahead(uint32_t block, uint32_t rows, const metal::MetalBuffer &verifyRows,
                                        std::vector<uint32_t> &experts, std::vector<uint32_t> &deep) {
  if (!lookaheadActive || !lookaheadDepthActive || block >= blocks.size()) return;
  const size_t maxPrefetch = environmentUnsigned("SPLASH_EXPERT_PREFETCH_LIMIT", 6, 16);
  const size_t cap = maxPrefetch + lookaheadDeepLimit();
  for (uint32_t depth = 1; depth <= lookaheadDepthActive; ++depth) {
    // Depth 1 keeps the prefetch limit; deeper opinions never displace it.
    const size_t depthCap = depth == 1 ? maxPrefetch : cap;
    const std::span<const uint32_t> ranked = lookaheadRanked(depth, block, rows, verifyRows, depth == 1);
    for (const uint32_t expert : ranked) {
      if (blocks[block].slot[expert] != kNoSlot) continue;
      if (std::find(experts.begin(), experts.end(), expert) != experts.end()) continue;
      experts.push_back(expert);
      if (depth >= 2) deep.push_back(expert);
      if (experts.size() >= depthCap) break;
    }
    if (experts.size() >= cap) break;
  }
}

void ExpertStore::Impl::lookaheadReport(bool final) {
  const auto ratio = [](uint64_t n, uint64_t d) { return d ? double(n) / double(d) : 0.0; };
  if (final && lookaheadPartialMode() == LookaheadPartial::On) {
    const ExpertStoreStats::Use &use = counters.uses[static_cast<size_t>(ops::MoePhase::Decode)];
    const uint64_t steps = blocks.empty() ? 0 : use.loads / blocks.size();
    const double mbPerToken = steps ? double(use.readBytes) / double(steps) / 1e6 : 0.0;
    std::fprintf(stderr,
                 "[lookahead] used=%llu late=%llu wait=%.1f us/use depth=%u rows=%u MB/token=%.1f "
                 "unused=%.1f MB\n",
                 (unsigned long long)lookaheadUsed, (unsigned long long)lookaheadLate,
                 lookaheadUsed + lookaheadLate
                     ? double(lookaheadWaitNs) / 1e3 / double(lookaheadUsed + lookaheadLate) : 0.0,
                 lookaheadDepth(), lookaheadRows, mbPerToken, double(use.unusedPrefetchBytes) / 1e6);
    for (uint32_t depth = 0; depth < lookaheadDepth(); ++depth)
      std::fprintf(stderr, "[lookahead] depth %u used=%llu late=%llu\n", depth + 1,
                   (unsigned long long)lookaheadUsedDepth[depth],
                   (unsigned long long)lookaheadLateDepth[depth]);
  }
  if (!lookaheadLog || !lookaheadScore[0].steps) return;
  lookaheadReported = lookaheadScore[0].steps;
  const auto line = [&](const char *name, const LookaheadScore &s) {
    std::fprintf(stderr,
                 "[lookahead] %s steps=%llu row P=%.3f R=%.3f | missing-only row P=%.3f R=%.3f | "
                 "read-ahead(limit) P=%.3f R=%.3f (named/step=%.2f actual-miss/step=%.2f)\n",
                 name, (unsigned long long)s.steps, ratio(s.rowTp, s.rowPred), ratio(s.rowTp, s.rowAct),
                 ratio(s.missTp, s.missPred), ratio(s.missTp, s.missAct), ratio(s.unionTp, s.unionPred),
                 ratio(s.unionTp, s.unionAct), ratio(s.unionPred, s.steps), ratio(s.unionAct, s.steps));
  };
  for (uint32_t depth = 0; depth < lookaheadDepth(); ++depth) {
    if (!lookaheadScore[depth].steps) continue;
    char name[24];
    std::snprintf(name, sizeof(name), "depth %u", depth + 1);
    line(name, lookaheadScore[depth]);
  }
  line("today      ", lookaheadBaseline);
  if (final) {
    for (uint32_t block = 1; block < lookaheadLayer[0].size() && block < lookaheadBaselineLayer.size(); ++block) {
      const LookaheadScore &p = lookaheadLayer[0][block], &t = lookaheadBaselineLayer[block];
      if (!p.steps) continue;
      std::fprintf(stderr, "[lookahead] block %u steps=%llu provisional P=%.3f R=%.3f today P=%.3f R=%.3f\n", block,
                   (unsigned long long)p.steps, ratio(p.unionTp, p.unionPred), ratio(p.unionTp, p.unionAct),
                   ratio(t.unionTp, t.unionPred), ratio(t.unionTp, t.unionAct));
    }
  }
  std::fflush(stderr);
}

bool ExpertStore::Impl::planCandidateAdmissions(uint32_t demandBlock, ExpertStoreStats::Use &use) {
  if (!predictorAdmissionEnabled || !predictor || predictionCandidates.empty() || demandBlock >= blocks.size())
    return false;
  expert_store_detail::compactActivePredictionRows(predictionCandidates, predictionRowActive);

  const Block &block = blocks[demandBlock];
  Size &size = sizes[block.size];
  std::vector<uint8_t> &resident = candidateResidentScratch;
  std::vector<uint8_t> &inFlight = candidateInFlightScratch;
  std::ranges::fill(resident, uint8_t{0});
  std::ranges::fill(inFlight, uint8_t{0});
  for (uint32_t expert = 0; expert < shape.experts; ++expert) {
    const uint32_t slot = block.slot[expert];
    if (slot == kNoSlot) continue;
    if (slot >= size.slots || size.ownerBlock[slot] != demandBlock || size.ownerExpert[slot] != expert)
      throw std::logic_error("candidate cache mask found a stale next-block slot owner");
    if (size.populated[slot]) resident[expert] = 1;
    else inFlight[expert] = 1;
  }

  const uint32_t freePlaces = static_cast<uint32_t>(std::ranges::count(taken, uint8_t{0}));
  const ExpertAdmissionBudget budget{
      .experts = predictorAdmissionExperts,
      .availableSlots = std::min(size.recycling.availableSlots(serial), freePlaces),
      .bytes = predictorAdmissionBytes,
  };
  std::ranges::fill(candidateExpertBytesScratch, arenaBytes(size.layout, 1));
  const ExpertCandidateSelection selection =
      ExpertCandidateSelector::select(predictionCandidates, resident, inFlight, candidateExpertBytesScratch, budget);
  use.predictorCandidates += selection.rankedUnion.size();
  if (slotTrace)
    slotTrace->candidateSelection(serial, demandBlock - 1, demandBlock, block.size, selection, budget);
  for (const ExpertCandidate &candidate : selection.rankedUnion) {
    if (resident[candidate.expert]) {
      const uint32_t slot = block.slot[candidate.expert];
      if (slot != kNoSlot && slot < size.slots) {
        size.recycling.touch(slot, serial, false, false);
      }
    }
  }
  candidateSelectedScratch.clear();
  for (const ExpertCandidate &candidate : selection.admitted) candidateSelectedScratch.push_back(candidate.expert);
  planAhead(demandBlock, candidateSelectedScratch, use, true, true);
  predictionCandidates.clear();
  predictionRowActive.clear();
  return true;
}

// Frozen `cold-score-v1` call-level admission. It scores exactly the eight
// producer rows captured at the last round zero, masks the pre-route state
// (resident, in flight, explicit prior plan), and hands the nominations to the
// existing bounded speculative admission. Target routes are untouched. Returns
// false when it cannot apply, so the per-row policy remains the fallback.
bool ExpertStore::Impl::planColdScoreAdmissions(uint32_t demandBlock, uint32_t rows,
                                               const metal::MetalBuffer &verifyRows,
                                               ExpertStoreStats::Use &use) {
  if (!coldScoreAdmissionEnabled || !coldScore || !coldScorePending) return false;
  const uint32_t producer = std::exchange(coldScoreProducerBlock, kNoSlot);
  coldScorePending = false;
  if (demandBlock >= blocks.size() || producer >= blocks.size() ||
      (producer + 1) % blocks.size() != demandBlock)
    return false;

  Block &block = blocks[demandBlock];
  Size &size = sizes[block.size];
  std::ranges::fill(coldScoreResident, uint8_t{0});
  std::ranges::fill(coldScoreInFlight, uint8_t{0});
  std::ranges::fill(coldScorePlan, uint8_t{0});
  for (uint32_t expert = 0; expert < shape.experts; ++expert) {
    const uint32_t slot = block.slot[expert];
    if (slot == kNoSlot) continue;
    if (slot >= size.slots || size.ownerBlock[slot] != demandBlock || size.ownerExpert[slot] != expert)
      throw std::logic_error("cold-score admission found a stale next-block slot owner");
    (size.populated[slot] ? coldScoreResident : coldScoreInFlight)[expert] = 1;
  }
  // A plan an earlier call already made for this block is the explicit prior
  // plan at this pre-route boundary; it must not be nominated twice.
  if (plan.block == demandBlock)
    for (const uint32_t expert : plan.experts)
      if (expert < shape.experts) coldScorePlan[expert] = 1;

  cold_score::buildEligible(coldScoreResident, coldScoreInFlight, coldScorePlan, coldScoreEligible);
  // Union with the current policy's predictions: the learned model adds
  // candidates, it never removes the ones read ahead today.
  const std::vector<uint32_t> nominated = coldScore->nominate(demandBlock, coldScoreScores, coldScoreEligible);
  coldScoreMerged.clear();
  cold_score::mergeCandidates(nominated, predictedExperts(rows, verifyRows), coldScoreEligible,
                              coldScoreExperts, coldScoreMerged);
  coldScoreRows.clear();
  coldScoreRows.push_back(coldScoreMerged);

  const uint32_t freePlaces = static_cast<uint32_t>(std::ranges::count(taken, uint8_t{0}));
  const ExpertAdmissionBudget budget{
      .experts = coldScoreExperts,
      .availableSlots = std::min(size.recycling.availableSlots(serial), freePlaces),
      .bytes = coldScoreBytes,
  };
  std::ranges::fill(candidateExpertBytesScratch, arenaBytes(size.layout, 1));
  const ExpertCandidateSelection selection = ExpertCandidateSelector::select(
      coldScoreRows, coldScoreResident, coldScoreInFlight, candidateExpertBytesScratch, budget);
  use.predictorCandidates += selection.rankedUnion.size();
  if (slotTrace)
    slotTrace->candidateSelection(serial, producer, demandBlock, block.size, selection, budget);
  for (const ExpertCandidate &candidate : selection.rankedUnion) {
    if (coldScoreResident[candidate.expert]) {
      const uint32_t slot = block.slot[candidate.expert];
      if (slot != kNoSlot && slot < size.slots) size.recycling.touch(slot, serial, false, false);
    }
  }
  candidateSelectedScratch.clear();
  for (const ExpertCandidate &candidate : selection.admitted) candidateSelectedScratch.push_back(candidate.expert);
  planAhead(demandBlock, candidateSelectedScratch, use, true, true);
  coldScoreRows.clear();
  return true;
}

// The next block's candidate reads started after the producer load. At this
// host boundary, reserve only groups whose bytes are already complete. Late
// groups remain owned by the normal read-ahead path and the target load will
// demand-read them as usual.
void ExpertStore::Impl::prepareCandidatePrefetch(uint32_t index) noexcept {
  std::lock_guard lock(mutex);
  auto *threadgroups = static_cast<uint32_t *>(grid.contents());
  threadgroups[0] = threadgroups[1] = threadgroups[2] = 0;
  if (!candidateAdmissionEnabled || ahead.block != index || !ahead.candidateAdmission ||
      !ahead.batch || index >= blocks.size())
    return;
  uint32_t prepared = 0;
  try {
    if (sizes[blocks[index].size].slots >= kResidentBit) return;
    Size &size = sizes[blocks[index].size];
    Block &block = blocks[index];
    uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
    auto *jobSlots = static_cast<uint32_t *>(jobs.contents());
    auto *jobSources = static_cast<uint64_t *>(sources.contents());
    candidateReservations.reserve(candidateReservations.size() + ahead.reads.groups.size());
    for (size_t groupIndex = 0; groupIndex < ahead.reads.groups.size(); ++groupIndex) {
      const Group &group = ahead.reads.groups[groupIndex];
      const auto [from, to] = ahead.pieceRanges[groupIndex];
      const size_t key = aheadKey(group.block, group.expert);
      if (key >= ahead.groupByExpert.size() ||
          ahead.groupByExpert[key] != static_cast<int32_t>(groupIndex))
        continue;
      const bool ready = from < to && ahead.batch->allSucceeded(from, to);
      if (!ready) {
        if (ahead.use) ++ahead.use->predictorLate;
        if (slotTrace) {
          std::ostringstream fields;
          fields << "\"kind\":\"candidate_late\",\"source_route\":" << serial
                 << ",\"block\":" << index << ",\"pool\":" << block.size
                 << ",\"expert\":" << group.expert;
          slotTrace->event(fields.str());
        }
        continue;
      }
      if (group.count != 1 || group.expert >= block.slot.size() || block.slot[group.expert] != kNoSlot) {
        if (slotTrace) slotTrace->event("\"kind\":\"candidate_skip\",\"reason\":\"stale_or_resident\"");
        continue;
      }
      try {
        uint32_t slot = kNoSlot;
        bool claimed = false, mapped = false, tracked = false;
        std::optional<SlotRecycler::Lease> lease;
        const auto rollback = [&] {
          rollbackCandidateSlot(
              claimed, mapped, tracked,
              [&] {
                if (lease && lease->active()) size.recycling.release(*lease);
              },
              [&] {
                if (!candidateReservations.empty() && candidateReservations.back().block == index &&
                    candidateReservations.back().expert == group.expert && candidateReservations.back().slot == slot &&
                    candidateReservations.back().lease.active())
                  size.recycling.release(candidateReservations.back().lease);
              },
              [&] {
                if (!candidateReservations.empty() && candidateReservations.back().block == index &&
                    candidateReservations.back().expert == group.expert && candidateReservations.back().slot == slot)
                  candidateReservations.pop_back();
              },
              [&] {
                if (slot < size.slots && block.slot[group.expert] == slot && size.ownerBlock[slot] == index &&
                    size.ownerExpert[slot] == group.expert) {
                  table[group.expert] = 0;
                  block.slot[group.expert] = kNoSlot;
                  size.ownerBlock[slot] = size.ownerExpert[slot] = kNoSlot;
                  size.populated[slot] = 0;
                  --counters.resident;
                }
              },
              [&] {
                if (slot < size.slots && size.ownerBlock[slot] != kNoSlot) {
                  // claim() already evicted this slot in SlotRecycler. Mirror
                  // that eviction in the block table when a later step failed.
                  evict(size, slot);
                }
              },
              [&] {
                if (slot < size.slots) size.recycling.free(slot);
              });
        };
        CandidateReservationRollback transaction(rollback);
        slot = size.recycling.claim(uint64_t{index} << 32 | group.expert, serial, false, false);
        claimed = true;
        const uint32_t evictedBlock = size.ownerBlock[slot], evictedExpert = size.ownerExpert[slot];
        evict(size, slot);
        size.ownerBlock[slot] = index;
        size.ownerExpert[slot] = group.expert;
        size.populated[slot] = 0;
        block.slot[group.expert] = slot;
        table[group.expert] = slot | kResidentBit;
        ++counters.resident;
        mapped = true;
        lease.emplace(size.recycling.acquireLease(slot));
        const uint64_t generation = lease->generation();
        candidateReservations.emplace_back(index, group.expert, slot, generation, ahead.use, std::move(*lease));
        tracked = true;
        jobSlots[prepared] = slot;
        for (uint32_t z = 0; z < 3; ++z) jobSources[3 * prepared + z] = expertAt(group, 0, z);
        countAhead(groupIndex, from, to, true);
        if (ahead.use) {
          ++ahead.use->predictorAdmitted;
          ahead.use->predictorAdmissionBytes += arenaBytes(size.layout, 1);
        }
        ++prepared;
        transaction.commit();
        if (slotTrace) {
          try {
            std::ostringstream fields;
            fields << "\"kind\":\"candidate_slot_reserved\",\"source_route\":" << serial
                   << ",\"block\":" << index << ",\"pool\":" << block.size << ",\"expert\":"
                   << group.expert << ",\"slot\":" << slot << ",\"generation\":" << generation
                   << ",\"evicted_block\":" << evictedBlock << ",\"evicted_expert\":" << evictedExpert;
            slotTrace->eventNoexcept(fields.str());
          } catch (...) {
          }
        }
      } catch (const std::exception &error) {
        countAhead(groupIndex, from, to, false);
        if (slotTrace) {
          std::ostringstream fields;
          fields << "\"kind\":\"candidate_reservation_failed\",\"source_route\":" << serial
                 << ",\"block\":" << index << ",\"expert\":" << group.expert;
          slotTrace->eventNoexcept(fields.str());
        }
      }
    }
    threadgroups[0] = prepared ? size.loadGroups : 0;
    threadgroups[1] = prepared;
    threadgroups[2] = prepared ? 3 : 0;
  } catch (const std::exception &error) {
    // The remaining prepared jobs still run. Any candidate whose reservation
    // was not completed stays absent and falls through to native demand load.
    threadgroups[0] = prepared ? sizes[blocks[index].size].loadGroups : 0;
    threadgroups[1] = prepared;
    threadgroups[2] = prepared ? 3 : 0;
    if (slotTrace) {
      std::ostringstream fields;
      fields << "\"kind\":\"candidate_prepare_partial\",\"source_route\":" << serial
             << ",\"block\":" << index << ",\"prepared\":" << prepared
             << ",\"message\":\"" << error.what() << "\"";
      slotTrace->eventNoexcept(fields.str());
    }
  } catch (...) {
    threadgroups[0] = prepared ? sizes[blocks[index].size].loadGroups : 0;
    threadgroups[1] = prepared;
    threadgroups[2] = prepared ? 3 : 0;
  }
}

// The candidate repack ran before this callback. Publish only slots whose
// lease, generation, owner and GPU table still name the same candidate.
void ExpertStore::Impl::publishCandidatePrefetch(uint32_t index) noexcept {
  std::lock_guard lock(mutex);
  if (index >= blocks.size()) return;
  Block &block = blocks[index];
  Size &size = sizes[block.size];
  uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
  for (CandidateReservation &reservation : candidateReservations) {
    if (reservation.block != index) continue;
    const bool valid = reservation.lease.active() && size.recycling.validates(reservation.lease) &&
                       size.recycling.generationMatches(reservation.slot, reservation.generation) &&
                       size.ownerBlock[reservation.slot] == index &&
                       size.ownerExpert[reservation.slot] == reservation.expert &&
                       block.slot[reservation.expert] == reservation.slot &&
                       table[reservation.expert] == (reservation.slot | kResidentBit) &&
                       !size.populated[reservation.slot];
    if (!valid) {
      if (reservation.lease.active()) {
        try {
          size.recycling.release(reservation.lease);
        } catch (...) {
        }
      }
      if (reservation.expert < block.slot.size() && reservation.slot < size.slots &&
          block.slot[reservation.expert] == reservation.slot && size.ownerBlock[reservation.slot] == index &&
          size.ownerExpert[reservation.slot] == reservation.expert &&
          size.recycling.generationMatches(reservation.slot, reservation.generation)) {
        table[reservation.expert] = 0;
        block.slot[reservation.expert] = kNoSlot;
        size.ownerBlock[reservation.slot] = size.ownerExpert[reservation.slot] = kNoSlot;
        size.populated[reservation.slot] = 0;
        try {
          size.recycling.free(reservation.slot);
        } catch (...) {
        }
        --counters.resident;
      }
      if (slotTrace) {
        try {
          slotTrace->eventNoexcept("\"kind\":\"candidate_publish_rejected\"");
        } catch (...) {
        }
      }
      continue;
    }
    size.populated[reservation.slot] = 1;
    if (reservation.use) ++reservation.use->predictorPublished;
    if (slotTrace) {
      try {
        std::ostringstream fields;
        fields << "\"kind\":\"candidate_slot_published\",\"block\":" << index << ",\"pool\":"
               << block.size << ",\"expert\":" << reservation.expert << ",\"slot\":" << reservation.slot
               << ",\"generation\":" << reservation.generation;
        slotTrace->eventNoexcept(fields.str());
      } catch (...) {
      }
    }
  }
}

void ExpertStore::Impl::releaseCandidateReservations(uint32_t index, bool discardUnpublished) noexcept {
  for (CandidateReservation &reservation : candidateReservations) {
    if (reservation.block != index || !reservation.lease.active()) continue;
    Size &size = sizes[blocks[reservation.block].size];
    if (slotTrace) {
      try {
        std::ostringstream fields;
        fields << "\"kind\":\"candidate_lease_release\",\"block\":" << reservation.block
               << ",\"expert\":" << reservation.expert << ",\"slot\":" << reservation.slot
               << ",\"generation\":" << reservation.generation;
        slotTrace->eventNoexcept(fields.str());
      } catch (...) {
      }
    }
    try {
      size.recycling.release(reservation.lease);
    } catch (...) {
    }
    if (discardUnpublished && !size.populated[reservation.slot] &&
        size.recycling.generationMatches(reservation.slot, reservation.generation) &&
        size.ownerBlock[reservation.slot] == index && size.ownerExpert[reservation.slot] == reservation.expert &&
        blocks[index].slot[reservation.expert] == reservation.slot) {
      static_cast<uint32_t *>(tables.contents())[uint64_t{index} * shape.experts + reservation.expert] = 0;
      blocks[index].slot[reservation.expert] = kNoSlot;
      size.ownerBlock[reservation.slot] = size.ownerExpert[reservation.slot] = kNoSlot;
      size.populated[reservation.slot] = 0;
      try {
        size.recycling.free(reservation.slot);
      } catch (...) {
      }
      --counters.resident;
    }
  }
  if (std::ranges::none_of(candidateReservations, [](const CandidateReservation &reservation) {
        return reservation.lease.active();
      }))
    candidateReservations.clear();
}

// Plans a read-ahead of block `index`'s experts `experts` (most likely
// first), which the step's `then` starts (startAhead).
void ExpertStore::Impl::planAhead(uint32_t index, std::span<const uint32_t> experts, ExpertStoreStats::Use &use,
                                  bool speculative, bool candidateAdmission, std::span<const uint32_t> deep,
                                  std::span<const uint32_t> blocks) {
  if (slotTrace) {
    std::ostringstream fields;
    fields << "\"kind\":\"read_ahead_plan\",\"source_route\":" << serial << ",\"block\":" << index
           << ",\"speculative\":" << (speculative ? "true" : "false")
           << ",\"candidate_admission\":" << (candidateAdmission ? "true" : "false") << ",\"experts\":[";
    for (size_t i = 0; i < experts.size(); ++i) {
      if (i) fields << ',';
      fields << experts[i];
    }
    fields << ']';
    slotTrace->event(fields.str());
  }
  plan.block = index;
  plan.reserve = 0;
  plan.speculative = speculative;
  plan.candidateAdmission = candidateAdmission;
  plan.experts.assign(experts.begin(), experts.end());
  if (!blocks.empty())
    plan.blocks.assign(blocks.begin(), blocks.end());
  else
    plan.blocks.clear();
  plan.deep.assign(plan.experts.size(), 0);
  for (size_t i = 0; i < plan.experts.size(); ++i)
    plan.deep[i] = std::find(deep.begin(), deep.end(), plan.experts[i]) != deep.end() ? 1 : 0;
  plan.use = &use;
}

// Once the GPU went on (readers that start reading as the step ends hold its
// release back: 35B decode on an M6, 30-60 us a step with four of them),
// retires the last read-ahead and reads the planned experts ahead, in that
// order, into the places the round just staged left free, as many as there
// are. A release forgets the plan. It runs after the step let the GPU go on,
// where a throw would outlive the command, so it does not throw: an error
// becomes the store's failure, which the next load reports.
void ExpertStore::Impl::startAhead() {
  std::lock_guard lock(mutex);
  startAheadLocked();
}

void ExpertStore::Impl::startAheadLocked() {
  if (plan.block == kNoSlot) return;
  const bool candidateAdmission = plan.candidateAdmission;
  try {
    if (carried.active) {
      // Keep what the last read-ahead read whole, if the plan still wants it.
      if (ahead.batch) {
        readers->stop(*ahead.batch);
        for (size_t at = 0; at < ahead.reads.groups.size(); ++at) {
          const Group &group = ahead.reads.groups[at];
          const auto [from, to] = ahead.pieceRanges[at];
          const size_t key = aheadKey(group.block, group.expert);
          if (group.count != 1 || ahead.counted[at] || key >= ahead.groupByExpert.size() ||
              ahead.groupByExpert[key] != static_cast<int32_t>(at) ||
              !ahead.batch->allSucceeded(from, to))
            continue;
          bool alreadyCarried = false;
          for (const auto &g : carried.groups) {
            if (g.block == group.block && g.expert == group.expert) {
              alreadyCarried = true;
              break;
            }
          }
          if (alreadyCarried) continue;
          countAhead(at, from, to, true);
          uint64_t bytes = 0;
          for (size_t piece = from; piece < to; ++piece)
            bytes += ahead.reads.pieces[piece].to - ahead.reads.pieces[piece].from;
          carried.groups.push_back(group);
          carried.bytes.push_back(bytes);
          carried.use = ahead.use;
        }
        carried.block = plan.block;
      }
    }
    retireAhead();
    if (carried.active) {
      // The places the round staged (repacked next) and the carried groups' are taken; the rest is free.
      std::ranges::fill(taken, uint8_t{0});
      for (const uint32_t place : carried.stagedPlaces) taken[place] = 1;
      for (const Group &group : carried.groups) taken[group.place] = 1;
      for (size_t i = 0; i < plan.experts.size();) {
        const uint32_t b = i < plan.blocks.size() ? plan.blocks[i] : plan.block;
        const uint32_t e = plan.experts[i];
        bool alreadyHeld = false;
        for (const Group &g : carried.groups) {
          if (g.block == b && g.expert == e) {
            alreadyHeld = true;
            break;
          }
        }
        if (alreadyHeld) {
          plan.experts.erase(plan.experts.begin() + i);
          if (!plan.blocks.empty()) plan.blocks.erase(plan.blocks.begin() + i);
          if (!plan.deep.empty()) plan.deep.erase(plan.deep.begin() + i);
        } else {
          ++i;
        }
      }
    }
    const bool speculative = std::exchange(plan.speculative, false);
    plan.candidateAdmission = false;
    if (speculative && readAheadPolicy.mode == ExpertReadAheadMode::Off) {
      plan.block = kNoSlot;
      plan.experts.clear();
      plan.use = nullptr;
      return;
    }
    // SPLASH_LOOKAHEAD_DEEP_INFLIGHT caps the depth >= 2 reads in flight at
    // once; depth 1 reads are never capped. A read over the cap is skipped.
    const uint32_t deepCap = lookaheadDeepInflightLimit();
    uint32_t deepStarted = 0;
    std::vector<uint8_t> deepFlags;
    deepFlags.reserve(plan.experts.size());
    uint32_t place = 0;
    uint32_t groupsStarted = 0;
    const uint32_t freePlaces = static_cast<uint32_t>(std::ranges::count(taken, uint8_t{0}));
    const uint32_t room = freePlaces > plan.reserve ? freePlaces - plan.reserve : 0;
    for (size_t entry = 0; entry < plan.experts.size() && groupsStarted < room; ++entry) {
      const uint32_t expert = plan.experts[entry];
      const uint32_t targetBlock = entry < plan.blocks.size() ? plan.blocks[entry] : plan.block;
      if (speculative && readAheadPolicy.mode == ExpertReadAheadMode::Bounded &&
          groupsStarted >= readAheadPolicy.maxSpeculativeGroups)
        break;
      const bool deep = entry < plan.deep.size() && plan.deep[entry];
      if (deep && deepInFlight + deepStarted >= deepCap) continue;
      while (place < places.count && taken[place]) ++place;
      if (place == places.count) break;
      // Expert after expert, so that the experts a round finds read whole
      // are the likeliest; a piece starts on a page and so ends on one.
      addGroup(ahead.reads, targetBlock, expert, 1, place++, places, kAheadPieceBytes, speculative);
      deepFlags.push_back(deep ? 1 : 0);
      if (deep) ++deepStarted;
      ++groupsStarted;
    }
    const uint32_t block = std::exchange(plan.block, kNoSlot);
    if (ahead.reads.groups.empty()) return;
    ahead.pieceRanges.clear();
    ahead.pieceRanges.reserve(ahead.reads.groups.size());
    size_t piece = 0;
    for (size_t groupIndex = 0; groupIndex < ahead.reads.groups.size(); ++groupIndex) {
      const Group &group = ahead.reads.groups[groupIndex];
      const size_t from = piece;
      while (piece < ahead.reads.pieces.size() && ahead.reads.pieces[piece].group == groupIndex) ++piece;
      ahead.pieceRanges.emplace_back(from, piece);
      for (uint32_t offset = 0; offset < group.count; ++offset) {
        const size_t key = aheadKey(group.block, group.expert + offset);
        if (key < ahead.groupByExpert.size())
          ahead.groupByExpert[key] = static_cast<int32_t>(groupIndex);
      }
    }
    ahead.block = block;
    ahead.speculative = speculative;
    ahead.candidateAdmission = candidateAdmission;
    ahead.use = plan.use;
    ahead.counted.assign(ahead.reads.groups.size(), 0);
    ahead.deep = std::move(deepFlags);
    const unsigned aheadReaders = static_cast<unsigned>(environmentUnsigned("SPLASH_AHEAD_READERS", kAheadReaders, 32));
    ahead.batch = readers->startScheduled(
        scheduledTasks(ahead.reads, speculative ? SsdReaders::Priority::Speculative : SsdReaders::Priority::Demand),
        [this, speculative](size_t task) {
          const Piece &piece = ahead.reads.pieces[task];
          readPiece(ahead.reads.groups[piece.group], piece, speculative);
        },
        aheadReaders, {}, collectServiceTiming);
    // Counted only once the batch runs: a batch that never started is
    // retired without countAhead, so it must not be counted here.
    deepInFlight += deepStarted;
    if (slotTrace) {
      for (const Group &group : ahead.reads.groups) {
        std::ostringstream fields;
        fields << "\"kind\":\"read_ahead_start\",\"source_route\":" << serial << ",\"block\":"
               << group.block << ",\"pool\":" << blocks[group.block].size << ",\"expert\":" << group.expert
               << ",\"speculative\":" << (speculative ? "true" : "false");
        slotTrace->event(fields.str());
      }
    }
    if (collectServiceTiming) {
      ExpertStoreStats::Use::ReadAheadTiming &timing =
          speculative ? ahead.use->speculativeAheadTiming : ahead.use->continuationAheadTiming;
      timing.groupsStarted += groupsStarted;
      timing.maxGroupsPerBatch = std::max<uint64_t>(timing.maxGroupsPerBatch, groupsStarted);
    }
  } catch (const std::exception &error) {
    plan.block = kNoSlot;
    plan.speculative = false;
    plan.candidateAdmission = false;
    if (candidateAdmission) {
      if (slotTrace) {
        std::ostringstream fields;
        fields << "\"kind\":\"candidate_prefetch_start_failed\",\"source_route\":" << serial
               << ",\"message\":\"" << error.what() << "\"";
        slotTrace->event(fields.str());
      }
    } else if (failure.empty()) {
      failure = std::string("reading experts ahead failed: ") + error.what();
    }
    publish();
  }
}

// Counts group `group` of the read-ahead, its pieces [from, to), which
// ended or were never taken, once: the bytes its readers read, and its
// expert if they read all of it.
void ExpertStore::Impl::countAhead(size_t group, size_t from, size_t to, bool consumed) {
  if (ahead.counted[group]) return;
  ahead.counted[group] = 1;
  // A depth >= 2 read ends here, whether it completed or was cancelled.
  if (group < ahead.deep.size() && ahead.deep[group]) {
    ahead.deep[group] = 0;
    if (deepInFlight) --deepInFlight;
  }
  const SsdReaders::Batch &batch = *ahead.batch;
  ExpertStoreStats::Use::ReadAheadTiming &timing =
      ahead.speculative ? ahead.use->speculativeAheadTiming : ahead.use->continuationAheadTiming;
  bool whole = true;
  for (size_t p = from; p < to; ++p) {
    const Piece &piece = ahead.reads.pieces[p];
    if (ssdReadSucceeded(batch, p)) {
      const uint64_t bytes = piece.to - piece.from;
      ahead.use->readBytes += bytes;
      ahead.use->prefetchReadBytes += bytes;
      (consumed ? ahead.use->usefulPrefetchBytes : ahead.use->unusedPrefetchBytes) += bytes;
      timing.readBytes += bytes;
      (consumed ? timing.usefulBytes : timing.unusedBytes) += bytes;
    }
    else whole = false;
  }
  ahead.use->readAhead += whole;
}

// Ends the read-ahead once its readers ended the pieces they took; what it
// read that no round counted counts in its use.
void ExpertStore::Impl::retireAhead() {
  if (ahead.batch) {
    const auto stopStarted = collectServiceTiming ? std::chrono::steady_clock::now()
                                                  : std::chrono::steady_clock::time_point{};
    readers->stop(*ahead.batch);
    if (collectServiceTiming && ahead.use) {
      const auto stopped = std::chrono::steady_clock::now();
      ExpertStoreStats::Use::ReadAheadTiming &timing =
          ahead.speculative ? ahead.use->speculativeAheadTiming : ahead.use->continuationAheadTiming;
      const SsdReaders::Timing batch = ahead.batch->timing();
      ++timing.batches;
      timing.tasks += batch.tasksStarted;
      timing.attempts += batch.attempts;
      timing.elapsedNanoseconds += batch.elapsedNanoseconds;
      timing.queuedNanoseconds += batch.queuedNanoseconds;
      timing.serviceNanoseconds += batch.serviceNanoseconds;
      timing.stopWaitNanoseconds += static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(stopped - stopStarted).count());
    }
    const std::vector<Piece> &pieces = ahead.reads.pieces;
    for (size_t piece = 0, end = 0; piece < pieces.size(); piece = end) {
      while (end < pieces.size() && pieces[end].group == pieces[piece].group) ++end;
      countAhead(pieces[piece].group, piece, end, false);
    }
    ahead.batch.reset();
  }
  ahead.speculative = false;
  ahead.candidateAdmission = false;
  for (const Group &group : ahead.reads.groups)
    for (uint32_t offset = 0; offset < group.count; ++offset) {
      const size_t key = aheadKey(group.block, group.expert + offset);
      if (key < ahead.groupByExpert.size()) ahead.groupByExpert[key] = -1;
    }
  ahead.pieceRanges.clear();
  ahead.reads.groups.clear();
  ahead.reads.pieces.clear();
  ahead.deep.clear();
  ahead.block = kNoSlot;
}

// Frees the slots of the experts a failed load had not repacked: those
// waiting and those its last round staged.
void ExpertStore::Impl::abandon() {
  if (pendingBlock == kNoSlot) return;
  Block &block = blocks[pendingBlock];
  Size &size = sizes[block.size];
  uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{pendingBlock} * shape.experts;
  for (const std::vector<std::pair<uint32_t, uint32_t>> *list : {&pending, &staged})
    for (const auto &[expert, slot] : *list) {
      waiting[expert] = 0;
      if (slot == kNoSlot || block.slot[expert] != slot) continue;
      block.slot[expert] = kNoSlot;
      table[expert] = 0;
      size.ownerBlock[slot] = size.ownerExpert[slot] = kNoSlot;
      size.populated[slot] = 0;
      size.recycling.free(slot);
      --counters.resident;
    }
  pending.clear();
  staged.clear();
  pendingBlock = kNoSlot;
}

// Reads every expert of each size of one block into its slot, expert e into
// slot e, through the staging, as many a command as it places.
void ExpertStore::Impl::fill() {
  for (uint32_t index = 0; index < blocks.size(); ++index) {
    if (streams(index)) continue;
    Block &block = blocks[index];
    Size &size = sizes[block.size];
    std::array<uint64_t, 3> nativeBytes;
    for (size_t z = 0; z < 3; ++z) nativeBytes[z] = size.layout[z].nativeBytes();
    const uint64_t count = std::min<uint64_t>(shape.experts, staging.sizeBytes() / Places(nativeBytes, 1).bytes());
    if (!count) throw std::invalid_argument("the expert staging holds less than one expert");
    const Places batch(nativeBytes, static_cast<uint32_t>(count));
    uint32_t *table = static_cast<uint32_t *>(tables.contents()) + uint64_t{index} * shape.experts;
    for (uint32_t expert = 0; expert < shape.experts; expert += batch.count) {
      const uint32_t experts = std::min(batch.count, shape.experts - expert);
      now.groups.clear();
      now.pieces.clear();
      const Group &group = addGroup(now, index, expert, experts, 0, batch, kLoadStepBytes);
      const std::shared_ptr<SsdReaders::Batch> demand = readers->startScheduled(
          scheduledTasks(now, SsdReaders::Priority::Demand),
          [&](size_t task) { readPiece(group, now.pieces[task], false); }, readers->readers());
      readers->finish(*demand);
      if (const std::exception_ptr failure = demand->failure()) std::rethrow_exception(failure);
      for (size_t task = 0; task < now.pieces.size(); ++task)
        if (!ssdReadSucceeded(*demand, task))
          throw std::runtime_error("an expert fill read expired or was cancelled before completion");
      for (const std::function<void()> &check : checks) check();
      auto *jobSlots = static_cast<uint32_t *>(jobs.contents());
      auto *jobSources = static_cast<uint64_t *>(sources.contents());
      for (uint32_t k = 0; k < experts; ++k) {
        const uint32_t slot = expert + k;
        jobSlots[k] = slot;
        for (uint32_t z = 0; z < 3; ++z) jobSources[3 * k + z] = expertAt(group, k, z);
        size.ownerBlock[slot] = index;
        size.ownerExpert[slot] = slot;
        size.populated[slot] = 0;
        block.slot[slot] = slot;
        table[slot] = slot;
      }
      auto *threadgroups = static_cast<uint32_t *>(grid.contents());
      threadgroups[0] = size.loadGroups;
      threadgroups[1] = experts;
      threadgroups[2] = 3;
      metal::CommandGraph graph;
      ops::MoE::addExpertLoad(graph, staging, size.arena, jobs, sources, size.load, experts,
                              metal::IndirectGrid{grid, 0});
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      for (uint32_t k = 0; k < experts; ++k) size.populated[expert + k] = 1;
    }
    counters.resident += shape.experts;
  }
}

// Leaves a copy of the counters and the failure for stats().
void ExpertStore::Impl::publish() {
  const std::lock_guard lock(statsMutex);
  published = counters;
  published.failure = failure;
}

void ExpertStore::Impl::tokenTableObserve(uint32_t index, uint32_t rows, std::span<const PartTiles> parts,
                                          const metal::MetalBuffer &verifyRows) {
  if (parts.size() != 1 || !parts.front().tokens || !parts.front().selected) return;
  const PartTiles &part = parts.front();
  const uint32_t routes = shape.routesPerToken();
  if (part.tokens.sizeBytes() < uint64_t{rows} * sizeof(uint32_t) ||
      part.selected.sizeBytes() < uint64_t{rows} * routes * sizeof(uint32_t))
    return;
  const auto *tokens = static_cast<const uint32_t *>(part.tokens.contents());
  const auto *selected = static_cast<const uint32_t *>(part.selected.contents());
  const auto *verified = verifyRows ? static_cast<const uint32_t *>(verifyRows.contents()) : nullptr;
  if (!tokens || !selected) return;
  ExpertStoreStats::TokenTable::Layer &layer = counters.tokenTable.perLayer[index];
  if (index == 0) tokenRows.clear();
  if (index == 0 || tokenRows.empty())
    for (uint32_t row = 0; row < rows; ++row) {
      if (verified && row % SPLASH_TARGET_VERIFY_ROWS >= verified[row / SPLASH_TARGET_VERIFY_ROWS]) continue;
      tokenRows.push_back(tokens[row]);
    }
  // The table scores before it learns this cycle's rows, as a prefetch would.
  tokenPredicted.clear();
  for (uint32_t row = 0; row < rows; ++row) {
    if (verified && row % SPLASH_TARGET_VERIFY_ROWS >= verified[row / SPLASH_TARGET_VERIFY_ROWS]) continue;
    tokenTable->predict(index, tokens[row], tokenPredicted);
  }
  uint64_t routed = 0, routedPredicted = 0, missed = 0, missedPredicted = 0;
  for (uint32_t row = 0; row < rows; ++row) {
    if (verified && row % SPLASH_TARGET_VERIFY_ROWS >= verified[row / SPLASH_TARGET_VERIFY_ROWS]) continue;
    for (uint32_t k = 0; k < shape.expertsPerToken; ++k) {
      const uint32_t expert = selected[uint64_t{row} * routes + k];
      if (expert < shape.experts) tokenRouted[expert] = 1;
    }
  }
  for (const uint32_t expert : tokenPredicted) tokenMark[expert] = 1;  // marks "predicted"
  for (uint32_t expert = 0; expert < shape.experts; ++expert) {
    if (!tokenRouted[expert]) continue;
    ++routed;
    const bool predicted = tokenMark[expert] != 0;
    routedPredicted += predicted;
    if (blocks[index].slot[expert] == kNoSlot) {
      ++missed;
      missedPredicted += predicted;
    }
  }
  for (const uint32_t expert : tokenIssued[index]) layer.issuedRouted += tokenRouted[expert] != 0;
  layer.issued += tokenIssued[index].size();
  tokenIssued[index].clear();
  uint64_t predictedRouted = 0;
  for (const uint32_t expert : tokenPredicted) {
    tokenMark[expert] = 0;
    predictedRouted += tokenRouted[expert] != 0;
  }
  ++layer.cycles;
  layer.predicted += tokenPredicted.size();
  layer.predictedRouted += predictedRouted;
  layer.routed += routed;
  layer.routedPredicted += routedPredicted;
  layer.missed += missed;
  layer.missedPredicted += missedPredicted;
  // Learn every live row's route: layers this early route on the token, so a
  // row a rejected draft token fed still teaches its token's experts.
  std::array<uint32_t, 16> experts{};
  for (uint32_t row = 0; row < rows; ++row) {
    if (verified && row % SPLASH_TARGET_VERIFY_ROWS >= verified[row / SPLASH_TARGET_VERIFY_ROWS]) continue;
    uint32_t count = 0;
    for (uint32_t k = 0; k < shape.expertsPerToken && count < experts.size(); ++k) {
      const uint32_t expert = selected[uint64_t{row} * routes + k];
      if (expert < shape.experts) experts[count++] = expert;
    }
    tokenTable->learn(index, tokens[row], experts.data(), count);
  }
  std::fill(tokenRouted.begin(), tokenRouted.end(), uint8_t{0});
  counters.tokenTable.evictions = tokenTable->evictions();
}

void ExpertStore::Impl::tokenCycleStart(const metal::MetalBuffer &tokens, const metal::MetalBuffer &verifyRows,
                                        uint32_t rows) {
  std::lock_guard lock(mutex);
  if (!failure.empty() || !tokenTable || released || !tokens || tokens.sizeBytes() < uint64_t{rows} * sizeof(uint32_t))
    return;
  const auto *ids = static_cast<const uint32_t *>(tokens.contents());
  const auto *verified = verifyRows ? static_cast<const uint32_t *>(verifyRows.contents()) : nullptr;
  if (!ids) return;
  tokenRows.clear();
  for (uint32_t row = 0; row < rows; ++row) {
    if (verified && row % SPLASH_TARGET_VERIFY_ROWS >= verified[row / SPLASH_TARGET_VERIFY_ROWS]) continue;
    tokenRows.push_back(ids[row]);
  }
  std::vector<uint32_t> experts;
  tokenTableSeed(0, std::max<size_t>(environmentUnsigned("SPLASH_EXPERT_PREFETCH_LIMIT", 6, 16), tokenTableLimit),
                 experts);
  if (experts.empty()) return;
  // The previous cycle's last round is long repacked: the staging is free.
  std::ranges::fill(taken, uint8_t{0});
  retireAhead();
  planAhead(0, experts, counters.uses[static_cast<size_t>(ops::MoePhase::Decode)], true, false);
  startAheadLocked();
}

void ExpertStore::addCycleStart(metal::CommandGraph &graph, const metal::MetalBuffer &tokens,
                                const metal::MetalBuffer &verifyRows, uint32_t rows) const {
  if (!impl_->tokenTable || !impl_->streams(0)) return;
  graph.host([owner = impl_, tokens, verifyRows, rows] { owner->tokenCycleStart(tokens, verifyRows, rows); });
}

void ExpertStore::Impl::tokenTableSeed(uint32_t block, size_t limit, std::vector<uint32_t> &experts) {
  if (!tokenTable || block >= tokenTableLayers || tokenRows.empty()) return;
  std::vector<uint32_t> predicted;
  for (const uint32_t token : tokenRows) tokenTable->predict(block, token, predicted);
  tokenIssued[block].clear();
  for (const uint32_t expert : predicted) {
    if (experts.size() >= limit) break;
    if (blocks[block].slot[expert] != kNoSlot) continue;
    experts.push_back(expert);
    tokenIssued[block].push_back(expert);
  }
}

void ExpertStore::Impl::load(uint32_t index, ops::MoePhase phase, uint32_t rows, bool predicted,
                             std::span<const PartTiles> parts, const std::shared_ptr<RoutedJob> &job,
                             uint32_t round, uint32_t rounds, const metal::MetalBuffer &verifyRows,
                             SubsetPlan *subset, uint32_t subsetIndex) {
  std::lock_guard lock(mutex);
  if (!job || job->owner.get() != this) throw std::logic_error("an expert load has no matching route job");
  // No job runs until the round's are staged; the last round's ran.
  static_cast<uint32_t *>(grid.contents())[1] = 0;
  if (!failure.empty()) throw std::runtime_error("expert store failed earlier: " + failure);
  ExpertStoreStats::Use &use = counters.uses[static_cast<size_t>(phase)];
  auto stepStart = std::chrono::steady_clock::now();
  try {
    carried.active = carryAhead() && subset && subset->longChunk;
    completeStaged();
    staged.clear();
    if (round == 0 && tokenTable && phase == ops::MoePhase::Decode && index < tokenTableLayers)
      tokenTableObserve(index, rows, parts, verifyRows);
    if (round == 0) {
      coldScorePending = false;
      coldScoreProducerBlock = kNoSlot;
      if (predicted && !parts.empty() && parts.front().capturePrediction) {
        std::vector<ops::MoeBuffers::TraceRow> rowContexts;
        for (const PartTiles &part : parts)
          rowContexts.insert(rowContexts.end(), part.rowContexts.begin(), part.rowContexts.end());
        const auto *scores = static_cast<const float *>(predictionScores.contents());
        const auto *predictedRoutes = static_cast<const uint32_t *>(predictionRoutes.contents());
        if (!scores || !predictedRoutes)
          throw std::runtime_error("expert predictor trace could not read completed early-router buffers");
        std::span<const uint32_t> verified;
        if (verifyRows) {
          const auto *rowsPerLane = static_cast<const uint32_t *>(verifyRows.contents());
          if (!rowsPerLane) throw std::runtime_error("expert predictor trace could not read verify rows");
          verified = {rowsPerLane, rows / SPLASH_TARGET_VERIFY_ROWS};
        }
        ops::MoE::tracePrediction(index, index + 1, shape, rows,
                                  {scores, uint64_t{rows} * shape.routerWidth()},
                                  {predictedRoutes, uint64_t{rows} * shape.routesPerToken()}, verified,
                                  rowContexts);
        predictionCandidates.clear();
        predictionRowActive.assign(rows, 1);
        if (!verified.empty()) {
          const auto *rowsPerLane = static_cast<const uint32_t *>(verifyRows.contents());
          for (uint32_t row = 0; row < rows; ++row)
            predictionRowActive[row] = row % SPLASH_TARGET_VERIFY_ROWS < rowsPerLane[row / SPLASH_TARGET_VERIFY_ROWS];
        }
        if (predictor) {
          const auto scoreStart = std::chrono::steady_clock::now();
          std::vector<std::vector<uint32_t>> candidates;
          candidates.reserve(rows);
          for (uint32_t row = 0; row < rows; ++row) {
            const std::span<const float> rowScores{scores + uint64_t{row} * shape.routerWidth(),
                                                   shape.routerWidth()};
            candidates.push_back(predictor->topCandidates(index + 1, rowScores));
          }
          const uint64_t scoreElapsed = static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - scoreStart)
                  .count());
          if (slotTrace)
            slotTrace->shadowPrediction(serial, index, index + 1, rowContexts, verified, candidates, scoreElapsed);
          if (predictorAdmissionEnabled) predictionCandidates = std::move(candidates);
        }
        if (coldScore && rows == ColdScorePredictor::kRows && shape.routerWidth() == shape.experts) {
          std::copy(scores, scores + uint64_t{rows} * shape.routerWidth(), coldScoreScores.begin());
          coldScorePending = true;
          coldScoreProducerBlock = index;
        }
      }
      if (const std::shared_ptr<RoutedJob> previous = activeJob.lock(); previous && previous != job) {
        // This host step follows the prior layer's routed GPU work, so its
        // slots can now be recycled. The callback still owns the old job;
        // marking it released makes its later destruction idempotent.
        if (!previous->abandoned) validateJob(*previous);
        releaseJob(*previous);
        discardAbandonedClaims(*previous);
      }
      activeJob = job;
      // A load whose later rounds did not run (its command failed) frees the
      // slots of the experts it had not staged; one that fails before it
      // routes frees none of the last load's (abandon).
      abandon();
      partTiles.clear();
      if (subset) {
        subsetTiles(*subset, subsetIndex, index, parts);
      } else {
        for (const PartTiles &part : parts) {
          const auto *counted = static_cast<const MoeTileCount *>(part.count.contents());
          const auto *descriptors = static_cast<const MoeTileDescriptor *>(part.descriptors.contents());
          const uint64_t bound = part.descriptors.sizeBytes() / sizeof(MoeTileDescriptor);
          if (!counted || !descriptors || counted->tiles > bound)
            throw std::runtime_error("a MoE block's tiles are out of bounds");
          partTiles.push_back({descriptors, counted->tiles});
        }
      }
      uint64_t request = 0, cycle = 0;
      if (!parts.empty() && !parts.front().rowContexts.empty()) {
        request = parts.front().rowContexts.front().requestId;
        cycle = parts.front().rowContexts.front().cycle;
      }
      if (lookaheadLog && lookaheadFor == index && !parts.empty()) {
        lookaheadCompare(index, rows, parts.front());
        lookaheadFor = kNoSlot;
      }
      lookaheadActive = lookaheadPartialMode() == LookaheadPartial::On && !parts.empty() && parts.front().lookahead;
      lookaheadDepthActive = lookaheadActive
                                 ? std::min<uint32_t>(lookaheadDepth(), blocks.size() - 1 - index)
                                 : 0;
      if (lookaheadActive) {
        // A single-lane step's chain computes its retained first row only.
        lookaheadRows = rows / SPLASH_TARGET_VERIFY_ROWS == 1
                            ? std::min(splash::model::lookaheadRows(), rows)
                            : rows;
        for (uint32_t depth = 0; depth < lookaheadDepthActive; ++depth) {
          // The slots this producer's dispatches write are marked unwritten
          // now, before they run.
          LookaheadSet &next = lookaheadSets[depth][(index + 1 + depth) % kLookaheadSlots];
          std::memset(next.routes.contents(), 0xFF, next.routes.sizeBytes());
          std::memset(next.weights.contents(), 0xFF, next.weights.sizeBytes());
        }
      }
      if (!parts.empty() && parts.front().lookahead) {
        lookaheadFor = index + 1;
        if (lookaheadLog) {
          const uint64_t count = uint64_t{rows} * shape.routesPerToken();
          const auto *base = static_cast<const uint32_t *>(predictionRoutes.contents());
          const auto *baseWeights = static_cast<const float *>(predictionWeights.contents());
          baselineRoutes.assign(base, base + count);
          baselineWeights.assign(baseWeights, baseWeights + count);
        }
      }
      stepStart = std::chrono::steady_clock::now();
      route(index, partTiles, phase, rows, request, cycle, use, *job);
      ++use.loads;
    } else if (pendingBlock != index || activeJob.lock() != job) {
      throw std::logic_error("an expert load's round follows another block's load");
    } else if (pending.empty()) {
      // An earlier round staged every expert, and the read-ahead of the next
      // block runs on.
      validateJob(*job);
      return;
    }
    validateJob(*job);
    // Stop unstarted guesses. stage() waits for the pieces of routed experts
    // already in flight and demand-reads any missing pieces itself.
    if (ahead.batch && !subset) readers->halt(*ahead.batch);
    earlyStarted = false;
    {
      static const bool earlyEnabled = [] {
        const char *value = std::getenv("SPLASH_EXPERT_EARLY_AHEAD");
        return value && std::string_view(value) == "1";
      }();
      if (earlyEnabled && predicted && phase == ops::MoePhase::Decode && index + 1 < blocks.size() &&
          round + 1 == rounds && readAheadPolicy.mode != ExpertReadAheadMode::Off && !coldScore &&
          !predictorAdmissionEnabled) {
        early.want = true;
        early.rows = rows;
        early.nextBlock = index + 1;
        early.verifyRows = verifyRows;
      }
    }
    const uint64_t ledgerIssued = e1ledger::enabled() ? e1ledger::nowNs() : 0;
    const uint64_t ledgerBytesBefore = use.readBytes;
    const auto stageStart = std::chrono::steady_clock::now();
    stage(index, roundPlaces(phase, routable(rows)), use);
    if (phase == ops::MoePhase::Prefill)
      e1ledger::load(index, ledgerIssued, e1ledger::enabled() ? e1ledger::nowNs() : 0,
                     use.readBytes - ledgerBytesBefore, staged.size(), subset ? subsetIndex : 0);
    if (subset && std::getenv("SPLASH_PREFILL_STEP_LOG")) {
      const auto done = std::chrono::steady_clock::now();
      std::fprintf(stderr, "[step] block=%u subset=%u pending=%zu staged=%zu route_ms=%.2f stage_ms=%.2f\n", index, subsetIndex,
                   pending.size(), staged.size(), std::chrono::duration<double, std::milli>(stageStart - stepStart).count(),
                   std::chrono::duration<double, std::milli>(done - stageStart).count());
    }
    early.want = false;
    early.verifyRows = {};
    if (slotTrace) {
      for (const auto &[expert, slot] : staged) {
        std::ostringstream fields;
        fields << "\"kind\":\"repack_submit\",\"route\":" << job->routeSerial << ",\"block\":"
               << index << ",\"pool\":" << blocks[index].size << ",\"expert\":" << expert
               << ",\"slot\":" << slot << ",\"generation\":"
               << sizes[blocks[index].size].recycling.generationAt(slot);
        slotTrace->event(fields.str());
      }
    }
    // The following repack dispatch reads the slot table and arena, so check
    // the immutable snapshot after staging and immediately before it runs.
    validateJob(*job);
    if (subset) {
      subsetFinish(*subset, subsetIndex, index, parts, use);
      publish();
      return;
    }
    // Once the round is staged, what comes next is read ahead while the GPU
    // repacks it: the load's experts still waiting, else the next block's
    // likely experts.
    if (earlyStarted) {
      // The next block's read-ahead already runs (started with the demand reads).
      if (!pending.empty()) throw std::logic_error("an early read-ahead started before the last round");
      publish();
      return;
    }
    ahead.block = kNoSlot;
    if (!pending.empty()) {
      if (round + 1 == rounds) throw std::logic_error("an expert load routes more experts than its rounds stage");
      std::vector<uint32_t> waitingExperts;
      for (const auto &entry : pending) waitingExperts.push_back(entry.first);
      planAhead(index, waitingExperts, use);
      return;
    }
    // A long chunk's next block is read ahead by the host step after its
    // last repack (readBlockAhead).
    const bool decode = phase == ops::MoePhase::Decode;
    const uint32_t nextBlock = (index + 1) % blocks.size();
    if (predicted || (decode && nextBlock == 0)) {
      if (!planColdScoreAdmissions(nextBlock, rows, verifyRows, use) &&
          !planCandidateAdmissions(nextBlock, use)) {
        const size_t maxPrefetch = environmentUnsigned("SPLASH_EXPERT_PREFETCH_LIMIT", 6, 16);
        std::vector<uint32_t> experts, deepExperts;
        if (oracleNextRoute(nextBlock, maxPrefetch, experts)) {
          // clairvoyant: the exact next route replaces the guess
        } else if (predicted && nextBlock == index + 1) {
          tokenTableSeed(nextBlock, std::max<size_t>(maxPrefetch, tokenTableLimit), experts);
          if (lookaheadActive) {
            appendLookahead(nextBlock, lookaheadRows ? lookaheadRows : rows, verifyRows, experts, deepExperts);
          } else {
            for (const uint32_t expert : predictedExperts(rows, verifyRows)) {
              if (blocks[nextBlock].slot[expert] == kNoSlot &&
                  std::find(experts.begin(), experts.end(), expert) == experts.end()) {
                if (experts.size() >= std::max<size_t>(maxPrefetch, tokenTable ? tokenTableLimit : 0)) break;
                experts.push_back(expert);
              }
            }
          }
        } else if (decode && nextBlock == 0 && nextBlock < recentRouted.size() && !tokenTable) {
          for (const uint32_t recent : recentRouted[0]) {
            if (blocks[0].slot[recent] == kNoSlot) {
              experts.push_back(recent);
              if (experts.size() >= maxPrefetch) break;
            }
          }
        }
        if (!experts.empty()) {
          planAhead(nextBlock, experts, use, true, candidateAdmissionEnabled, deepExperts);
        }
      }
    }
  } catch (const std::exception &error) {
    std::string message = error.what();
    try {
      if (pendingBlock != kNoSlot) releaseCandidateReservations(pendingBlock, true);
      abandonFailed(*job);
    } catch (const std::exception &cleanupError) {
      message += std::string("; slot cleanup failed: ") + cleanupError.what();
    }
    failure = std::move(message);
    publish();
    throw;
  }
  publish();
}

// Plans the subsets of block `index`'s command from the tiles of its steps
// (`full`, each sorted by expert): the routed experts that are resident, in
// chunks of the pool's slots (no claim is made for them), then those that are
// not, in chunks of plan.capacity. The residency is the cache's as the first
// subset's host step finds it, before the command claims any slot.
void ExpertStore::Impl::planSubsets(SubsetPlan &plan, uint32_t index,
                                    std::span<const std::span<const MoeTileDescriptor>> full) {
  const Block &block = blocks[index];
  const Size &size = sizes[block.size];
  std::vector<uint8_t> present(shape.experts, 0);
  for (const auto &tiles : full)
    for (const MoeTileDescriptor &tile : tiles)
      if (tile.expert < shape.experts) present[tile.expert] = 1;
  std::vector<uint32_t> resident, missing;
  for (uint32_t expert = 0; expert < shape.experts; ++expert) {
    if (!present[expert]) continue;
    (block.slot[expert] != kNoSlot ? resident : missing).push_back(expert);
  }
  plan.experts.clear();
  plan.residentSubsets = 0;
  const size_t residentChunk = std::max<uint32_t>(1, size.slots);
  for (size_t at = 0; at < resident.size(); at += residentChunk, ++plan.residentSubsets)
    plan.experts.emplace_back(resident.begin() + at, resident.begin() + std::min(resident.size(), at + residentChunk));
  for (size_t at = 0; at < missing.size(); at += plan.capacity)
    plan.experts.emplace_back(missing.begin() + at, missing.begin() + std::min<size_t>(missing.size(), at + plan.capacity));
  if (plan.experts.size() > plan.maximum)
    throw std::logic_error("an expert-major prefill block routes more subsets than its graph encodes");
  plan.subsetOf.assign(shape.experts, kNoSubset);
  for (size_t subset = 0; subset < plan.experts.size(); ++subset)
    for (const uint32_t expert : plan.experts[subset]) plan.subsetOf[expert] = static_cast<uint16_t>(subset);
  plan.planned = true;
}

// Fills partTiles with subset `subset`'s tiles of each step: copies, with the
// residency snapshot the grouping took replaced by the cache's now (an earlier
// subset's claims may have evicted an expert that was resident then).
void ExpertStore::Impl::subsetTiles(SubsetPlan &plan, uint32_t subset, uint32_t index,
                                    std::span<const PartTiles> parts) {
  std::vector<std::span<const MoeTileDescriptor>> full;
  for (const PartTiles &part : parts) {
    const auto *counted = static_cast<const MoeTileCount *>(part.count.contents());
    const auto *descriptors = static_cast<const MoeTileDescriptor *>(part.descriptors.contents());
    const uint64_t bound = part.descriptors.sizeBytes() / sizeof(MoeTileDescriptor);
    if (!counted || !descriptors || counted->tiles > bound)
      throw std::runtime_error("a MoE block's tiles are out of bounds");
    full.push_back({descriptors, counted->tiles});
  }
  if (!plan.planned) planSubsets(plan, index, full);
  plan.tiles.resize(parts.size());
  const Block &block = blocks[index];
  for (size_t part = 0; part < full.size(); ++part) {
    std::vector<MoeTileDescriptor> &out = plan.tiles[part];
    out.clear();
    for (const MoeTileDescriptor &tile : full[part]) {
      if (tile.expert >= shape.experts || plan.subsetOf[tile.expert] != subset) continue;
      out.push_back({tile.expert, tile.rows, block.slot[tile.expert] != kNoSlot ? 1u : 0u});
    }
    partTiles.push_back(out);
  }
}

// After subset `subset`'s experts are staged: tags the tiles it runs
// (ops::MoeTileExecutionSubsetBase + subset; the shared slices' with subset 0),
// and plans the read-ahead of what the next load reads: the next subset's
// missing experts, or, after the block's last subset of a long chunk, the next
// block's missing experts.
void ExpertStore::Impl::subsetFinish(SubsetPlan &plan, uint32_t subset, uint32_t index,
                                     std::span<const PartTiles> parts, ExpertStoreStats::Use &use) {
  for (size_t at = 0; at < parts.size(); ++at) {
    const PartTiles &part = parts[at];
    const auto *counted = static_cast<const MoeTileCount *>(part.count.contents());
    auto *descriptors = static_cast<MoeTileDescriptor *>(part.descriptors.contents());
    auto *list = static_cast<uint32_t *>(gatherLists.at(at).contents());
    uint32_t listed = 0;
    for (uint32_t tile = 0; tile < counted->tiles; ++tile) {
      MoeTileDescriptor &descriptor = descriptors[tile];
      if (descriptor.expert >= shape.experts ? subset == 0 : plan.subsetOf[descriptor.expert] == subset) {
        descriptor.resident = MoeTileExecutionSubsetBase + subset;
        list[listed++] = tile;
      }
    }
    // The gather launches the subset's tiles alone (moe_gather_rows_list).
    auto *grid = static_cast<uint32_t *>(gatherGrids.at(at).contents());
    grid[0] = listed;
    grid[1] = shape.hiddenSize / 256;
    grid[2] = 1;
    // spec ideas-25tps/52 T1: the passes' items, in the gather's tile order (an expert's tiles are consecutive, all
    // full but its last): under mode 2 a full tile and the next tile of its expert make one item.
    if (part.passMode) {
      auto *items = static_cast<uint32_t *>(part.passList.contents());
      uint32_t count = 0;
      for (uint32_t i = 0; i < listed;) {
        const uint32_t tile = list[i];
        const bool pair = part.passMode == 2 && i + 1 < listed && list[i + 1] == tile + 1 &&
                          descriptors[tile + 1].expert == descriptors[tile].expert && descriptors[tile].rows == 32;
        items[count++] = tile | (pair ? MOE_PASS_ITEM_PAIR : 0u);
        i += pair ? 2 : 1;
      }
      auto *passes = static_cast<MoeTileCount *>(part.passGrid.contents());
      *passes = MoeTileCount{count, {counted->gate_up_grid[0], count, 1}, {counted->down_grid[0], count, 1}};
    }
  }
  const Block &block = blocks[index];
  std::vector<uint32_t> next;
  std::vector<uint32_t> nextBlocks;
  uint32_t nextBlock = index;
  if (carried.active) {
    // The block's experts its later subsets load, in their order, then future blocks' missing experts:
    // as many as the free places hold are read, and kept across the plans (startAheadLocked).
    for (size_t later = subset + 1; later < plan.experts.size(); ++later)
      for (const uint32_t expert : plan.experts[later])
        if (block.slot[expert] == kNoSlot) {
          next.push_back(expert);
          nextBlocks.push_back(index);
        }
    const uint32_t horizon = prefillLookaheadLayers();
    for (uint32_t step = 1; step <= horizon; ++step) {
      const uint32_t futureBlock = index + step;
      if (futureBlock >= blocks.size() || !streams(futureBlock)) break;
      if (prefillLiveLast() && futureBlock + 1 == blocks.size()) break;
      for (const uint32_t expert : everyExpert) {
        if (blocks[futureBlock].slot[expert] == kNoSlot) {
          bool alreadyCarried = false;
          for (const auto &g : carried.groups) {
            if (g.block == futureBlock && g.expert == expert) {
              alreadyCarried = true;
              break;
            }
          }
          if (!alreadyCarried) {
            next.push_back(expert);
            nextBlocks.push_back(futureBlock);
          }
        }
      }
    }
    // Not speculative: a long command routes nearly every expert of every block.
    planAhead(nextBlocks.empty() ? index : nextBlocks.front(), next, use, false, false, {}, nextBlocks);
    return;
  }
  if (deepAhead() && subset + 1 < plan.experts.size()) {
    // Read ahead as far as the staging's free places go, once, and keep it: a later subset consumes what the
    // reads left in the places, which stay taken (stage); plan again only when none of the experts the
    // later subsets route has a group left in the read-ahead.
    bool covered = false;
    std::vector<uint32_t> rest;
    for (size_t later = subset + 1; later < plan.experts.size(); ++later)
      for (const uint32_t expert : plan.experts[later]) {
        if (block.slot[expert] != kNoSlot) continue;
        rest.push_back(expert);
        const size_t key = aheadKey(index, expert);
        covered |= ahead.batch && ahead.block == index && key < ahead.groupByExpert.size() &&
                   ahead.groupByExpert[key] >= 0;
      }
    if (covered || rest.empty()) return;
    planAhead(index, rest, use, false);
    this->plan.reserve = plan.capacity;
    return;
  }
  if (subset + 1 < plan.experts.size()) {
    // The resident subset stages nothing, so a read-ahead of this block that
    // the previous block's last subset started stays for the first missing one.
    if (subset + 1 == plan.residentSubsets && ahead.batch && ahead.block == index) return;
    for (const uint32_t expert : plan.experts[subset + 1])
      if (block.slot[expert] == kNoSlot) next.push_back(expert);
  } else if (plan.longChunk && index + 1 < blocks.size() && streams(index + 1)) {
    nextBlock = index + 1;
    for (const uint32_t expert : everyExpert)
      if (blocks[nextBlock].slot[expert] == kNoSlot) next.push_back(expert);
  }
  // An empty plan still retires the read-ahead a subset ago: its places are
  // free for the reads of the next stage, which must not find stale groups.
  planAhead(nextBlock, next, use, nextBlock != index);
  if (deepAhead()) this->plan.reserve = plan.capacity;
}

void ExpertStore::Impl::readBlockAhead(uint32_t index, ops::MoePhase phase) {
  std::lock_guard lock(mutex);
  if (!failure.empty()) throw std::runtime_error("expert store failed earlier: " + failure);
  // The GPU repacked the load's last round: no place is taken.
  std::ranges::fill(taken, uint8_t{0});
  std::vector<uint32_t> experts;
  for (const uint32_t expert : everyExpert)
    if (blocks[index].slot[expert] == kNoSlot) experts.push_back(expert);
  planAhead(index, experts, counters.uses[static_cast<size_t>(phase)], true);
}

ExpertStore::ExpertStore(metal::MetalBackend &backend, StreamedBlocks streamed, ops::MoeShape shape,
                         ExpertStoreOptions options)
    : impl_(std::make_shared<Impl>(backend, shape, makeGeometry(streamed, shape, options), std::move(options.readers),
                                   options.replacementPolicy, options.readAheadPolicy, options.executionMode,
                                   options.collectServiceTiming, options.decodeHostStepGpuAwake)) {
  Impl &impl = *impl_;
  impl.resolvePacked(streamed);
  const Geometry &geometry = impl.geometry;
  if (!options.memoryBytes || !impl.readers) throw std::invalid_argument("invalid expert store");
  impl.candidateAdmissionEnabled = !environmentFlag("SPLASH_EXPERT_PREFETCH_DISABLE");
  if (const char *layers = std::getenv("SPLASH_EXPERT_TOKEN_TABLE"); layers && *layers && std::string_view(layers) != "0") {
    const uint32_t covered = static_cast<uint32_t>(
        environmentUnsigned("SPLASH_EXPERT_TOKEN_TABLE", 0, ExpertStoreStats::TokenTable::kMaxLayers));
    const uint32_t entries = static_cast<uint32_t>(environmentUnsigned("SPLASH_EXPERT_TOKEN_TABLE_ENTRIES", 1024, 1 << 20));
    const uint32_t permille = static_cast<uint32_t>(
        environmentUnsigned("SPLASH_EXPERT_TOKEN_TABLE_PERMILLE", 600, 1000));
    impl.tokenTableLayers = covered;
    impl.tokenTable = std::make_unique<TokenExpertTable>(covered, entries, permille);
    impl.tokenIssued.assign(covered, {});
    impl.tokenTableLimit = environmentUnsigned("SPLASH_EXPERT_TOKEN_TABLE_LIMIT", 10, 32);
    impl.tokenRouted.assign(shape.experts, 0);
    impl.tokenMark.assign(shape.experts, 0);
    impl.counters.tokenTable.enabled = true;
    impl.counters.tokenTable.layers = covered;
    impl.counters.tokenTable.entriesPerLayer = impl.tokenTable->entriesPerLayer();
    impl.counters.tokenTable.permille = permille;
    impl.counters.tokenTable.bytes = impl.tokenTable->bytes();
  }
  impl.predictorAdmissionEnabled = environmentFlag("SPLASH_EXPERT_PREDICTOR_ADMISSION");
  if (const char *path = std::getenv("SPLASH_EXPERT_ORACLE_ROUTES"); path && *path) {
    impl.oracle = ExpertOracle::loadFile(path);
    impl.oraclePrefetch = environmentFlag("SPLASH_EXPERT_ORACLE_PREFETCH");
    impl.oraclePrefetchAll = environmentFlag("SPLASH_EXPERT_ORACLE_PREFETCH_ALL");
    impl.oracleEvict = environmentFlag("SPLASH_EXPERT_ORACLE_EVICT");
    if (impl.oracleEvict && impl.replacementPolicy == ExpertCachePolicy::Arc)
      throw std::invalid_argument("SPLASH_EXPERT_ORACLE_EVICT needs SPLASH_EXPERT_CACHE_POLICY=lru or lrfu");
    std::fprintf(stderr, "[expert-oracle] loaded %llu decode routes over %u blocks prefetch=%d all=%d evict=%d\n",
                 static_cast<unsigned long long>(impl.oracle->loaded()), impl.oracle->blocks(),
                 impl.oraclePrefetch, impl.oraclePrefetchAll, impl.oracleEvict);
  }
  if (impl.predictorAdmissionEnabled) {
    impl.predictorAdmissionExperts = static_cast<uint32_t>(environmentUnsigned(
        "SPLASH_EXPERT_PREDICTOR_ADMISSION_EXPERTS", 8, std::min<uint64_t>(shape.experts, 128)));
    impl.predictorAdmissionBytes = environmentUnsigned("SPLASH_EXPERT_PREDICTOR_ADMISSION_BYTES", 256ull << 20,
                                                       4ull << 30);
    if (streamed.targetSourceIdentity.empty())
      throw std::invalid_argument("active expert predictor requires a loaded target source identity");
  }
  impl.files = std::move(streamed.sources);
  impl.checks = std::move(streamed.checks);
  for (uint32_t block = 0; block < streamed.blocks.size(); ++block)
    impl.blocks.push_back(
        {.experts = std::move(streamed.blocks[block]), .slot = std::vector<uint32_t>(shape.experts, kNoSlot)});
  const uint32_t blocks = static_cast<uint32_t>(impl.blocks.size());
  impl.recentRouted.resize(blocks);
  impl.ahead.groupByExpert.assign(size_t{blocks} * shape.experts, -1);
  const char *predictorDirectory = std::getenv("SPLASH_EXPERT_PREDICTOR_SHADOW_DIR");
  if (impl.predictorAdmissionEnabled && (!predictorDirectory || !*predictorDirectory))
    throw std::invalid_argument("SPLASH_EXPERT_PREDICTOR_ADMISSION requires predictor checkpoints");
  if (predictorDirectory && *predictorDirectory) {
    const char *quantText = std::getenv("SPLASH_EXPERT_PREDICTOR_SHADOW_QUANT");
    const uint8_t activeQuant = streamed.targetQuant;
    if (activeQuant != 1 && activeQuant != 2)
      throw std::invalid_argument("predictor target quant is unsupported or absent from GGUF metadata");
    if (quantText && *quantText) {
      const uint8_t declaredQuant = std::string_view(quantText) == "IQ2_XS"
                                        ? 1
                                        : std::string_view(quantText) == "Q2_0" ? 2 : 0;
      if (!declaredQuant || declaredQuant != activeQuant)
        throw std::invalid_argument("predictor quant label differs from the loaded expert GGUF format");
    }
    impl.predictor = ExpertPredictor::fromEnvironment(shape.experts, shape.expertsPerToken, blocks, activeQuant,
                                                      streamed.targetSourceIdentity,
                                                      impl.predictorAdmissionEnabled);
    const auto &identity = impl.predictor->identity();
    std::ostringstream fields;
    fields << "\"kind\":\"predictor_loaded\",\"quant\":\""
           << (identity.quant == 1 ? "IQ2_XS" : "Q2_0") << "\",\"experts\":" << identity.experts
           << ",\"top_k\":" << identity.topK << ",\"blocks\":" << identity.blocks
           << ",\"fanout\":" << impl.predictor->fanout() << ",\"checkpoint_bytes\":"
           << impl.predictor->loadedBytes() << ",\"parameter_bytes\":" << impl.predictor->parameterBytes()
           << ",\"training_identity_sha256\":\""
           << hexDigest(identity.trainingIdentity) << "\",\"target_source_identity_sha256\":\""
           << hexDigest(identity.targetSourceIdentity) << "\"";
    if (impl.slotTrace) impl.slotTrace->event(fields.str());
  }
  if (std::getenv("SPLASH_EXPERT_COLD_SCORE_CHECKPOINT")) {
    impl.coldScore = ColdScorePredictor::fromEnvironment(shape.experts, blocks, ColdScorePredictor::kRows,
                                                        streamed.targetSourceIdentity);
    if (impl.coldScore) {
      impl.coldScoreAdmissionEnabled = true;
      impl.coldScoreExperts = static_cast<uint32_t>(environmentUnsigned(
          "SPLASH_EXPERT_COLD_SCORE_EXPERTS", 12, ColdScorePredictor::kMaximumNominations));
      impl.coldScoreBytes = environmentUnsigned("SPLASH_EXPERT_COLD_SCORE_BYTES", 256ull << 20, 4ull << 30);
      const uint32_t width = shape.routerWidth();
      impl.coldScoreScores.resize(uint64_t{ColdScorePredictor::kRows} * width);
      impl.coldScoreEligible.assign(shape.experts, 0);
      impl.coldScoreResident.assign(shape.experts, 0);
      impl.coldScoreInFlight.assign(shape.experts, 0);
      impl.coldScorePlan.assign(shape.experts, 0);
      const auto &identity = impl.coldScore->identity();
      std::ostringstream fields;
      fields << "\"kind\":\"cold_score_loaded\",\"checkpoint_sha256\":\""
             << hexDigest(identity.checkpointSha256) << "\",\"target_source_identity_sha256\":\""
             << hexDigest(identity.targetSourceIdentity) << "\",\"alpha\":" << impl.coldScore->alpha()
             << ",\"threshold\":" << ColdScorePredictor::kThreshold << ",\"rows\":" << identity.rows
             << ",\"experts\":" << identity.experts << ",\"blocks\":" << identity.blocks
             << ",\"checkpoint_bytes\":" << impl.coldScore->loadedBytes();
      if (impl.slotTrace) impl.slotTrace->event(fields.str());
    }
  }
  const uint64_t largest = options.bufferBytes && options.bufferBytes < backend.capabilities().maxBufferLengthBytes
                               ? options.bufferBytes
                               : backend.capabilities().maxBufferLengthBytes;
  const ExpertStoreCapacityPlan capacity =
      capacityPlanOf(geometry, shape, blocks, options.memoryBytes, largest, true);
  impl.isolateBlocks = capacity.blockIsolation;
  impl.bufferCapBytes = largest;
  impl.capacityBytes = impl.loadCapacityBytes = capacity.memoryBytes;
  impl.counters.loadCapacityBytes = capacity.memoryBytes;
  impl.loadMinimumSlots = 0;
  for (const ExpertStoreCapacityPool &pool : capacity.pools)
    if (pool.streams && pool.slots > 0)
      impl.loadMinimumSlots = impl.loadMinimumSlots ? std::min<uint64_t>(impl.loadMinimumSlots, pool.slots) : pool.slots;
  impl.sizes.reserve(capacity.pools.size());
  for (const ExpertStoreCapacityPool &pool : capacity.pools) {
    for (uint32_t block : pool.blocks) impl.blocks[block].size = pool.id;
    impl.sizes.push_back({.layout = geometry.layouts[pool.layoutId],
                          .blocks = static_cast<uint32_t>(pool.blocks.size()),
                          .streams = pool.streams,
                          .slots = pool.slots});
  }
  for (uint32_t index = 0; index < impl.sizes.size(); ++index) {
    Impl::Size &size = impl.sizes[index];
    uint64_t region = 0;
    for (size_t z = 0; z < 3; ++z) {
      const ProjectionLayout &projection = size.layout[z];
      for (size_t plane = 0; plane < 3; ++plane) {
        size.regions[z][plane] = region;
        region += alignWeightOffset(uint64_t{size.slots} * projection.planes[plane]);
      }
      size.load.projections[z] = {projection.format,
                                  static_cast<uint32_t>(projection.rows),
                                  static_cast<uint32_t>(projection.columns),
                                  static_cast<uint32_t>(projection.rowBytes),
                                  {size.regions[z][0], size.regions[z][1], size.regions[z][2]},
                                  {projection.planes[0], projection.planes[1], projection.planes[2]}};
    }
    size.loadGroups = ops::MoE::expertLoadGroups(size.load);
    size.arena = backend.allocateBuffer(region, metal::BufferStorage::Shared,
                                        "experts/arena-" + std::to_string(index));
    impl.arenaTotal += region;
    size.recycling = SlotRecycler(size.slots, impl.replacementPolicy, impl.lrfuHalfLife,
                                  size.blocks * impl.shape.experts);
    impl.armOracleEviction(size.recycling);
    size.ownerBlock.assign(size.slots, kNoSlot);
    size.ownerExpert.assign(size.slots, kNoSlot);
    size.populated.assign(size.slots, 0);
  }
  impl.places = stagingOf(geometry, shape);
  impl.taken.assign(impl.places.count, 0);
  impl.staging = backend.allocateBuffer(impl.places.bytes(), metal::BufferStorage::Shared, "experts/staging");
  const uint64_t tableBytes = uint64_t{shape.experts} * impl.blocks.size() * sizeof(uint32_t);
  impl.tables = backend.allocateBuffer(tableBytes, metal::BufferStorage::Shared, "experts/slot-tables");
  std::memset(impl.tables.contents(), 0, tableBytes);
  const auto predictionBuffer = [&](uint64_t perRow, const char *label) {
    return backend.allocateBuffer(uint64_t{kCycleRows} * perRow * sizeof(float),
                                  metal::BufferStorage::Shared, label);
  };
  impl.predictionScores = predictionBuffer(shape.routerWidth(), "experts/prediction-scores");
  impl.predictionRoutes = predictionBuffer(shape.routesPerToken(), "experts/prediction-routes");
  impl.predictionWeights = predictionBuffer(shape.routesPerToken(), "experts/prediction-weights");
  if (lookaheadPartialMode() != LookaheadPartial::Off) {
    for (uint32_t depth = 0; depth < lookaheadDepth(); ++depth)
      for (Impl::LookaheadSet &set : impl.lookaheadSets[depth]) {
        set.scores = predictionBuffer(shape.routerWidth(), "experts/lookahead-scores");
        set.routes = predictionBuffer(shape.routesPerToken(), "experts/lookahead-routes");
        set.weights = predictionBuffer(shape.routesPerToken(), "experts/lookahead-weights");
        std::memset(set.routes.contents(), 0xFF, set.routes.sizeBytes());
        std::memset(set.weights.contents(), 0xFF, set.weights.sizeBytes());
      }
    impl.lookaheadLog = lookaheadPartialMode() == LookaheadPartial::Log ||
                        environmentUnsigned("SPLASH_LOOKAHEAD_PARTIAL_LOG", 0, 1) == 1;
  }
  impl.predictionSum.assign(shape.experts, -1);
  impl.everyExpert.resize(shape.experts);
  for (uint32_t expert = 0; expert < shape.experts; ++expert) impl.everyExpert[expert] = expert;
  impl.jobs = backend.allocateBuffer(uint64_t{shape.experts} * sizeof(uint32_t), metal::BufferStorage::Shared,
                                     "experts/jobs");
  impl.sources = backend.allocateBuffer(uint64_t{shape.experts} * 3 * sizeof(uint64_t), metal::BufferStorage::Shared,
                                        "experts/sources");
  impl.grid = backend.allocateBuffer(4 * sizeof(uint32_t), metal::BufferStorage::Shared, "experts/grid");
  std::memset(impl.grid.contents(), 0, 4 * sizeof(uint32_t));
  impl.routedIn.assign(shape.experts, 0);
  impl.waiting.assign(shape.experts, 0);
  impl.counters.arenaBytes = impl.arenaTotal;
  impl.counters.stagingBytes = impl.staging.sizeBytes();
  impl.counters.replacementPolicy = impl.replacementPolicy;
  impl.counters.readAheadPolicy = impl.readAheadPolicy;
  impl.counters.serviceTimingEnabled = impl.collectServiceTiming;
  for (uint32_t poolId = 0; poolId < impl.sizes.size(); ++poolId) {
    const Impl::Size &size = impl.sizes[poolId];
    impl.counters.slots += size.slots;
    impl.counters.experts += uint64_t{size.blocks} * shape.experts;
    ExpertStoreStats::CachePool pool{
        .id = poolId,
        .formats = {size.layout[0].format, size.layout[1].format, size.layout[2].format},
        .hidden = shape.hiddenSize,
        .expertIntermediate = shape.expertIntermediateSize,
        .expertsPerBlock = shape.experts,
        .slots = size.slots,
        .arenaBytes = arenaBytes(size.layout, size.slots),
        .streams = size.streams};
    for (uint32_t block = 0; block < impl.blocks.size(); ++block)
      if (impl.blocks[block].size == poolId) pool.blocks.push_back(block);
    if (pool.blocks.size() != size.blocks)
      throw std::logic_error("expert cache pool block membership is inconsistent");
    if (impl.slotTrace) {
      std::ostringstream fields;
      fields << "\"kind\":\"pool_init\",\"pool\":" << poolId << ",\"slots\":" << size.slots
             << ",\"arena_bytes\":" << pool.arenaBytes << ",\"blocks\":[";
      for (size_t block = 0; block < pool.blocks.size(); ++block) {
        if (block) fields << ',';
        fields << pool.blocks[block];
      }
      fields << ']';
      impl.slotTrace->event(fields.str());
    }
    impl.counters.cachePools.push_back(std::move(pool));
  }
  const auto fillTraceStarted = loadtrace::start();
  impl.fill();
  loadtrace::phaseSince("expert_slot_fill", fillTraceStarted);
  impl.publish();
}

ExpertStore::~ExpertStore() = default;

void ExpertStore::bind(uint32_t block, ops::BlockMoeWeights &weights) {
  Impl &impl = *impl_;
  Impl::Block &streamed = impl.blocks.at(block);
  streamed.router = weights.router;
  streamed.scalarGate = weights.sharedScalarGate;
  streamed.bound = &weights;
  impl.bindBlock(block, *this);
}

void ExpertStore::Impl::bindBlock(uint32_t block, ExpertStore &store) {
  Block &streamed = blocks.at(block);
  ops::BlockMoeWeights &weights = *streamed.bound;
  const Size &size = sizes[streamed.size];
  ops::BlockExpertProjection *const projections[] = {&weights.gate, &weights.up, &weights.down};
  for (size_t z = 0; z < 3; ++z) {
    const ProjectionLayout &projection = size.layout[z];
    const auto plane = [&](size_t index) {
      const uint64_t bytes = uint64_t{size.slots} * projection.planes[index];
      return bytes ? backend.view(size.arena, size.regions[z][index], bytes) : metal::MetalBuffer{};
    };
    projections[z]->routed =
        ops::QuantizedSegment::planes(projection.format, static_cast<uint32_t>(size.slots * projection.rows),
                                      static_cast<uint32_t>(projection.columns), plane(0), plane(1), plane(2));
  }
  weights.slotTable = backend.view(tables, uint64_t{block} * shape.experts * sizeof(uint32_t),
                                   uint64_t{shape.experts} * sizeof(uint32_t));
  weights.slots = size.slots;
  // The experts of a size of one block stay in their slots: nothing loads
  // them.
  weights.stream = streams(block) ? &store : nullptr;
  weights.streamBlock = block;
}

void ExpertStore::addLoad(metal::CommandGraph &graph, std::span<const ops::MoeLoadPart> parts,
                          uint32_t block) const {
  const Impl &impl = *impl_;
  const Impl::Size &size = impl.sizes[impl.blocks.at(block).size];
  const ops::MoeShape shape = impl.shape;
  if (parts.empty()) throw std::invalid_argument("an expert load serves no step");
  if (!impl.streams(block)) throw std::invalid_argument("a block of a size of one block does not load");
  const ops::MoePhase phase = parts.front().plan->phase();
  const bool predicted = phase == ops::MoePhase::Decode && block + 1 < impl.blocks.size() &&
                        impl.streams(block + 1);
  const bool tracePredictions = impl.tracePredictions && predicted;
  uint32_t rows = 0;
  // SPLASH_LOOKAHEAD_PARTIAL: a decode step whose next block streams too and
  // whose target gave the next block's front half.
  const bool lookahead = lookaheadPartialMode() != LookaheadPartial::Off && predicted && parts.size() == 1 &&
                         impl.executionMode == ops::MoeStreamExecution::ResidentSplitOverlap &&
                         static_cast<bool>(parts.front().buffers->lookahead);
  std::vector<Impl::PartTiles> tiles;
  tiles.reserve(parts.size());
  for (const ops::MoeLoadPart &part : parts) {
    if (part.plan->phase() != phase) throw std::invalid_argument("an expert load's steps differ in phase");
    rows += part.plan->rows();
    Impl::PartTiles partTiles{part.buffers->scratch.tileDescriptors, part.buffers->scratch.tileCount, {},
                              tracePredictions || static_cast<bool>(impl.predictor) ||
                                  static_cast<bool>(impl.coldScore),
                              part.buffers->scratch.selectedExperts, part.buffers->inputTokens, {}, false, {}, {}, 0};
    if (tracePredictions || impl.slotTrace || impl.predictor || impl.coldScore)
      partTiles.rowContexts.assign(part.buffers->traceRows.begin(), part.buffers->traceRows.end());
    partTiles.selected = part.buffers->scratch.selectedExperts;
    partTiles.verifyRows = part.buffers->verifyRows;
    partTiles.lookahead = lookahead;
    tiles.push_back(std::move(partTiles));
  }
  if (impl.isolateBlocks && phase == ops::MoePhase::Decode &&
      rows > model::maximumDecodeRowsForExpertPolicy(
                 model::kIsolatedMaximumBatchWidth,
                 ExecutionLimits::targetVerifyRows)) {
    throw std::invalid_argument("decode rows exceed isolated expert store capacity");
  }
  const uint64_t routable = impl.routable(rows);
  if (impl.executionMode != ops::MoeStreamExecution::FullAfterLoad)
    for (const ops::MoeLoadPart &part : parts)
      if (!part.weights || part.weights->stream != this || part.weights->streamBlock != block)
        throw std::invalid_argument("a resident split has no matching block weights");
  const uint64_t perRound = impl.roundPlaces(phase, routable);
  const uint32_t rounds = static_cast<uint32_t>((routable + perRound - 1) / perRound);
  auto job = std::make_shared<Impl::RoutedJob>(impl_);
  job->refs.reserve(static_cast<size_t>(routable));
  job->leases.reserve(static_cast<size_t>(routable));
  // A decode step's load predicts the next block's routes, when its experts
  // stream: that block's routing of this block's input.
  if (predicted) {
    if (parts.size() != 1) throw std::invalid_argument("a decode load serves one step");
    const Impl::Block &next = impl.blocks[block + 1];
    ops::MoE::addRoutes(graph, parts.front().buffers->input, next.router, next.scalarGate, impl.predictionScores,
                        impl.predictionRoutes, impl.predictionWeights, rows, shape,
                        parts.front().plan->configuration().ggufRouterTile);
  }
  // A decode step's loads keep the GPU awake: they come about every
  // millisecond and most end within one, about as long as an idle GPU takes
  // to come back to full speed; a prefill chunk's read for tens of ms.
  const metal::HostStepGpu gpu = phase == ops::MoePhase::Decode && impl.decodeHostStepGpuAwake
                                     ? metal::HostStepGpu::Awake
                                     : metal::HostStepGpu::Idle;
  const auto timed = [impl = impl_, phase, block](const metal::HostStepTiming &timing) {
    if (phase == ops::MoePhase::Prefill)
      e1ledger::wait(block, timing.pickupSeconds, timing.workSeconds, timing.resumeSeconds,
                     timing.gpuBeforeEndSeconds, timing.gpuAfterStartSeconds, timing.hostTimingValid);
    Impl::StepTimes &times = impl->stepTimes[static_cast<size_t>(phase)];
    const auto nanoseconds = [](double seconds) { return uint64_t(seconds * 1e9); };
    times.pickup.add(nanoseconds(timing.pickupSeconds));
    times.work.add(nanoseconds(timing.workSeconds));
    times.resume.add(nanoseconds(timing.resumeSeconds));
  };
  // Each step's read-ahead starts once the GPU went on (startAhead).
  const auto startAhead = [impl = impl_] { impl->startAhead(); };
  const metal::MetalBuffer verifyRows = predicted ? parts.front().buffers->verifyRows : metal::MetalBuffer{};
  for (uint32_t round = 0; round < rounds; ++round) {
    if (round == 0 && impl.executionMode == ops::MoeStreamExecution::ResidentSplitOverlap) {
      graph.hostDeferred(
          [impl = impl_, job, block, phase, rows, predicted, tiles, round, rounds, verifyRows] {
            impl->load(block, phase, rows, predicted, tiles, job, round, rounds, verifyRows);
          },
          timed, gpu, startAhead);
      for (const ops::MoeLoadPart &part : parts)
        ops::MoE::addRoutedResident(graph, *part.buffers, *part.weights, *part.plan);
      if (lookahead) {
        // The resident experts' output, carried through the next block's front
        // half and router while the reads run (provisional values only).
        const ops::MoeLoadPart &part = parts.front();
        ops::MoE::addRoutedResidentOutput(graph, *part.buffers, *part.weights, *part.plan);
        part.buffers->residentDownDone = lookaheadReuseDown();
        const ops::MoeLookahead chain = part.buffers->lookahead(graph);
        for (uint32_t depth = 0; depth < chain.count; ++depth) {
          const uint32_t demand = block + 1 + depth;
          if (demand >= impl.blocks.size() || !chain.inputs[depth]) break;
          const Impl::Block &next = impl.blocks[demand];
          const Impl::LookaheadSet &set = impl.lookaheadSets[depth][demand % Impl::kLookaheadSlots];
          ops::MoE::addRoutes(graph, chain.inputs[depth], next.router, next.scalarGate, set.scores, set.routes,
                              set.weights, chain.rows, shape, part.plan->configuration().ggufRouterTile);
        }
      }
      graph.resume();
    } else {
      graph.host(
          [impl = impl_, job, block, phase, rows, predicted, tiles, round, rounds, verifyRows] {
            impl->load(block, phase, rows, predicted, tiles, job, round, rounds, verifyRows);
          },
          timed, gpu, startAhead);
    }
    ops::MoE::addExpertLoad(graph, impl.staging, size.arena, impl.jobs, impl.sources, size.load,
                            static_cast<uint32_t>(std::min<uint64_t>(routable, impl.places.count)),
                            metal::IndirectGrid{impl.grid, 0});
  }
  if (impl.executionMode == ops::MoeStreamExecution::ResidentSplitSerial)
    for (const ops::MoeLoadPart &part : parts)
      ops::MoE::addRoutedResident(graph, *part.buffers, *part.weights, *part.plan);
  // A long chunk routes nearly every expert of the next block too: once the
  // GPU has repacked the last round, the next block's experts are read ahead
  // into the whole staging, while the GPU runs this block's experts and the
  // next block's mixing, as many as the next load would otherwise read
  // with the GPU waiting.
  if (impl.longChunk(phase, rows) && block + 1 < impl.blocks.size() && impl.streams(block + 1))
    graph.host([impl = impl_, block, phase] { impl->readBlockAhead(block + 1, phase); }, timed,
               metal::HostStepGpu::Idle, startAhead);
}

// spec ideas-25tps/49. SPLASH_PREFILL_EXPERT_MAJOR=1: a prefill block's routed
// work runs in subsets of experts (Impl::SubsetPlan), whatever its rows, so a
// command may have more rows than a pool has slots for its routes.
bool ExpertStore::addSubsetLoads(metal::CommandGraph &graph, std::span<const ops::MoeLoadPart> parts,
                                 uint32_t block) const {
  static const bool enabled = [] {
    const char *value = std::getenv("SPLASH_PREFILL_EXPERT_MAJOR");
    return !value || std::string_view(value) != "0";
  }();
  if (!enabled || parts.empty() || parts.front().plan->phase() != ops::MoePhase::Prefill) return false;
  const Impl &impl = *impl_;
  if (!impl.streams(block)) return false;
  const Impl::Size &size = impl.sizes[impl.blocks.at(block).size];
  uint32_t rows = 0;
  std::vector<Impl::PartTiles> tiles;
  tiles.reserve(parts.size());
  for (const ops::MoeLoadPart &part : parts) {
    if (part.plan->phase() != ops::MoePhase::Prefill) throw std::invalid_argument("an expert load's steps differ in phase");
    if (!part.weights || part.weights->stream != this || part.weights->streamBlock != block)
      throw std::invalid_argument("a subset load has no matching block weights");
    rows += part.plan->rows();
    Impl::PartTiles partTiles{part.buffers->scratch.tileDescriptors, part.buffers->scratch.tileCount, {}, false,
                              part.buffers->scratch.selectedExperts, part.buffers->inputTokens, {}, false, {}, {}, 0};
    tiles.push_back(std::move(partTiles));
  }
  {
    Impl &mutableImpl = *impl_;
    for (size_t at = 0; at < parts.size(); ++at) {
      const uint64_t listBytes = uint64_t{parts[at].plan->maximumTiles()} * sizeof(uint32_t);
      if (mutableImpl.gatherLists.size() <= at) {
        mutableImpl.gatherLists.resize(at + 1);
        mutableImpl.gatherGrids.resize(at + 1);
        mutableImpl.passLists.resize(at + 1);
        mutableImpl.passGrids.resize(at + 1);
      }
      if (mutableImpl.gatherLists[at].sizeBytes() < listBytes)
        mutableImpl.gatherLists[at] = impl.backend.allocateBuffer(listBytes, metal::BufferStorage::Shared, "experts/gather-list");
      if (!mutableImpl.gatherGrids[at])
        mutableImpl.gatherGrids[at] = impl.backend.allocateBuffer(16, metal::BufferStorage::Shared, "experts/gather-grid");
      tiles[at].passMode = ops::MoE::listedPassMode(*parts[at].plan);
      if (tiles[at].passMode) {
        if (mutableImpl.passLists[at].sizeBytes() < listBytes)
          mutableImpl.passLists[at] = impl.backend.allocateBuffer(listBytes, metal::BufferStorage::Shared, "experts/pass-list");
        if (!mutableImpl.passGrids[at])
          mutableImpl.passGrids[at] =
              impl.backend.allocateBuffer(sizeof(MoeTileCount), metal::BufferStorage::Shared, "experts/pass-grid");
        tiles[at].passList = mutableImpl.passLists[at];
        tiles[at].passGrid = mutableImpl.passGrids[at];
      }
    }
  }
  const uint64_t routable = impl.routable(rows);
  auto plan = std::make_shared<Impl::SubsetPlan>();
  plan->capacity = std::max<uint32_t>(1, std::min<uint32_t>(impl.roundPlaces(ops::MoePhase::Prefill, routable), size.slots));
  plan->maximum = 1 + static_cast<uint32_t>((routable + plan->capacity - 1) / plan->capacity);
  plan->longChunk = impl.longChunk(ops::MoePhase::Prefill, rows);
  // SPLASH_PREFILL_CARRY_AHEAD: one empty subset more, whose host step finds the last subset repacked.
  if (carryAhead() && plan->longChunk) ++plan->maximum;
  const auto timed = [impl = impl_, block](const metal::HostStepTiming &timing) {
    e1ledger::wait(block, timing.pickupSeconds, timing.workSeconds, timing.resumeSeconds,
                   timing.gpuBeforeEndSeconds, timing.gpuAfterStartSeconds, timing.hostTimingValid);
    Impl::StepTimes &times = impl->stepTimes[static_cast<size_t>(ops::MoePhase::Prefill)];
    const auto nanoseconds = [](double seconds) { return uint64_t(seconds * 1e9); };
    times.pickup.add(nanoseconds(timing.pickupSeconds));
    times.work.add(nanoseconds(timing.workSeconds));
    times.resume.add(nanoseconds(timing.resumeSeconds));
  };
  const auto startAhead = [impl = impl_] { impl->startAhead(); };
  for (uint32_t subset = 0; subset < plan->maximum; ++subset) {
    auto job = std::make_shared<Impl::RoutedJob>(impl_);
    job->refs.reserve(plan->capacity);
    job->leases.reserve(plan->capacity);
    graph.host(
        [impl = impl_, job, block, rows, tiles, plan, subset] {
          impl->load(block, ops::MoePhase::Prefill, rows, false, tiles, job, 0, 1, {}, plan.get(), subset);
        },
        timed, metal::HostStepGpu::Idle, startAhead);
    ops::MoE::addExpertLoad(graph, impl.staging, size.arena, impl.jobs, impl.sources, size.load,
                            static_cast<uint32_t>(std::min<uint64_t>(routable, impl.places.count)),
                            metal::IndirectGrid{impl.grid, 0});
    for (size_t at = 0; at < parts.size(); ++at)
      ops::MoE::addRoutedSubset(graph, *parts[at].buffers, *parts[at].weights, *parts[at].plan, subset,
                                impl.gatherLists[at], impl.gatherGrids[at],
                                tiles[at].passMode ? &tiles[at].passList : nullptr,
                                tiles[at].passMode ? &tiles[at].passGrid : nullptr);
  }
  // The ordered combine of each step follows in its own routed work (QwenTarget::addPrefillExperts): steps share
  // the scratch their combines write their blocks' output to (Qwen4Scratch::branch).
  return true;
}

void ExpertStore::addPrefetch(metal::CommandGraph &graph, uint32_t block) const {
  const Impl &impl = *impl_;
  if (!impl.candidateAdmissionEnabled || block == 0 || block >= impl.blocks.size() ||
      !impl.streams(block))
    return;
  const Impl::Size &size = impl.sizes[impl.blocks[block].size];
  graph.host([owner = impl_, block] { owner->prepareCandidatePrefetch(block); }, {},
             metal::HostStepGpu::Awake);
  // The count is written by the preceding host step into the indirect grid;
  // zero candidates issue an empty dispatch and preserve the native route.
  ops::MoE::addExpertLoad(graph, impl.staging, size.arena, impl.jobs, impl.sources, size.load, 1,
                          metal::IndirectGrid{impl.grid, 0});
  graph.host([owner = impl_, block] { owner->publishCandidatePrefetch(block); }, {},
             metal::HostStepGpu::Awake);
}

ops::MoeStreamExecution ExpertStore::executionMode() const noexcept { return impl_->executionMode; }

ExpertStoreStats ExpertStore::stats() const {
  ExpertStoreStats result;
  {
    const std::lock_guard lock(impl_->statsMutex);
    result = impl_->published;
  }
  if (impl_->oracle) {
    result.oracleEnabled = true;
    result.oracleRoutesLoaded = impl_->oracle->loaded();
    result.oracleMismatches = impl_->oracle->mismatches();
    result.oracleExhausted = impl_->oracle->exhausted();
  }
  for (size_t use = 0; use < impl_->stepTimes.size(); ++use) {
    const Impl::StepTimes &times = impl_->stepTimes[use];
    result.uses[use].pickup = times.pickup.snapshot();
    result.uses[use].work = times.work.snapshot();
    result.uses[use].resume = times.resume.snapshot();
  }
  return result;
}

uint64_t ExpertStore::arenaAllocatedBytes() const noexcept {
  uint64_t bytes = 0;
  for (const Impl::Size &size : impl_->sizes) {
    const uint64_t allocated = size.arena.allocatedBytes();
    if (allocated > std::numeric_limits<uint64_t>::max() - bytes)
      return std::numeric_limits<uint64_t>::max();
    bytes += allocated;
  }
  return bytes;
}

bool ExpertStore::released() const noexcept { return impl_->released; }

void ExpertStore::release() {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.released) return;
  impl.quiesce();
  for (Impl::Block &block : impl.blocks) std::ranges::fill(block.slot, kNoSlot);
  impl.pending.clear();
  impl.staged.clear();
  std::ranges::fill(impl.waiting, uint8_t{0});
  impl.pendingBlock = kNoSlot;
  std::memset(impl.tables.contents(), 0, impl.tables.sizeBytes());
  for (Impl::Size &size : impl.sizes) {
    impl.backend.releaseMemory(size.arena);
    std::ranges::fill(size.ownerBlock, kNoSlot);
    std::ranges::fill(size.ownerExpert, kNoSlot);
    std::ranges::fill(size.populated, uint8_t{0});
    size.recycling.reset();
  }
  impl.backend.releaseMemory(impl.staging);
  impl.counters.resident = 0;
  impl.released = true;
  impl.publish();
}

void ExpertStore::Impl::quiesce() {
  if (const std::shared_ptr<RoutedJob> job = activeJob.lock()) {
    releaseJob(*job);
    discardAbandonedClaims(*job);
  }
  activeJob.reset();
  for (uint32_t block = 0; block < blocks.size(); ++block) releaseCandidateReservations(block);
  // A read-ahead in flight writes into memory a release or resize replaces:
  // its readers end the pieces they took, and it is forgotten.
  retireAhead();
  carried.clear();
  carried.stagedPlaces.clear();
  ahead.block = plan.block = kNoSlot;
}

bool ExpertStore::restore(const metal::AllocationAdmission &admit) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!impl.released) throw std::logic_error("expert memory is not released");
  uint64_t bytes = impl.staging.sizeBytes();
  for (const Impl::Size &size : impl.sizes) bytes += size.arena.sizeBytes();
  std::vector<const metal::MetalBuffer *> restored;
  const metal::AllocationResult admitted = admit(bytes, [&] {
    try {
      for (const Impl::Size &size : impl.sizes) {
        impl.backend.restoreMemory(size.arena);
        restored.push_back(&size.arena);
      }
      impl.backend.restoreMemory(impl.staging);
    } catch (const metal::MetalAllocationError &) {
      // A buffer the driver refused leaves them all released.
      for (const metal::MetalBuffer *buffer : restored) impl.backend.releaseMemory(*buffer);
      throw;
    }
  });
  if (!admitted)
    throw metal::MetalAllocationError(std::string("unable to restore the expert arena: ") +
                                          metal::allocationFailureName(admitted.failure),
                                      admitted.failure);
  impl.released = false;
  impl.fill();
  impl.publish();
  return true;
}

uint64_t ExpertStore::capacityBytes() const noexcept { return impl_->capacityBytes; }

uint64_t ExpertStore::growthAllocationBytes(uint64_t memoryBytes) const {
  std::lock_guard lock(impl_->mutex);
  const Impl &impl = *impl_;
  if (memoryBytes <= impl.capacityBytes) return 0;
  const ExpertStoreCapacityPlan capacity =
      capacityPlanOf(impl.geometry, impl.shape,
                     static_cast<uint32_t>(impl.blocks.size()), memoryBytes,
                     impl.bufferCapBytes);
  uint64_t targetBytes = stagingOf(impl.geometry, impl.shape).bytes();
  for (const ExpertStoreCapacityPool &pool : capacity.pools) {
    const uint64_t bytes = arenaBytes(impl.geometry.layouts[pool.layoutId],
                                      pool.slots);
    if (bytes > std::numeric_limits<uint64_t>::max() - targetBytes)
      throw std::overflow_error("expert growth allocation size overflowed");
    targetBytes += bytes;
  }
  const uint64_t stagingBytes = impl.staging.sizeBytes();
  if (stagingBytes > std::numeric_limits<uint64_t>::max() - impl.arenaTotal)
    throw std::overflow_error("current expert allocation size overflowed");
  const uint64_t currentBytes = impl.arenaTotal + stagingBytes;
  return targetBytes > currentBytes ? targetBytes - currentBytes : 0;
}

uint64_t ExpertStore::loadCapacityBytes() const noexcept { return impl_->loadCapacityBytes; }

uint64_t ExpertStore::loadMinimumSlots() const noexcept { return impl_->loadMinimumSlots; }

bool ExpertStore::grow(uint64_t memoryBytes, const metal::AllocationAdmission &admit) {
  return rebuild(memoryBytes, admit, false);
}

bool ExpertStore::shrinkTo(uint64_t memoryBytes, const metal::AllocationAdmission &admit) {
  return rebuild(memoryBytes, admit, true);
}

bool ExpertStore::rebuild(uint64_t memoryBytes, const metal::AllocationAdmission &admit, bool shrinking) {
  const auto started = std::chrono::steady_clock::now();
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (!impl.released) throw std::logic_error("expert memory is not released");
  if (shrinking ? memoryBytes >= impl.capacityBytes : memoryBytes <= impl.capacityBytes) return false;
  const uint32_t blocks = static_cast<uint32_t>(impl.blocks.size());
  if (!blocks) throw std::invalid_argument("expert store has no blocks to grow");
  const ExpertStoreCapacityPlan capacity =
      capacityPlanOf(impl.geometry, impl.shape, blocks, memoryBytes, impl.bufferCapBytes, !shrinking);
  // The admission covers every buffer the growth allocates, the staging the
  // store gives back with the arenas included.
  uint64_t bytes = stagingOf(impl.geometry, impl.shape).bytes();
  for (const ExpertStoreCapacityPool &pool : capacity.pools)
    bytes += arenaBytes(impl.geometry.layouts[pool.layoutId], pool.slots);
  std::vector<Impl::Size> sizes;
  Places places;
  metal::MetalBuffer staging;
  std::vector<uint8_t> taken;
  uint64_t arenaTotal = 0;
  const metal::AllocationResult admitted = admit(bytes, [&] {
    sizes.reserve(capacity.pools.size());
    for (const ExpertStoreCapacityPool &pool : capacity.pools) {
      Impl::Size size{.layout = impl.geometry.layouts[pool.layoutId],
                      .blocks = static_cast<uint32_t>(pool.blocks.size()),
                      .streams = pool.streams,
                      .slots = pool.slots};
      uint64_t region = 0;
      for (size_t z = 0; z < 3; ++z) {
        const ProjectionLayout &projection = size.layout[z];
        for (size_t plane = 0; plane < 3; ++plane) {
          size.regions[z][plane] = region;
          region += alignWeightOffset(uint64_t{size.slots} * projection.planes[plane]);
        }
        size.load.projections[z] = {projection.format,
                                    static_cast<uint32_t>(projection.rows),
                                    static_cast<uint32_t>(projection.columns),
                                    static_cast<uint32_t>(projection.rowBytes),
                                    {size.regions[z][0], size.regions[z][1], size.regions[z][2]},
                                    {projection.planes[0], projection.planes[1], projection.planes[2]}};
      }
      size.loadGroups = ops::MoE::expertLoadGroups(size.load);
      size.arena = impl.backend.allocateBuffer(region, metal::BufferStorage::Shared,
                                               "experts/arena-" + std::to_string(sizes.size()));
      arenaTotal += region;
      size.recycling = SlotRecycler(size.slots, impl.replacementPolicy, impl.lrfuHalfLife,
                                  size.blocks * impl.shape.experts);
      impl.armOracleEviction(size.recycling);
      size.ownerBlock.assign(size.slots, kNoSlot);
      size.ownerExpert.assign(size.slots, kNoSlot);
      size.populated.assign(size.slots, 0);
      sizes.push_back(std::move(size));
    }
    places = stagingOf(impl.geometry, impl.shape);
    taken.assign(places.count, 0);
    staging = impl.backend.allocateBuffer(places.bytes(), metal::BufferStorage::Shared, "experts/staging");
  });
  if (!admitted) {
    for (Impl::Size &size : sizes) impl.backend.releaseMemory(size.arena);
    if (staging.sizeBytes()) impl.backend.releaseMemory(staging);
    throw metal::MetalAllocationError(std::string("unable to grow the expert arena: ") +
                                          metal::allocationFailureName(admitted.failure),
                                      admitted.failure);
  }
  for (const ExpertStoreCapacityPool &pool : capacity.pools)
    for (uint32_t block : pool.blocks) impl.blocks[block].size = pool.id;
  impl.sizes = std::move(sizes);
  impl.places = std::move(places);
  impl.staging = std::move(staging);
  impl.taken = std::move(taken);
  impl.arenaTotal = arenaTotal;
  impl.capacityBytes = capacity.memoryBytes;
  impl.isolateBlocks = capacity.blockIsolation;
  // The new buffers are now installed and live. If rebinding or filling below
  // fails, callers must propagate the error; restore() is only valid for the
  // pre-commit state where the old buffers remain released.
  impl.released = false;
  impl.counters.arenaBytes = impl.arenaTotal;
  impl.counters.stagingBytes = impl.staging.sizeBytes();
  impl.counters.resident = 0;
  impl.counters.slots = 0;
  impl.counters.experts = 0;
  impl.counters.cachePools.clear();
  for (uint32_t poolId = 0; poolId < impl.sizes.size(); ++poolId) {
    const Impl::Size &size = impl.sizes[poolId];
    impl.counters.slots += size.slots;
    impl.counters.experts += uint64_t{size.blocks} * impl.shape.experts;
    ExpertStoreStats::CachePool pool{
        .id = poolId,
        .formats = {size.layout[0].format, size.layout[1].format, size.layout[2].format},
        .hidden = impl.shape.hiddenSize,
        .expertIntermediate = impl.shape.expertIntermediateSize,
        .expertsPerBlock = impl.shape.experts,
        .slots = size.slots,
        .arenaBytes = arenaBytes(size.layout, size.slots),
        .streams = size.streams};
    for (uint32_t block = 0; block < impl.blocks.size(); ++block)
      if (impl.blocks[block].size == poolId) pool.blocks.push_back(block);
    if (pool.blocks.size() != size.blocks)
      throw std::logic_error("expert cache pool block membership is inconsistent");
    impl.counters.cachePools.push_back(std::move(pool));
  }
  // A bound block's weights point into the arena just replaced.
  for (uint32_t block = 0; block < impl.blocks.size(); ++block)
    if (impl.blocks[block].bound) impl.bindBlock(block, *this);
  impl.fill();
  const double milliseconds =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  (shrinking ? impl.counters.prefillShrinks : impl.counters.decodeGrows) += 1;
  (shrinking ? impl.counters.lastShrinkMs : impl.counters.lastGrowMs) = milliseconds;
  impl.publish();
  return true;
}

bool ExpertStore::growResident(uint64_t memoryBytes, const metal::AllocationAdmission &admit) {
  return resizeResident(memoryBytes, admit, false);
}

bool ExpertStore::shrinkResident(uint64_t memoryBytes, const metal::AllocationAdmission &admit) {
  return resizeResident(memoryBytes, admit, true);
}

bool ExpertStore::resizeResident(uint64_t memoryBytes, const metal::AllocationAdmission &admit, bool shrinking) {
  const auto started = std::chrono::steady_clock::now();
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.released) throw std::logic_error("expert memory is released");
  if (shrinking ? memoryBytes >= impl.capacityBytes : memoryBytes <= impl.capacityBytes) return false;
  const uint32_t blocks = static_cast<uint32_t>(impl.blocks.size());
  if (!blocks) return false;
  const ExpertStoreCapacityPlan capacity =
      capacityPlanOf(impl.geometry, impl.shape, blocks, memoryBytes, impl.bufferCapBytes, !shrinking);
  // The same pools over the same blocks, each with at least (at most, when
  // shrinking) its slots; otherwise a resident resize is not defined and the
  // caller rebuilds.
  if (capacity.blockIsolation != impl.isolateBlocks || capacity.pools.size() != impl.sizes.size()) return false;
  for (size_t index = 0; index < capacity.pools.size(); ++index) {
    const ExpertStoreCapacityPool &pool = capacity.pools[index];
    const Impl::Size &size = impl.sizes[index];
    if (pool.streams != size.streams || pool.blocks.size() != size.blocks ||
        arenaBytes(impl.geometry.layouts[pool.layoutId], 1) != arenaBytes(size.layout, 1) ||
        (shrinking ? pool.slots > size.slots : pool.slots < size.slots) ||
        (pool.slots != size.slots && !size.streams))
      return false;
    for (uint32_t block : pool.blocks)
      if (impl.blocks[block].size != pool.id) return false;
  }
  impl.quiesce();
  // Nothing is in flight: an expert still waiting or staged gives its slot up.
  impl.abandon();
  std::ranges::fill(impl.waiting, uint8_t{0});
  // One pool is reallocated at a time and its old arena returned before the
  // next, so the transient above the net change is one arena.
  uint64_t transient = 0, target = 0, current = 0;
  for (size_t index = 0; index < capacity.pools.size(); ++index) {
    const uint64_t oldBytes = impl.sizes[index].arena.sizeBytes();
    const uint64_t newBytes = capacity.pools[index].slots == impl.sizes[index].slots
                                  ? oldBytes
                                  : arenaBytes(impl.geometry.layouts[capacity.pools[index].layoutId],
                                               capacity.pools[index].slots);
    current += oldBytes;
    target += newBytes;
    if (newBytes != oldBytes) transient = std::max(transient, shrinking ? newBytes : oldBytes);
  }
  const uint64_t request = (shrinking ? 0 : target - current) + transient;
  uint64_t droppedResident = 0;
  const metal::AllocationResult admitted = admit(request, [&] {
    for (size_t index = 0; index < capacity.pools.size(); ++index) {
      Impl::Size &size = impl.sizes[index];
      const uint32_t slots = capacity.pools[index].slots;
      if (slots == size.slots) continue;
      const uint32_t oldSlots = size.slots, kept = std::min(oldSlots, slots);
      e1ledger::pool(static_cast<uint32_t>(index), oldSlots, slots);
      Impl::Size next{.layout = size.layout, .blocks = size.blocks, .streams = size.streams, .slots = slots};
      uint64_t region = 0;
      for (size_t z = 0; z < 3; ++z) {
        const ProjectionLayout &projection = next.layout[z];
        for (size_t plane = 0; plane < 3; ++plane) {
          next.regions[z][plane] = region;
          region += alignWeightOffset(uint64_t{slots} * projection.planes[plane]);
        }
        next.load.projections[z] = {projection.format,
                                    static_cast<uint32_t>(projection.rows),
                                    static_cast<uint32_t>(projection.columns),
                                    static_cast<uint32_t>(projection.rowBytes),
                                    {next.regions[z][0], next.regions[z][1], next.regions[z][2]},
                                    {projection.planes[0], projection.planes[1], projection.planes[2]}};
      }
      next.loadGroups = ops::MoE::expertLoadGroups(next.load);
      metal::MetalBuffer arena = impl.backend.allocateBuffer(region, metal::BufferStorage::Shared,
                                                             "experts/arena-" + std::to_string(index));
      // The slots kept move plane by plane: slot s of a plane is at
      // s * planeBytes whatever the slot count.
      // spec ideas-25tps/52: the planes copy on several threads (a lend copies ~7 GB, ~0.43 s on one thread).
      std::vector<std::tuple<char *, const char *, uint64_t>> copies;
      std::vector<metal::MetalBackend::BufferCopy> gpuCopies;
      for (size_t z = 0; z < 3; ++z)
        for (size_t plane = 0; plane < 3; ++plane) {
          const uint64_t bytes = uint64_t{kept} * next.layout[z].planes[plane];
          if (bytes) {
            copies.emplace_back(static_cast<char *>(arena.contents()) + next.regions[z][plane],
                                static_cast<const char *>(size.arena.contents()) + size.regions[z][plane], bytes);
            gpuCopies.push_back({&arena, next.regions[z][plane], &size.arena, size.regions[z][plane], bytes});
          }
        }
      // spec ideas-25tps/52 T7, 54 T1, 55 default ON: SPLASH_RESIZE_GPU_COPY=1 copies on the GPU's blit engine (~7 GB: ~0.45 s on 8 CPU
      // threads), when no command is in flight; otherwise on the CPU.
      static const bool gpuCopy = [] {
        const char *value = std::getenv("SPLASH_RESIZE_GPU_COPY");
        return !value || std::string_view(value) != "0";
      }();
      if (gpuCopy && !impl.backend.commandInFlight()) impl.backend.copyBuffers(gpuCopies);
      else parallelCopy(copies);
      // Slots past the new count give their experts up.
      uint64_t dropped = 0;
      for (uint32_t slot = slots; slot < oldSlots; ++slot) {
        const uint32_t owner = size.ownerBlock[slot], expert = size.ownerExpert[slot];
        if (owner == kNoSlot) continue;
        Impl::Block &block = impl.blocks[owner];
        if (block.slot[expert] == slot) {
          block.slot[expert] = kNoSlot;
          static_cast<uint32_t *>(impl.tables.contents())[uint64_t{owner} * impl.shape.experts + expert] = 0;
        }
        ++dropped;
      }
      size.recycling.resize(slots);
      size.ownerBlock.resize(slots, kNoSlot);
      size.ownerExpert.resize(slots, kNoSlot);
      size.populated.resize(slots, 0);
      impl.counters.resident -= dropped;
      droppedResident += dropped;
      impl.arenaTotal = impl.arenaTotal - size.arena.sizeBytes() + arena.sizeBytes();
      impl.counters.slots = impl.counters.slots - oldSlots + slots;
      impl.counters.cachePools[index].slots = slots;
      impl.counters.cachePools[index].arenaBytes = arenaBytes(size.layout, slots);
      metal::MetalBuffer old = std::move(size.arena);
      next.recycling = std::move(size.recycling);
      next.ownerBlock = std::move(size.ownerBlock);
      next.ownerExpert = std::move(size.ownerExpert);
      next.populated = std::move(size.populated);
      next.arena = std::move(arena);
      size = std::move(next);
      // The pool's bound blocks point at the new arena before the old one
      // goes back.
      for (uint32_t block = 0; block < blocks; ++block)
        if (impl.blocks[block].size == index && impl.blocks[block].bound) impl.bindBlock(block, *this);
      impl.backend.releaseMemory(old);
    }
  });
  if (!admitted)
    throw metal::MetalAllocationError(std::string("unable to resize the expert arena: ") +
                                          metal::allocationFailureName(admitted.failure),
                                      admitted.failure);
  impl.capacityBytes = capacity.memoryBytes;
  impl.counters.arenaBytes = impl.arenaTotal;
  const double milliseconds =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  (shrinking ? impl.counters.prefillShrinks : impl.counters.decodeGrows) += 1;
  (shrinking ? impl.counters.lastShrinkMs : impl.counters.lastGrowMs) = milliseconds;
  if (std::getenv("SPLASH_EXPERT_GROW_LOG"))
    std::fprintf(stderr, "[grow] resident %s kept=%llu dropped=%llu capacity=%llu ms=%.1f\n",
                 shrinking ? "shrink" : "grow", (unsigned long long)impl.counters.resident,
                 (unsigned long long)droppedResident, (unsigned long long)impl.capacityBytes, milliseconds);
  impl.publish();
  return true;
}

// Gives each pool the slots `slotsPerPool` names (streaming pools only), as resizeResident does for a capacity plan:
// one pool at a time, the kept slots' planes copied, the experts of dropped slots out of the cache.

void ExpertStore::resizePools(std::span<const uint32_t> slotsPerPool, const metal::AllocationAdmission &admit) {
  Impl &impl = *impl_;
  if (slotsPerPool.size() != impl.sizes.size()) throw std::invalid_argument("a slot count for every pool");
  const auto started = std::chrono::steady_clock::now();
  impl.quiesce();
  impl.abandon();
  std::ranges::fill(impl.waiting, uint8_t{0});
  const uint32_t blocks = static_cast<uint32_t>(impl.blocks.size());
  uint64_t transient = 0, target = 0, current = 0;
  for (size_t index = 0; index < impl.sizes.size(); ++index) {
    const Impl::Size &size = impl.sizes[index];
    const uint64_t oldBytes = size.arena.sizeBytes();
    const uint64_t newBytes = slotsPerPool[index] == size.slots ? oldBytes : arenaBytes(size.layout, slotsPerPool[index]);
    current += oldBytes;
    target += newBytes;
    if (newBytes != oldBytes) transient = std::max(transient, std::max(oldBytes, newBytes));
  }
  const uint64_t request = (target > current ? target - current : 0) + transient;
  if (!request) return;
  uint64_t droppedResident = 0;
  const metal::AllocationResult admitted = admit(request, [&] {
    for (size_t index = 0; index < impl.sizes.size(); ++index) {
      Impl::Size &size = impl.sizes[index];
      const uint32_t slots = slotsPerPool[index];
      if (slots == size.slots) continue;
      const uint32_t oldSlots = size.slots, kept = std::min(oldSlots, slots);
      e1ledger::pool(static_cast<uint32_t>(index), oldSlots, slots);
      Impl::Size next{.layout = size.layout, .blocks = size.blocks, .streams = size.streams, .slots = slots};
      uint64_t region = 0;
      for (size_t z = 0; z < 3; ++z) {
        const ProjectionLayout &projection = next.layout[z];
        for (size_t plane = 0; plane < 3; ++plane) {
          next.regions[z][plane] = region;
          region += alignWeightOffset(uint64_t{slots} * projection.planes[plane]);
        }
        next.load.projections[z] = {projection.format,
                                    static_cast<uint32_t>(projection.rows),
                                    static_cast<uint32_t>(projection.columns),
                                    static_cast<uint32_t>(projection.rowBytes),
                                    {next.regions[z][0], next.regions[z][1], next.regions[z][2]},
                                    {projection.planes[0], projection.planes[1], projection.planes[2]}};
      }
      next.loadGroups = ops::MoE::expertLoadGroups(next.load);
      metal::MetalBuffer arena = impl.backend.allocateBuffer(region, metal::BufferStorage::Shared,
                                                             "experts/arena-" + std::to_string(index));
      std::vector<std::tuple<char *, const char *, uint64_t>> copies;
      std::vector<metal::MetalBackend::BufferCopy> gpuCopies;
      for (size_t z = 0; z < 3; ++z)
        for (size_t plane = 0; plane < 3; ++plane) {
          const uint64_t bytes = uint64_t{kept} * next.layout[z].planes[plane];
          if (bytes) {
            copies.emplace_back(static_cast<char *>(arena.contents()) + next.regions[z][plane],
                                static_cast<const char *>(size.arena.contents()) + size.regions[z][plane], bytes);
            gpuCopies.push_back({&arena, next.regions[z][plane], &size.arena, size.regions[z][plane], bytes});
          }
        }
      // spec ideas-25tps/52 T7, 54 T1, 55 default ON: SPLASH_RESIZE_GPU_COPY=1 copies on the GPU's blit engine (~7 GB: ~0.45 s on 8 CPU
      // threads), when no command is in flight; otherwise on the CPU.
      static const bool gpuCopy = [] {
        const char *value = std::getenv("SPLASH_RESIZE_GPU_COPY");
        return !value || std::string_view(value) != "0";
      }();
      if (gpuCopy && !impl.backend.commandInFlight()) impl.backend.copyBuffers(gpuCopies);
      else parallelCopy(copies);
      uint64_t dropped = 0;
      for (uint32_t slot = slots; slot < oldSlots; ++slot) {
        const uint32_t owner = size.ownerBlock[slot], expert = size.ownerExpert[slot];
        if (owner == kNoSlot) continue;
        Impl::Block &block = impl.blocks[owner];
        if (block.slot[expert] == slot) {
          block.slot[expert] = kNoSlot;
          static_cast<uint32_t *>(impl.tables.contents())[uint64_t{owner} * impl.shape.experts + expert] = 0;
        }
        ++dropped;
      }
      size.recycling.resize(slots);
      size.ownerBlock.resize(slots, kNoSlot);
      size.ownerExpert.resize(slots, kNoSlot);
      size.populated.resize(slots, 0);
      impl.counters.resident -= dropped;
      droppedResident += dropped;
      impl.arenaTotal = impl.arenaTotal - size.arena.sizeBytes() + arena.sizeBytes();
      impl.counters.slots = impl.counters.slots - oldSlots + slots;
      impl.counters.cachePools[index].slots = slots;
      impl.counters.cachePools[index].arenaBytes = arenaBytes(size.layout, slots);
      metal::MetalBuffer old = std::move(size.arena);
      next.recycling = std::move(size.recycling);
      next.ownerBlock = std::move(size.ownerBlock);
      next.ownerExpert = std::move(size.ownerExpert);
      next.populated = std::move(size.populated);
      next.arena = std::move(arena);
      size = std::move(next);
      for (uint32_t block = 0; block < blocks; ++block)
        if (impl.blocks[block].size == index && impl.blocks[block].bound) impl.bindBlock(block, *this);
      impl.backend.releaseMemory(old);
    }
  });
  if (!admitted)
    throw metal::MetalAllocationError(std::string("unable to resize the expert arena: ") +
                                          metal::allocationFailureName(admitted.failure),
                                      admitted.failure);
  impl.counters.arenaBytes = impl.arenaTotal;
  if (std::getenv("SPLASH_EXPERT_GROW_LOG"))
    std::fprintf(stderr, "[lend] pools resized: arena=%llu dropped=%llu ms=%.1f\n", (unsigned long long)impl.arenaTotal,
                 (unsigned long long)droppedResident,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
  impl.publish();
}

uint64_t ExpertStore::stagingGrowthBytes(uint32_t places) const noexcept {
  const Impl &impl = *impl_;
  if (places <= impl.places.count) return 0;
  return Places(impl.geometry.nativeBytes, std::min<uint32_t>(places, impl.shape.experts)).bytes() - impl.places.bytes();
}

uint64_t ExpertStore::lendSlots(uint64_t bytes, const metal::AllocationAdmission &admit, uint32_t stagingPlaces) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.released) throw std::logic_error("expert memory is released");
  if (!impl.lentFrom.empty() || !bytes) return 0;
  stagingPlaces = std::min<uint32_t>(stagingPlaces, impl.shape.experts);
  const uint64_t stagingExtra =
      stagingPlaces > impl.places.count
          ? Places(impl.geometry.nativeBytes, stagingPlaces).bytes() - impl.places.bytes()
          : 0;
  bytes += stagingExtra;
  uint64_t totalSlots = 0, streamBytes = 0;
  for (const Impl::Size &size : impl.sizes)
    if (size.streams) {
      totalSlots += size.slots;
      streamBytes += size.arena.sizeBytes();
    }
  if (!totalSlots || !streamBytes) return 0;
  const double fraction = std::min(0.9, double(bytes) / double(streamBytes));
  const uint32_t floorSlots = std::min<uint32_t>(impl.shape.experts, impl.shape.expertsPerToken * 4);
  std::vector<uint32_t> next(impl.sizes.size());
  uint64_t freed = 0;
  for (size_t index = 0; index < impl.sizes.size(); ++index) {
    const Impl::Size &size = impl.sizes[index];
    next[index] = size.slots;
    if (!size.streams) continue;
    const uint32_t keep = std::max<uint32_t>(floorSlots, static_cast<uint32_t>(std::ceil(size.slots * (1.0 - fraction))));
    if (keep < size.slots) {
      next[index] = keep;
      freed += arenaBytes(size.layout, size.slots) - arenaBytes(size.layout, keep);
    }
  }
  if (!freed) return 0;
  impl.lentFrom.resize(impl.sizes.size());
  for (size_t index = 0; index < impl.sizes.size(); ++index) impl.lentFrom[index] = impl.sizes[index].slots;
  resizePools(next, admit);
  // The staging grows only out of what the pools gave up past the scratch's share.
  if (stagingExtra && freed >= stagingExtra) {
    const auto started = std::chrono::steady_clock::now();
    impl.stagingLentFrom = impl.places.count;
    impl.resizeStaging(stagingPlaces, admit);
    freed -= stagingExtra;
    if (std::getenv("SPLASH_EXPERT_GROW_LOG"))
      std::fprintf(stderr, "[lend] staging %u -> %u places (+%llu bytes) ms=%.1f\n", impl.stagingLentFrom,
                   impl.places.count, (unsigned long long)stagingExtra,
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
  }
  return freed;
}

void ExpertStore::restoreLentSlots(const metal::AllocationAdmission &admit) {
  std::lock_guard lock(impl_->mutex);
  Impl &impl = *impl_;
  if (impl.lentFrom.empty()) return;
  std::vector<uint32_t> from = std::move(impl.lentFrom);
  impl.lentFrom.clear();
  if (impl.released) return;
  // The staging shrinks back first, so the pools grow into the memory it gives up.
  if (const uint32_t places = std::exchange(impl.stagingLentFrom, 0)) impl.resizeStaging(places, admit);
  resizePools(from, admit);
}

bool ExpertStore::slotsLent() const noexcept { return !impl_->lentFrom.empty(); }

uint64_t ExpertStore::fixedBytes(const StreamedBlocks &blocks, ops::MoeShape shape) {
  return fixedBytesOf(geometryOf(blocks, shape), static_cast<uint32_t>(blocks.blocks.size()), shape);
}

uint64_t ExpertStore::minimumBytes(const StreamedBlocks &blocks, ops::MoeShape shape) {
  Geometry g = geometryOf(blocks, shape);
  if (g.layouts.size() > 1 || model::expertBlockIsolationEnabled()) g.streamAll = true;
  return minimumBytesOf(g, static_cast<uint32_t>(blocks.blocks.size()), shape);
}

ExpertStoreCapacityPlan ExpertStore::planCapacity(const StreamedBlocks &blocks, ops::MoeShape shape,
                                                  uint64_t memoryBytes, uint64_t bufferCapBytes,
                                                  bool streamAllBlocks) {
  if (blocks.blocks.size() > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("expert store has too many blocks to plan");
  ExpertStoreOptions options;
  options.memoryBytes = memoryBytes;
  options.streamAllBlocks = streamAllBlocks;
  const Geometry geometry = makeGeometry(blocks, shape, options);
  return capacityPlanOf(geometry, shape, static_cast<uint32_t>(blocks.blocks.size()), memoryBytes, bufferCapBytes);
}

metal::MetalBuffer residentExpertSlots(metal::MetalBackend &backend, uint32_t experts) {
  metal::MetalBuffer table =
      backend.allocateBuffer(residentExpertSlotsBytes(experts), metal::BufferStorage::Shared,
                             "experts/resident-slots");
  auto *slot = static_cast<uint32_t *>(table.contents());
  for (uint32_t expert = 0; expert < experts; ++expert) slot[expert] = expert;
  return table;
}

} // namespace splash::model
