#include "ops/CpuColumnSplit.hpp"

#include "metal/abi/QuantFormat.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace splash::ops {

namespace {

std::unique_ptr<CpuColumnSplit> &slot() {
  static std::unique_ptr<CpuColumnSplit> split;
  return split;
}

// The formats ops/CpuMatmul.hpp proved bitwise equal to the GPU's prefill tile (spec 58 T19c).
bool cpuFormat(uint32_t id) noexcept {
  switch (id) {
  case GGUF_FMT_Q4K: case GGUF_FMT_IQ4XS: case GGUF_FMT_Q5K: case GGUF_FMT_Q6K: case GGUF_FMT_Q80:
  case GGUF_FMT_Q40: case GGUF_FMT_BF16: case GGUF_FMT_AF8G32: return true;
  default: return false;
  }
}

uint32_t envU32(const char *name, uint32_t fallback) {
  const char *value = std::getenv(name);
  return value && *value ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : fallback;
}


} // namespace

// The GPU's share (percent of a segment's columns) per Kind, from the per-projection balance points of spec 58 T21b2
// (evidence/t21b2/balance.log); 0 = the projection does not split (the bench gain was under 5%).
constexpr double kDefaultPercent[5] = {0.0, 83.75, 83.4, 83.9, 85.1};   // NONE, QKV, GATE, ATTNQ, OUTPUT (c = 8576, 5120, 10304, 2176)
constexpr const char *kKindNames[5] = {"NONE", "QKV", "GATE", "ATTNQ", "OUTPUT"};

CpuColumnSplit *CpuColumnSplit::instance() noexcept { return slot().get(); }

void CpuColumnSplit::configure(metal::MetalBackend &backend) {
  const char *value = std::getenv("SPLASH_PREFILL_CPU_SPLIT");
  if (!value || std::strcmp(value, "1") != 0) return;
  slot().reset(new CpuColumnSplit(backend, envU32("SPLASH_PREFILL_CPU_SPLIT_MIN_ROWS", 512)));
  CpuColumnSplit &split = *slot();
  const char *list = std::getenv("SPLASH_PREFILL_CPU_SPLIT_KINDS");   // e.g. QKV,GATE; default every kind with a share
  std::fprintf(stderr, "[cpu-col-split] on (min rows %u):", split.minimumRows_);
  for (unsigned k = 1; k < 5; ++k) {
    double pct = kDefaultPercent[k];
    const std::string name = std::string("SPLASH_PREFILL_CPU_SPLIT_PCT_") + kKindNames[k];
    if (const char *p = std::getenv(name.c_str()); p && *p) pct = std::strtod(p, nullptr);
    const bool listed = !list || !*list ||
                        (std::string(",") + list + ",").find(std::string(",") + kKindNames[k] + ",") != std::string::npos;
    if (pct > 10.0 && pct < 100.0 && listed) {
      split.percent_[k] = pct;
      split.kinds_ |= 1u << k;
      std::fprintf(stderr, " %s %.2f%%", kKindNames[k], pct);
    }
  }
  std::fprintf(stderr, "\n");
}

CpuColumnSplit::CpuColumnSplit(metal::MetalBackend &backend, uint32_t minimumRows)
    : event_(backend.newSharedEvent()), minimumRows_(minimumRows),
      sabotage_(std::getenv("SPLASH_PREFILL_CPU_SPLIT_SABOTAGE") != nullptr),
      log_(std::getenv("SPLASH_PREFILL_CPU_SPLIT_LOG") != nullptr) {}

CpuColumnSplit::Columns CpuColumnSplit::gpuColumns(const Projection &p, std::array<Kind, 3> kinds,
                                                   const metal::MetalBuffer &input, const metal::MetalBuffer &output,
                                                   uint32_t rows) const noexcept {
  Columns gpu{};
  if (!armed_.load(std::memory_order_relaxed) || rows < minimumRows_ || p.rotation || p.planeInputs()) return gpu;
  if (!input.contents() || !output.contents()) return gpu;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  for (size_t i = 0; i < segments.size() && i < 3; ++i) {
    const Kind kind = kinds[i];
    if (kind == Kind::None || !(kinds_ & (1u << static_cast<unsigned>(kind)))) continue;
    const QuantizedSegment &s = segments[i];
    if (s.isFloat() || !cpuFormat(s.formatId) || s.outputSize % 64 || s.inputSize % 32) continue;
    if (!s.plane0.contents() || !s.meta.contents() || (s.plane1 && !s.plane1.contents())) continue;
    const uint32_t g = static_cast<uint32_t>(static_cast<double>(s.outputSize) * percent_[static_cast<unsigned>(kind)] / 100.0) / 64 * 64;
    if (g < 64 || g >= s.outputSize) continue;
    if (CpuMatmulScratch::bytesFor(rows, s.inputSize, s.outputSize - g, rows, 256) > kReserveBytes) continue;
    gpu[i] = g;
  }
  return gpu;
}

uint64_t CpuColumnSplit::begin(metal::CommandGraph &graph, const Projection &p, const Columns &gpu,
                               const metal::MetalBuffer &input, uint32_t rows, const metal::MetalBuffer &output) {
  struct Part final {
    metal::MetalBuffer plane0, plane1, meta;
    uint32_t format, k, cpuColumns, gpuColumns, columnOffset;
  };
  std::vector<Part> parts;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  for (size_t i = 0; i < segments.size() && i < 3; ++i)
    if (gpu[i]) {
      const QuantizedSegment &s = segments[i];
      parts.push_back({s.plane0, s.plane1, s.meta, s.formatId, s.inputSize, s.outputSize - gpu[i], gpu[i], s.columnOffset});
    }
  const uint64_t value = next_.fetch_add(2);
  const uint32_t stride = p.outputSize;
  // The job keeps the buffers alive and reads the pointers it needs once.
  auto job = [this, input, output, parts = std::move(parts), rows, stride, value]() {
    const auto start = std::chrono::steady_clock::now();
    for (const Part &part : parts) {
      bool ok;
      {
        std::lock_guard lock(scratchMutex_);
        uint16_t *out = static_cast<uint16_t *>(output.contents()) + part.columnOffset;
        ok = cpuMatmulBf16(part.format, static_cast<const uint8_t *>(part.plane0.contents()),
                           part.plane1 ? static_cast<const uint8_t *>(part.plane1.contents()) : nullptr,
                           static_cast<const uint8_t *>(part.meta.contents()), rows, part.cpuColumns, part.k,
                           static_cast<const uint16_t *>(input.contents()), nullptr,
                           sabotage_ ? out + 1 : out,   // sabotage: every CPU column lands one element late
                           rows, 256, part.gpuColumns, stride, &scratch_);
      }
      if (!ok) {
        // The output columns were not written: nothing downstream can be trusted, and a silent wrong answer is worse.
        std::fprintf(stderr, "[cpu-col-split] FATAL: the CPU matmul refused (format %u, %u rows)\n", part.format, rows);
        std::abort();
      }
    }
    {
      std::lock_guard lock(statsMutex_);
      ++stats_.jobs;
      stats_.milliseconds +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (log_ && stats_.jobs % 100 == 0)
        std::fprintf(stderr, "[cpu-col-split] jobs %llu, host %.1f ms total, scratch %.1f MB\n",
                     static_cast<unsigned long long>(stats_.jobs), stats_.milliseconds, scratch_.bytes() / 1e6);
    }
    event_.signal(value + 1);
  };
  graph.gpuSignal(event_, value);
  event_.notify(value, std::move(job));
  return value + 1;
}

void CpuColumnSplit::release() {
  armed_.store(false);
  std::lock_guard lock(scratchMutex_);   // waits for a job still running
  scratch_.release();
}

CpuColumnSplit::Stats CpuColumnSplit::stats() const {
  std::lock_guard lock(statsMutex_);
  return stats_;
}

} // namespace splash::ops
