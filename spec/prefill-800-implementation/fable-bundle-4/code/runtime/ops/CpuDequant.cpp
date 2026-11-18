#include "ops/CpuDequant.hpp"

// The shim must follow the header above (its std includes come first) and precede the production headers.
#include "cpu/shim/metal_stdlib"
#include "metal/kernels/common/gguf_staged.h"

#include <type_traits>

namespace splash::ops {

namespace {

template <class F> void dequantRowsOf(const uint8_t *plane0, const uint8_t *plane1, const uint8_t *meta, uint32_t K,
                                      uint32_t row0, uint32_t rows, uint16_t *out) {
  const uint32_t groups = K / 32, units = groups / F::MetaGroups;
  half2 table[256];
  quant_pair_entries<F>(table, 0, 1);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint32_t n = row0 + r, tile = n / QUANT_TILE_ROWS, in = n % QUANT_TILE_ROWS;
    for (uint32_t g = 0; g < groups; ++g) {
      const uint64_t g0 = (uint64_t(tile) * groups + g) * QUANT_TILE_ROWS + in;
      const uint64_t m0 = (uint64_t(tile) * units + g / F::MetaGroups) * QUANT_TILE_ROWS + in;
      auto payload = F::load(const_cast<uint8_t *>(plane0 + g0 * F::P0), const_cast<uint8_t *>(plane1 + g0 * F::P1));
      auto header = F::loadMeta(const_cast<uint8_t *>(meta + m0 * F::MetaBytes));
      half *dst = reinterpret_cast<half *>(out) + (size_t(r) * K + size_t(g) * 32);
      dequant32<F>(payload, header, g % F::MetaGroups, table, dst);
    }
  }
}

} // namespace

bool cpuDequantRows(uint32_t format, const uint8_t *plane0, const uint8_t *plane1, const uint8_t *meta, uint32_t K,
                    uint32_t row0, uint32_t rows, uint16_t *out) {
  if (format >= GGUF_FMT_COUNT || K % 32 != 0) return false;
  CpuFlushToZero flush;
  quant_format_switch(format, [&](auto f) {
    using F = std::decay_t<decltype(f)>;
    dequantRowsOf<F>(plane0, plane1, meta, K, row0, rows, out);
  });
  return true;
}

} // namespace splash::ops
