#pragma once

// spec/ideas-25tps/58 R18b: prefill matmul on the CPU, bitwise equal to the GPU prefill tile
// (gguf_prefill_<format>_r in kernels/shared/gguf_linear.metal) on the same planes and inputs.
//   out[m][n] = bf16( fp32 sum_k in[m][k] * W[n][k] + residual[m][n] )   (residual 0 when null)
// W is the CPU dequantization of the planes (ops/CpuDequant.hpp, bit-identical to the GPU's dequant32). The sum is
// Accelerate sgemm: measured bitwise equal to the GPU tile's sequential fp32 fma over k (spec 58 T19 research).
//
// Pipeline (T19c): for each row block of `rowBlock` rows, the fp32 activations of the block are converted once (NEON),
// then each column panel of `panel` columns is dequantized and converted by 8 workers while 2 workers run sgemm on the
// previous panel (double-buffered panels; the two sgemm calls split the block's rows). Scratch: rowBlock x K fp32 for
// the activations, 2 x panel x K fp32 for the panels, 8 x K half for the dequant rows.

#include <cstddef>
#include <cstdint>

namespace splash::ops {

// Scratch of cpuMatmulBf16 that outlives a call (spec 58 T21b): regions mapped straight from the kernel, so the engine
// can account for them (the prefill lend) and give them back (release) instead of leaving freed malloc blocks resident.
// Not thread safe: one call at a time.
class CpuMatmulScratch final {
public:
  CpuMatmulScratch() = default;
  CpuMatmulScratch(const CpuMatmulScratch &) = delete;
  CpuMatmulScratch &operator=(const CpuMatmulScratch &) = delete;
  ~CpuMatmulScratch() { release(); }
  // Region `slot` (0..4) of at least `bytes` bytes; contents unspecified. Null when the kernel refuses the mapping.
  void *region(unsigned slot, size_t bytes);
  void release() noexcept;
  [[nodiscard]] size_t bytes() const noexcept;
  // The bytes a call of M rows, K inputs and `cols` columns maps with these blocking parameters.
  [[nodiscard]] static size_t bytesFor(uint32_t M, uint32_t K, uint32_t cols, uint32_t rowBlock, uint32_t panel) noexcept;

private:
  void *data_[5] = {};
  size_t size_[5] = {};
};

// in [M][K] and out [M][ld] are bf16 bit patterns; residual is [M][ld] bf16 or null. N is a multiple of 64.
// The call computes the tensor's columns [col0, col0 + N) (col0 a multiple of 64) into out[m][col0 + n], with ld the row
// stride of out and residual (0 = N, which needs col0 == 0). spec 58 T21a (R20a) column split; the defaults are the
// whole-tensor call. Returns false for an unknown format or a shape the GPU tile does not take.
bool cpuMatmulBf16(uint32_t format, const uint8_t *plane0, const uint8_t *plane1, const uint8_t *meta, uint32_t M,
                   uint32_t N, uint32_t K, const uint16_t *in, const uint16_t *residual, uint16_t *out,
                   uint32_t rowBlock = 512, uint32_t panel = 256, uint32_t col0 = 0, uint32_t ld = 0,
                   CpuMatmulScratch *scratch = nullptr);

} // namespace splash::ops
