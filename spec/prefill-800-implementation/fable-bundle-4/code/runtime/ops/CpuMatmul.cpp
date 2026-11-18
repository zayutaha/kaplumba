#include "ops/CpuMatmul.hpp"

#include "ops/CpuDequant.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace splash::ops {

namespace {

// Metal's bfloat(float): round to nearest even, NaNs quiet (the scalar reference of the NEON store).
inline uint16_t toBf16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return static_cast<uint16_t>((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float bf16ToFloat(uint16_t v) {
  const uint32_t u = uint32_t{v} << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Runs fn(i) for i in [0, n) on the global queue and waits; the calling thread takes part.
template <class F> void parallelFor(size_t n, F &&fn) {
  if (n == 0) return;
  struct Context { F *f; } context{&fn};
  dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &context, [](void *c, size_t i) {
    (*static_cast<Context *>(c)->f)(i);
  });
}

// bf16 -> fp32 is a 16-bit shift, exact.
void bf16ToF32(const uint16_t *src, float *dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const uint16x8_t v = vld1q_u16(src + i);
    vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)));
    vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)));
  }
  for (; i < n; ++i) dst[i] = bf16ToFloat(src[i]);
}

// half -> fp32 is exact (fcvt).
void f16ToF32(const uint16_t *src, float *dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
    vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
    vst1q_f32(dst + i + 4, vcvt_high_f32_f16(h));
  }
  for (; i < n; ++i) {
    _Float16 h;
    std::memcpy(&h, src + i, 2);
    dst[i] = static_cast<float>(h);
  }
}

// (sum + residual or + 0) -> bf16 RNE, the GPU epilogue's rounding. The GPU adds its aux (zero when there is no
// residual), so -0 becomes +0 on both paths.
void storeBf16(const float *c, const uint16_t *residual, uint16_t *out, size_t n) {
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t v = vld1q_f32(c + i);
    if (residual) v = vaddq_f32(v, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(residual + i), 16)));
    else v = vaddq_f32(v, vdupq_n_f32(0.0f));   // the GPU adds its zero aux: -0 becomes +0
    const uint32x4_t u = vreinterpretq_u32_f32(v);
    const uint32x4_t inf = vdupq_n_u32(0x7f800000u), absmask = vdupq_n_u32(0x7fffffffu);
    if (vmaxvq_u32(vcgtq_u32(vandq_u32(u, absmask), inf))) {   // a NaN lane: the scalar path quiets it
      for (size_t j = i; j < i + 4; ++j) {
        float f = c[j];
        f = residual ? f + bf16ToFloat(residual[j]) : f + 0.0f;
        out[j] = toBf16(f);
      }
      continue;
    }
    // round to nearest even: (u + 0x7fff + ((u >> 16) & 1)) >> 16
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    const uint32x4_t r = vshrq_n_u32(vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fff)), lsb), 16);
    vst1_u16(out + i, vmovn_u32(r));
  }
  for (; i < n; ++i) {
    const float v = residual ? c[i] + bf16ToFloat(residual[i]) : c[i] + 0.0f;
    out[i] = toBf16(v);
  }
}

// One block x panel of sgemm, run by the sgemm workers (the rows of the block split between them).
struct SgemmJob {
  const float *A;          // block's activations, rows x K
  const float *B;          // panel, cols x K
  float *C;                // rows x cols
  const uint16_t *residual;
  uint16_t *out;
  uint32_t rows, cols, K, ld, m0, c0;   // c0: first output column of the panel in the row stride ld
};

void runSgemmJob(void *context) {
  const SgemmJob &j = *static_cast<const SgemmJob *>(context);
  parallelFor(2, [&](size_t w) {
    CpuFlushToZero flush;
    const uint32_t r0 = uint32_t(w) * j.rows / 2, r1 = uint32_t(w + 1) * j.rows / 2;
    if (r1 == r0) return;
    float *c = j.C + size_t{r0} * j.cols;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(r1 - r0), static_cast<int>(j.cols),
                static_cast<int>(j.K), 1.0f, j.A + size_t{r0} * j.K, static_cast<int>(j.K), j.B, static_cast<int>(j.K),
                0.0f, c, static_cast<int>(j.cols));
    for (uint32_t r = r0; r < r1; ++r) {
      const size_t o = size_t{j.m0 + r} * j.ld + j.c0;
      storeBf16(j.C + size_t{r} * j.cols, j.residual ? j.residual + o : nullptr, j.out + o, j.cols);
    }
  });
}

constexpr size_t kDequantWorkers = 8;

} // namespace

void *CpuMatmulScratch::region(unsigned slot, size_t bytes) {
  if (slot >= 5) return nullptr;
  if (bytes <= size_[slot]) return data_[slot];
  if (data_[slot]) munmap(data_[slot], size_[slot]);
  data_[slot] = nullptr;
  size_[slot] = 0;
  void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (p == MAP_FAILED) return nullptr;
  data_[slot] = p;
  size_[slot] = bytes;
  return p;
}

void CpuMatmulScratch::release() noexcept {
  for (unsigned i = 0; i < 5; ++i) {
    if (data_[i]) munmap(data_[i], size_[i]);
    data_[i] = nullptr;
    size_[i] = 0;
  }
}

size_t CpuMatmulScratch::bytes() const noexcept {
  size_t total = 0;
  for (size_t b : size_) total += b;
  return total;
}

size_t CpuMatmulScratch::bytesFor(uint32_t M, uint32_t K, uint32_t cols, uint32_t rowBlock, uint32_t panel) noexcept {
  const size_t R = std::min(rowBlock, M), P = std::min(panel, cols);
  // Each region is rounded up to the 16 KiB page.
  const auto page = [](size_t b) { return (b + 16383) / 16384 * 16384; };
  return page(R * K * 4) + 2 * page(P * K * 4) + page(R * P * 4) + page(kDequantWorkers * K * 2);
}

bool cpuMatmulBf16(uint32_t format, const uint8_t *plane0, const uint8_t *plane1, const uint8_t *meta, uint32_t M,
                   uint32_t N, uint32_t K, const uint16_t *in, const uint16_t *residual, uint16_t *out, uint32_t rowBlock,
                   uint32_t panel, uint32_t col0, uint32_t ld, CpuMatmulScratch *scratch) {
  if (N == 0 || N % 64 != 0 || K == 0 || K % 32 != 0 || !in || !out || rowBlock == 0 || panel == 0) return false;
  const uint32_t L = ld ? ld : N;
  if (col0 % 64 != 0 || uint64_t{col0} + N > L) return false;
  if (M == 0) return true;
  const uint32_t R = std::min(rowBlock, M), P = std::min(panel, N);
  // Scratch: rowBlock x K activations, two panels, one block x panel of sgemm output, one dequantized row per worker.
  // The caller's CpuMatmulScratch when given (kernel-mapped, released by the caller), else heap vectors of this call.
  std::vector<float> heapA, heapB0, heapB1, heapC;
  std::vector<uint16_t> heapRow;
  float *Abuf, *Bbuf[2], *Cbuf;
  uint16_t *rowBuf;
  if (scratch) {
    Abuf = static_cast<float *>(scratch->region(0, size_t{R} * K * 4));
    Bbuf[0] = static_cast<float *>(scratch->region(1, size_t{P} * K * 4));
    Bbuf[1] = static_cast<float *>(scratch->region(2, size_t{P} * K * 4));
    Cbuf = static_cast<float *>(scratch->region(3, size_t{R} * P * 4));
    rowBuf = static_cast<uint16_t *>(scratch->region(4, kDequantWorkers * K * 2));
    if (!Abuf || !Bbuf[0] || !Bbuf[1] || !Cbuf || !rowBuf) return false;
  } else {
    heapA.resize(size_t{R} * K);
    heapB0.resize(size_t{P} * K);
    heapB1.resize(size_t{P} * K);
    heapC.resize(size_t{R} * P);
    heapRow.resize(kDequantWorkers * K);
    Abuf = heapA.data(); Bbuf[0] = heapB0.data(); Bbuf[1] = heapB1.data(); Cbuf = heapC.data(); rowBuf = heapRow.data();
  }
  std::vector<uint8_t> failed(kDequantWorkers, 0);

  // Dequantizes columns [n0, n0 + cols) into the fp32 panel dst (rows of K), eight workers over the columns.
  auto preparePanel = [&](uint32_t n0, uint32_t cols, float *dst) {
    parallelFor(kDequantWorkers, [&](size_t w) {
      CpuFlushToZero flush;
      for (uint32_t n = uint32_t(w); n < cols; n += uint32_t(kDequantWorkers)) {
        if (!cpuDequantRows(format, plane0, plane1, meta, K, col0 + n0 + n, 1, rowBuf + w * K)) { failed[w] = 1; return; }
        f16ToF32(rowBuf + w * K, dst + size_t{n} * K, K);
      }
    });
  };

  for (uint32_t m0 = 0; m0 < M; m0 += R) {
    const uint32_t rows = std::min(R, M - m0);
    parallelFor(kDequantWorkers, [&](size_t w) {
      const uint32_t r0 = uint32_t(w) * rows / uint32_t(kDequantWorkers),
                     r1 = uint32_t(w + 1) * rows / uint32_t(kDequantWorkers);
      if (r1 > r0) bf16ToF32(in + size_t{m0 + r0} * K, Abuf + size_t{r0} * K, size_t{r1 - r0} * K);
    });
    preparePanel(0, std::min(P, N), Bbuf[0]);
    for (uint32_t n0 = 0, p = 0; n0 < N; n0 += P, ++p) {
      const uint32_t cols = std::min(P, N - n0);
      SgemmJob job{Abuf, Bbuf[p & 1], Cbuf, residual, out, rows, cols, K, L, m0, col0 + n0};
      // sgemm on panel p runs (2 workers) while the 8 dequant workers prepare panel p + 1 on this thread's behalf.
      dispatch_group_t group = dispatch_group_create();
      dispatch_group_async_f(group, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &job, runSgemmJob);
      if (n0 + P < N) preparePanel(n0 + P, std::min(P, N - (n0 + P)), Bbuf[(p + 1) & 1]);
      dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
      dispatch_release(group);
    }
  }
  for (uint8_t f : failed) if (f) return false;
  return true;
}

} // namespace splash::ops
