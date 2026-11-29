// T19c throughput sweep (CPU only): cpuMatmulBf16 incl. dequant, paste5k-like shapes, several (rowBlock, panel).
#include "metal/abi/QuantFormat.h"
#include "ops/CpuMatmul.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
int main() {
  std::mt19937 rng(3);
  struct Case { uint32_t M, N, K; } cases[] = {{2048, 2560, 6144}, {2048, 320, 10240}};
  for (auto c : cases) {
    const uint32_t G = c.K / 32, tiles = c.N / 64; const uint32_t f = 0;  // q4_K
    const QuantFormat &fm = kQuantFormats[f];
    std::vector<uint8_t> p0(tiles * G * 64 * fm.plane0_bytes), p1(tiles * G * 64 * fm.plane1_bytes + 1), m(tiles * (G / fm.meta_groups) * 64 * fm.meta_bytes + 1);
    for (auto &b : p0) b = uint8_t(rng()); for (auto &b : p1) b = uint8_t(rng()); for (auto &b : m) b = uint8_t(rng());
    std::vector<uint16_t> in(size_t(c.M) * c.K, 0x3f80), out(size_t(c.M) * c.N);
    for (auto rb : {1024u, 2048u}) for (auto pn : {512u, 1024u, 2560u}) {
      double best = 1e9;
      for (int rep = 0; rep < 2; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        splash::ops::cpuMatmulBf16(f, p0.data(), p1.data(), m.data(), c.M, c.N, c.K, in.data(), nullptr, out.data(), rb, pn);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (s < best) best = s;
      }
      std::printf("M%u N%u K%u block %u panel %u: %.1f ms  %.2f TFLOPS incl dequant\n", c.M, c.N, c.K, rb, pn, best * 1e3, 2.0 * c.M * c.N * c.K / best / 1e12);
    }
  }
}
