// T17 prototype: exact split of a half x half -> fp32 GEMM across the simdgroup-matrix unit and the scalar FP32 FMA pipe.
// Shape 2048 x 2560 x 6144 (M x K x N), half activations A[M][K], half "dequantized" weights B[K][N], fp32 C[M][N].
// Reference order (order_test): the matrix MAC equals a sequential fp32 fma over k=0..K-1 of exact products, so an FP32
// pipe that runs the same k order produces the same bits. Each 32x32 output tile is either a matrix tile or an FP32 tile;
// tile type is interleaved over the grid (pct% matrix) so both kinds share cores.
//   proto_split [reps]
// Checks: (1) pct=100 (all matrix) vs pct=0 (all FP32) vs splits: bitwise equal output, (2) a CPU sequential-fma
// reference on sampled outputs. Timing: GPU command-buffer time, interleaved configs, median of reps.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static NSString *const kSrc = @R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void split_gemm(device const half *A [[buffer(0)]], device const half *B [[buffer(1)]],
                       device float *C [[buffer(2)]], constant uint &M [[buffer(3)]], constant uint &K [[buffer(4)]],
                       constant uint &N [[buffer(5)]], constant uint &pct [[buffer(6)]],
                       uint tgid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half As[32 * 8];   // [32 rows][8 k]
  threadgroup half Bs[8 * 32];   // [8 k][32 cols]
  const uint tilesN = N / 32;
  const uint ti = tgid;
  const bool isMatrix = (ti % 100u) < pct;
  const uint m0 = (ti / tilesN) * 32, n0 = (ti % tilesN) * 32;
  if (isMatrix) {
    const uint rb = sg / 2, cb = sg % 2;     // 4 simdgroups, each 16x16 = 2x2 8x8 accumulators
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint kb = 0; kb < K / 8; ++kb) {
      for (uint q = 0; q < 2; ++q) {
        uint idx = t + 128 * q;
        As[(idx / 8) * 8 + idx % 8] = A[(m0 + idx / 8) * K + kb * 8 + idx % 8];
        Bs[(idx / 32) * 32 + idx % 32] = B[(kb * 8 + idx / 32) * N + n0 + idx % 32];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_half8x8 a0, a1, b0, b1;
      simdgroup_load(a0, As + (rb * 16 + 0) * 8, 8);
      simdgroup_load(a1, As + (rb * 16 + 8) * 8, 8);
      simdgroup_load(b0, Bs + (cb * 16 + 0), 32);
      simdgroup_load(b1, Bs + (cb * 16 + 8), 32);
      simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
      simdgroup_store(acc[i][j], C + (m0 + rb * 16 + 8 * i) * N + n0 + cb * 16 + 8 * j, N);
  } else {
    const uint j = t % 32, rg = t / 32;     // 128 threads: column j, rows rg + 4q (q = 0..7)
    float acc[8];
    for (int q = 0; q < 8; ++q) acc[q] = 0.0f;
    for (uint kb = 0; kb < K / 8; ++kb) {
      for (uint q = 0; q < 2; ++q) {
        uint idx = t + 128 * q;
        As[(idx / 8) * 8 + idx % 8] = A[(m0 + idx / 8) * K + kb * 8 + idx % 8];
        Bs[(idx / 32) * 32 + idx % 32] = B[(kb * 8 + idx / 32) * N + n0 + idx % 32];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk = 0; kk < 8; ++kk) {
        const float b = float(Bs[kk * 32 + j]);
        for (uint q = 0; q < 8; ++q) acc[q] = fma(float(As[(rg + 4 * q) * 8 + kk]), b, acc[q]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint q = 0; q < 8; ++q) C[(m0 + rg + 4 * q) * N + n0 + j] = acc[q];
  }
}
)MSL";

int main(int argc, char **argv) {
  @autoreleasepool {
    const int reps = argc > 1 ? atoi(argv[1]) : 5;
    const uint32_t M = 2048, K = 2560, N = 6144;
    const uint32_t tiles = (M / 32) * (N / 32);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion3_1;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:opt error:&err];
    if (!lib) { NSLog(@"%@", err); return 1; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"split_gemm"] error:&err];
    if (!pso) { NSLog(@"%@", err); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<_Float16> A((size_t)M * K), B((size_t)K * N);
    for (auto &x : A) x = (_Float16)U(rng);
    for (auto &x : B) x = (_Float16)(U(rng) * 0.05f);
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:A.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:B.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [dev newBufferWithLength:(size_t)M * N * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCref = [dev newBufferWithLength:(size_t)M * N * 4 options:MTLResourceStorageModeShared];
    std::vector<float> ref((size_t)M * N);

    auto run = [&](uint32_t pct, id<MTLBuffer> out) -> double {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:pso];
      [e setBuffer:bA offset:0 atIndex:0];
      [e setBuffer:bB offset:0 atIndex:1];
      [e setBuffer:out offset:0 atIndex:2];
      [e setBytes:&M length:4 atIndex:3];
      [e setBytes:&K length:4 atIndex:4];
      [e setBytes:&N length:4 atIndex:5];
      [e setBytes:&pct length:4 atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake(tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { NSLog(@"%@", cb.error); exit(1); }
      return cb.GPUEndTime - cb.GPUStartTime;
    };

    // Reference: pure matrix (pct=100), then sampled CPU sequential-fma check on matrix and FP32 tiles.
    run(100, bCref);
    const float *Cref = (const float *)bCref.contents;
    int bad = 0; long checked = 0;
    for (uint32_t m = 0; m < M; m += 37) for (uint32_t n = 0; n < N; n += 101) {
      float s = 0;
      for (uint32_t k = 0; k < K; ++k) s = std::fma((float)A[(size_t)m * K + k], (float)B[(size_t)k * N + n], s);
      uint32_t tile = (m / 32) * (N / 32) + n / 32;
      bool isMatrixTile = (tile % 100u) < 100u;   // pct=100 reference
      (void)isMatrixTile;
      checked++;
      if (std::memcmp(&s, &Cref[(size_t)m * N + n], 4) != 0) bad++;
    }
    std::printf("cpu-sequential-fma vs pure-matrix GPU: sampled %ld outputs, mismatches %d\n", checked, bad);

    struct Cfg { uint32_t pct; };
    const uint32_t pcts[] = {100, 90, 80, 70, 60, 50, 0};
    std::vector<std::vector<double>> times(sizeof(pcts) / sizeof(pcts[0]));
    std::vector<long> mism(sizeof(pcts) / sizeof(pcts[0]), 0);
    for (int r = 0; r < reps; ++r) {
      for (size_t c = 0; c < sizeof(pcts) / sizeof(pcts[0]); ++c) {
        double t = run(pcts[c], bC);
        if (r == 0) {
          // bitwise check of this config against pure matrix output
          const float *Cc = (const float *)bC.contents;
          long diff = 0;
          for (size_t i = 0; i < (size_t)M * N; ++i) if (std::memcmp(&Cc[i], &Cref[i], 4) != 0) diff++;
          mism[c] = diff;
        }
        times[c].push_back(t);
      }
    }
    const double flop = 2.0 * M * K * N;
    for (size_t c = 0; c < sizeof(pcts) / sizeof(pcts[0]); ++c) {
      auto v = times[c];
      std::sort(v.begin(), v.end());
      double med = v[v.size() / 2];
      std::printf("pct_matrix=%3u median_ms=%8.3f min_ms=%8.3f max_ms=%8.3f TFLOPS=%6.3f bitwise_mismatches_vs_pure_matrix=%ld\n",
                  pcts[c], med * 1e3, v.front() * 1e3, v.back() * 1e3, flop / med / 1e12, mism[c]);
    }
  }
  return 0;
}
