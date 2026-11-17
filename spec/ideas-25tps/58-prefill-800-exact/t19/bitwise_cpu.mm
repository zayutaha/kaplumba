// T19 research: is the production prefill matmul (MPP matmul2d, bf16 A x half B -> float, KS=64 steps, 32x64 tile)
// bitwise equal to (a) a CPU sequential fp32 fma over k, (b) Accelerate cblas_sgemm (SME) on fp32-converted inputs?
// usage: bitwise-cpu [K] [rowTiles] [colTiles] [seed] [sabotage]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <chrono>

static NSString *const kSrc = @R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant constexpr ushort Rows = 32, Cols = 64, KS = 64;
kernel void mm(device bfloat *A [[buffer(0)]], device const half *Bt [[buffer(1)]], device float *C [[buffer(2)]],
               constant uint &K [[buffer(3)]], constant uint &N [[buffer(4)]],
               uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half stage[KS * Cols];
  device bfloat *rowsA = A + ulong(tg.y) * Rows * K;
  auto a = tensor(rowsA, dextents<int, 2>{int(K), Rows}, array<int, 2>{1, int(K)});
  constexpr auto descriptor = matmul2d_descriptor(Rows, Cols, KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroups<1>> op;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(stage, dextents<int, 2>{KS, Cols}, array<int, 2>{1, KS});
  auto b = bt.slice<KS, Cols>(0, 0);
  auto a0 = a.template slice<KS, Rows>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  const uint col0 = tg.x * Cols;
  for (uint s = 0; s < K / KS; ++s) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < KS * Cols; i += 32) { uint c = i / KS, k = i % KS; stage[c * KS + k] = Bt[ulong(col0 + c) * K + s * KS + k]; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto as = a.template slice<KS, Rows>(s * KS, 0); op.run(as, b, acc);
  }
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    C[(ulong(tg.y) * Rows + idx[1]) * N + col0 + idx[0]] = acc[i];
  }
}
)MSL";

static inline float bf2f(uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return uint16_t(u >> 16); }

int main(int argc, char **argv) {
  @autoreleasepool {
    const uint K = argc > 1 ? atoi(argv[1]) : 2560;
    const int RT = argc > 2 ? atoi(argv[2]) : 8, CT = argc > 3 ? atoi(argv[3]) : 16;
    const unsigned seed = argc > 4 ? atoi(argv[4]) : 1;
    const int sabotage = argc > 5 ? atoi(argv[5]) : 0;
    const uint M = RT * 32, N = CT * 64;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion4_0;
    opt.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:opt error:&err];
    if (!lib) { NSLog(@"%@", err); return 1; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mm"] error:&err];
    if (!pso) { NSLog(@"%@", err); return 1; }
    // activations: bf16 with realistic spread (normal * exp scale); weights: half like a dequantized block (code * scale)
    std::mt19937 rng(seed);
    std::normal_distribution<float> Nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-7, 7);
    std::vector<uint16_t> A(size_t(M) * K);
    for (auto &x : A) x = f2bf(Nd(rng) * std::exp2(float(int(rng() % 9) - 4)));
    std::vector<_Float16> B(size_t(N) * K);  // [N][K]
    for (size_t c = 0; c < N; ++c) for (size_t g = 0; g < K / 32; ++g) {
      _Float16 d = (_Float16)(std::fabs(Nd(rng)) * 0.01f + 1e-3f);
      for (int k = 0; k < 32; ++k) B[c * K + g * 32 + k] = (_Float16)((float)d * code(rng));
    }
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:A.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:B.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [dev newBufferWithLength:size_t(M) * N * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bB offset:0 atIndex:1]; [e setBuffer:bC offset:0 atIndex:2];
    [e setBytes:&K length:4 atIndex:3]; [e setBytes:&N length:4 atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(CT, RT, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { NSLog(@"%@", cb.error); return 1; }
    const float *G = (const float *)bC.contents;
    // fp32 copies (exact conversions)
    std::vector<float> Af(size_t(M) * K), Bf(size_t(N) * K);
    for (size_t i = 0; i < Af.size(); ++i) Af[i] = bf2f(A[i]);
    for (size_t i = 0; i < Bf.size(); ++i) Bf[i] = (float)B[i];
    if (sabotage) for (size_t c = 0; c < N; ++c) std::swap(Bf[c * K + 5], Bf[c * K + 6]);  // reorders 2 terms of the k walk
    // (a) sequential fma
    long mSeq = 0, nz = 0;
    for (uint r = 0; r < M; ++r) for (uint c = 0; c < N; ++c) {
      float s = 0.f; const float *a = &Af[size_t(r) * K], *b = &Bf[size_t(c) * K];
      if (sabotage) { for (uint k = 0; k < K; ++k) s = std::fma(a[(k == 5) ? 6 : (k == 6) ? 5 : k], b[k], s); }
      else for (uint k = 0; k < K; ++k) s = std::fma(a[k], b[k], s);
      float g = G[size_t(r) * N + c]; if (g != 0) nz++;
      if (std::memcmp(&s, &g, 4) == 0) mSeq++;
    }
    // (b) Accelerate sgemm, C = A[MxK] * B[NxK]^T
    std::vector<float> Cs(size_t(M) * N);
    auto t0 = std::chrono::steady_clock::now();
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.f, Af.data(), K, Bf.data(), K, 0.f, Cs.data(), N);
    auto t1 = std::chrono::steady_clock::now();
    long mAcc = 0; double maxrel = 0;
    for (size_t i = 0; i < Cs.size(); ++i) {
      if (std::memcmp(&Cs[i], &G[i], 4) == 0) mAcc++;
      else if (G[i] != 0) maxrel = std::fmax(maxrel, std::fabs(Cs[i] - G[i]) / std::fabs(G[i]));
    }
    const long T = long(M) * N;
    std::printf("bitwise-cpu M=%u N=%u K=%u seed=%u sabotage=%d nonzero=%ld\n", M, N, K, seed, sabotage, nz);
    std::printf("  GPU MPP vs CPU sequential fma : %ld / %ld bitwise (%.4f%%)\n", mSeq, T, 100.0 * mSeq / T);
    std::printf("  GPU MPP vs Accelerate sgemm   : %ld / %ld bitwise (%.4f%%), max rel diff of the rest %.3g, sgemm %.2f ms\n", mAcc, T,
                100.0 * mAcc / T, maxrel, std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  return 0;
}
