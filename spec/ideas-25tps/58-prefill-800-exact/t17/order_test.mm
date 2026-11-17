// T17 (R16): does simdgroup_matrix half x half -> float produce the same bits as a known scalar fp32 summation order?
// If yes, the same values could be produced by scalar FP32 FMA (a different pipe), so dual issue would be exact.
// order-test [tiles] [seed]
// Each tile: one simdgroup computes C = A0*B0 (K=8, C starts at 0) and then C += A1*B1 (K=8 more).
// Host recomputes the K=8 sum with several orders in fp32 and checks bitwise equality per element.
// Products of two halves are exact in fp32, so fma(a,b,s) == round(s + a*b): orders differ only in adds.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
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
kernel void order_sg(device const half *A [[buffer(0)]], device const half *B [[buffer(1)]],
                     device float *out1 [[buffer(2)]], device float *out2 [[buffer(3)]],
                     uint tg [[threadgroup_position_in_grid]]) {
  simdgroup_half8x8 a0, b0, a1, b1;
  simdgroup_load(a0, A + tg * 128, 8);
  simdgroup_load(b0, B + tg * 128, 8);
  simdgroup_load(a1, A + tg * 128 + 64, 8);
  simdgroup_load(b1, B + tg * 128 + 64, 8);
  simdgroup_float8x8 c(0.0f);
  simdgroup_multiply_accumulate(c, a0, b0, c);
  simdgroup_store(c, out1 + tg * 64, 8);
  simdgroup_multiply_accumulate(c, a1, b1, c);
  simdgroup_store(c, out2 + tg * 64, 8);
}
)MSL";

static float seqFwd(const float *p, int n) { float s = 0; for (int k = 0; k < n; ++k) s = s + p[k]; return s; }
static float seqRev(const float *p, int n) { float s = 0; for (int k = n - 1; k >= 0; --k) s = s + p[k]; return s; }
static float treePair(const float *p) { return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7])); }
static float treeHalf(const float *p) { return (((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]))); }
static float exactRound(const float *p, int n) { double s = 0; for (int k = 0; k < n; ++k) s += (double)p[k]; return (float)s; }
static float fmaSeq(const float *p, int n, float c0) { float s = c0; for (int k = 0; k < n; ++k) s = std::fma(1.0f, p[k], s); return s; }

int main(int argc, char **argv) {
  @autoreleasepool {
    const int T = argc > 1 ? atoi(argv[1]) : 4096;
    const unsigned seed = argc > 2 ? (unsigned)atoi(argv[2]) : 1234u;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion3_1;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:opt error:&err];
    if (!lib) { NSLog(@"%@", err); return 1; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"order_sg"] error:&err];
    if (!pso) { NSLog(@"%@", err); return 1; }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<_Float16> A((size_t)T * 128), B((size_t)T * 128);
    for (auto &x : A) x = (_Float16)U(rng);
    for (auto &x : B) x = (_Float16)U(rng);
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:A.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:B.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> o1 = [dev newBufferWithLength:(size_t)T * 64 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> o2 = [dev newBufferWithLength:(size_t)T * 64 * 4 options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso];
    [e setBuffer:bA offset:0 atIndex:0];
    [e setBuffer:bB offset:0 atIndex:1];
    [e setBuffer:o1 offset:0 atIndex:2];
    [e setBuffer:o2 offset:0 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { NSLog(@"%@", cb.error); return 1; }
    const float *G1 = (const float *)o1.contents, *G2 = (const float *)o2.contents;

    // host variants: index 0..4 for the K=8 result; chain variants for the second MAC
    const char *names1[] = {"seq_fwd", "seq_rev", "tree_pairs", "tree_strided", "exact_round"};
    long m1[5] = {0, 0, 0, 0, 0};
    const char *names2[] = {"c1+seq_fwd(fma-chain from c1)", "c1+(seq_fwd(prod))", "c1+exact_round", "fma-chain from c1 (same as first)"};
    long m2[4] = {0, 0, 0, 0};
    long total = (long)T * 64, nonzero = 0, diff1_any = 0;
    for (int t = 0; t < T; ++t) {
      for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) {
        float p1[8], p2[8];
        for (int k = 0; k < 8; ++k) {
          p1[k] = (float)A[t * 128 + i * 8 + k] * (float)B[t * 128 + k * 8 + j];
          p2[k] = (float)A[t * 128 + 64 + i * 8 + k] * (float)B[t * 128 + 64 + k * 8 + j];
        }
        const float g1 = G1[t * 64 + i * 8 + j], g2 = G2[t * 64 + i * 8 + j];
        if (g1 != 0.0f) nonzero++;
        const float h1[5] = {seqFwd(p1, 8), seqRev(p1, 8), treePair(p1), treeHalf(p1), exactRound(p1, 8)};
        for (int v = 0; v < 5; ++v) if (std::memcmp(&h1[v], &g1, 4) == 0) m1[v]++;
        // second MAC: c1 = g1 (the stored first result), then c2 = c1 + (sum of p2)
        const float c1 = g1;
        const float h2[4] = {seqFwd(p2, 8) + c1, c1 + seqFwd(p2, 8), c1 + exactRound(p2, 8), fmaSeq(p2, 8, c1)};
        for (int v = 0; v < 4; ++v) if (std::memcmp(&h2[v], &g2, 4) == 0) m2[v]++;
        if (std::memcmp(&h1[0], &h1[4], 4) != 0) diff1_any++;
      }
    }
    std::printf("order-test tiles=%d elements=%ld nonzero_first=%ld seed=%u\n", T, total, nonzero, seed);
    for (int v = 0; v < 5; ++v) std::printf("  MAC1 (K=8 from 0) %-14s bitwise match %ld / %ld (%.2f%%)\n", names1[v], m1[v], total, 100.0 * m1[v] / total);
    std::printf("  (seq_fwd != exact_round on %ld elements: the order is observable)\n", diff1_any);
    for (int v = 0; v < 4; ++v) std::printf("  MAC2 (+K=8 into c1) %-34s bitwise match %ld / %ld (%.2f%%)\n", names2[v], m2[v], total, 100.0 * m2[v] / total);
    // consume the output so nothing is eliminated (checksum)
    double cs = 0; for (long i = 0; i < total; ++i) cs += G2[i];
    std::printf("  checksum %.6g\n", cs);
  }
  return 0;
}
