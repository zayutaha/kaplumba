// Practical matrix-FMA peak of this GPU (spec/ideas-25tps/50 T0): a register-only simdgroup_matrix loop (half x half
// -> float, 8 independent accumulators per simdgroup) and an MPP matmul2d loop at the prefill tile's 32x64x64 shape
// reading both operands from threadgroup memory. No device traffic inside the loops.
//   sg-peak-benchmark [rounds]
// Build: xcrun -sdk macosx clang++ -std=c++20 -O2 -fobjc-arc dev/benchmarks/sg_peak_benchmark.mm \
//          -framework Foundation -framework Metal -o build/engine-tests/sg-peak-benchmark
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static NSString *const kSource = @R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void sg_fma(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                   uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  simdgroup_half8x8 a = simdgroup_half8x8(half(lane) * 0.001h), b = simdgroup_half8x8(half(lane + 1) * 0.001h);
  simdgroup_float8x8 c[8];
  for (int i = 0; i < 8; ++i) c[i] = simdgroup_float8x8(0.0f);
  for (uint n = 0; n < iters; ++n) {
#pragma unroll
    for (int i = 0; i < 8; ++i) simdgroup_multiply_accumulate(c[i], a, b, c[i]);
  }
  float s = 0;
  for (int i = 0; i < 8; ++i) s += c[i].thread_elements()[0];
  out[tid] = s;
}
// 4 simdgroups of 128 threads, each running 32x64x64 matmul2d per iteration from threadgroup memory.
kernel void mpp_fma(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                    uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half A[4][32 * 64];
  threadgroup half B[64 * 64];
  for (uint i = tid % 128; i < 4096; i += 128) B[i] = half(i % 7) * 0.01h;
  for (uint i = lane; i < 2048; i += 32) A[sg][i] = half(i % 5) * 0.01h;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> at(&A[sg][0], dextents<int, 2>{64, 32}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(B, dextents<int, 2>{64, 64}, array<int, 2>{1, 64});
  constexpr auto d = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroups<1>> op;
  auto a = at.slice<64, 32>(0, 0);
  auto b = bt.slice<64, 64>(0, 0);
  auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  for (uint n = 0; n < iters; ++n) op.run(a, b, acc);
  float s = 0;
  for (ushort i = 0; i < acc.get_capacity(); ++i) s += acc[i];
  out[tid] = s;
}
)MSL";

int main(int argc, char **argv) {
  @autoreleasepool {
    const int rounds = argc > 1 ? atoi(argv[1]) : 7;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:opt error:&err];
    if (!lib) { NSLog(@"%@", err); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    struct Case { const char *name; double flopPerIterPerSg; uint32_t threads; uint32_t iters; } cases[] = {
        {"sg_fma", 8 * 1024.0, 128, 20000}, {"mpp_fma", 2.0 * 32 * 64 * 64, 128, 2000}};
    for (auto &c : cases) {
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(c.name)] error:&err];
      if (!pso) { NSLog(@"%@", err); return 1; }
      // enough threadgroups to fill every core several times over
      const uint32_t groups = 20 * 4 * 8;
      id<MTLBuffer> out = [dev newBufferWithLength:groups * c.threads * 4 options:MTLResourceStorageModeShared];
      std::vector<double> tf;
      for (int r = 0; r < rounds + 1; ++r) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBytes:&c.iters length:4 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(c.threads, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double s = cb.GPUEndTime - cb.GPUStartTime;
        const double flop = c.flopPerIterPerSg * c.iters * (c.threads / 32) * groups;
        if (r) tf.push_back(flop / s / 1e12);
      }
      std::sort(tf.begin(), tf.end());
      std::printf("%s: median %.2f TFLOPS (min %.2f max %.2f) over %d rounds\n", c.name, tf[tf.size() / 2], tf.front(), tf.back(), rounds);
    }
  }
  return 0;
}
