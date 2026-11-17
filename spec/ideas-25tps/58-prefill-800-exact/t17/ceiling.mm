// T17 (R16): GPU arithmetic-pipeline ceiling on M4 Pro. Standalone; no engine code.
//   ceiling <mode> [rounds] [iters]
// Modes (each kernel does a fixed amount of work per loop iteration, so times compare directly):
//   f32      scalar float fma, 16 independent chains               (FP32 pipe)
//   f32x4    float4 fma, 16 chains                                  (FP32 pipe, 4 lanes)
//   f16      scalar half fma, 16 chains                             (FP16 pipe)
//   f16x4    half4 fma, 16 chains                                   (FP16 pipe, 4 lanes)
//   i32      int32 multiply-add, 16 chains                           (integer pipe)
//   i16      short multiply-add, 16 chains                           (16-bit integer pipe)
//   sg       simdgroup_matrix half x half -> float, 8 MACs/iter, 8 accumulators (same as sg_peak)
//   sgh      simdgroup_matrix half x half -> half accumulate, 8 MACs/iter
//   mix_f32_f16x4, mix_f32_i32, mix_f16x4_i32, mix_sg_f32, mix_sg_f16x4, mix_sg_i32
//            the same thread/simdgroup runs both workloads in every iteration. Overlap =
//            (T_a + T_b - T_mix) / min(T_a, T_b): 1 = fully concurrent pipes, 0 = fully serial.
// Output: median GPU time (MTLCommandBuffer GPUEndTime-GPUStartTime) over `rounds`, and the derived rate
// in per-second units (FMA lanes or simdgroup MACs) and TFLOPS where a flop count is defined.
// Every kernel writes a reduction of all its accumulators to `out` (checked non-trivial by the driver).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static NSString *const kSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;
#include <metal_simdgroup_matrix>

// Chains are named scalars (not arrays) so they live in registers; arrays were spilled to the stack (checked in AIR).
#define R16(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define R8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

#define F_DECL(i) float c##i = seed * float(i + 1) * 1e-3f + float(tid & 7) * 1e-4f;
#define F_STEP(i) c##i = fma(c##i, a, b);
#define F_SUM(i) s += c##i;
#define V_DECL(i) float4 c##i = float4(seed * float(i + 1) * 1e-3f + float(tid & 7) * 1e-4f);
#define V_STEP(i) c##i = fma(c##i, a, b);
#define V_SUM(i) s += c##i.x + c##i.y + c##i.z + c##i.w;
#define H_DECL(i) half c##i = half(seed * float(i + 1) * 1e-3f + float(tid & 7) * 1e-4f);
#define H_STEP(i) c##i = fma(c##i, a, b);
#define H_SUM(i) s += float(c##i);
#define HV_DECL(i) half4 q##i = half4(half(seed * float(i + 1) * 1e-3f + float(tid & 7) * 1e-4f));
#define HV_STEP(i) q##i = fma(q##i, a, b);
#define HV_SUM(i) s += float(q##i.x + q##i.y + q##i.z + q##i.w);
#define I_DECL(i) uint k##i = uint(i) * 2654435761u + tid;
#define I_STEP(i) k##i = k##i * ia + ib;
#define I_SUM(i) t ^= k##i;
#define S_DECL(i) ushort w##i = ushort(i * 3331u + tid);
#define S_STEP(i) w##i = w##i * sa + sb;
#define S_SUM(i) t ^= uint(w##i);
#define G_DECL(i) simdgroup_float8x8 g##i(0.0f);
#define G_STEP(i) simdgroup_multiply_accumulate(g##i, sa8, sb8, g##i);
#define G_SUM(i) s += g##i.thread_elements()[0];
#define GH_DECL(i) simdgroup_half8x8 h##i(half(0.0f));
#define GH_STEP(i) simdgroup_multiply_accumulate(h##i, sa8, sb8, h##i);
#define GH_SUM(i) s += float(h##i.thread_elements()[0]);

kernel void f32(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  float a = seed, b = seed * 1e-3f;
  R16(F_DECL)
  for (uint n = 0; n < iters; ++n) { R16(F_STEP) }
  float s = 0; R16(F_SUM)
  out[tid] = s;
}

kernel void f32x4(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                  constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  float4 a = float4(seed), b = float4(seed * 1e-3f);
  R16(V_DECL)
  for (uint n = 0; n < iters; ++n) { R16(V_STEP) }
  float s = 0; R16(V_SUM)
  out[tid] = s;
}

kernel void f16(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  half a = half(0.999f), b = half(seed * 1e-3f);
  R16(H_DECL)
  for (uint n = 0; n < iters; ++n) { R16(H_STEP) }
  float s = 0; R16(H_SUM)
  out[tid] = s;
}

kernel void f16x4(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                  constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  half4 a = half4(half(0.999f)), b = half4(half(seed * 1e-3f));
  R16(HV_DECL)
  for (uint n = 0; n < iters; ++n) { R16(HV_STEP) }
  float s = 0; R16(HV_SUM)
  out[tid] = s;
}

kernel void i32(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  uint ia = 1664525u + uint(seed), ib = 1013904223u + tid;
  R16(I_DECL)
  for (uint n = 0; n < iters; ++n) { R16(I_STEP) }
  uint t = 0; R16(I_SUM)
  out[tid] = float(t);
}

kernel void i16(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  ushort sa = ushort(25173u + uint(seed)), sb = ushort(13849u + (tid & 0xffu));
  R16(S_DECL)
  for (uint n = 0; n < iters; ++n) { R16(S_STEP) }
  uint t = 0; R16(S_SUM)
  out[tid] = float(t);
}

// simdgroup 8x8x8 MACs: 8 per iteration per simdgroup, float accumulators (same shape as sg_peak_benchmark.mm)
kernel void sg(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
               constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  simdgroup_half8x8 sa8(half(lane) * 0.001h + half(seed * 1e-3f)), sb8(half(lane + 1) * 0.001h);
  R8(G_DECL)
  for (uint n = 0; n < iters; ++n) { R8(G_STEP) }
  float s = 0; R8(G_SUM)
  out[tid] = s;
}

kernel void sgh(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  simdgroup_half8x8 sa8(half(lane) * 0.001h + half(seed * 1e-3f)), sb8(half(lane + 1) * 0.001h);
  R8(GH_DECL)
  for (uint n = 0; n < iters; ++n) { R8(GH_STEP) }
  float s = 0; R8(GH_SUM)
  out[tid] = s;
}

// ---- mixed kernels: both workloads inside one thread's / simdgroup's instruction stream ----
kernel void mix_f32_f16x4(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                          constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  float a = seed, b = seed * 1e-3f;
  half4 ha = half4(half(0.999f)), hb = half4(half(seed * 1e-3f));
  R16(F_DECL)
  R16(HV_DECL)
  for (uint n = 0; n < iters; ++n) { R16(F_STEP) R16(HV_STEP) }
  float s = 0; R16(F_SUM) R16(HV_SUM)
  out[tid] = s;
}

kernel void mix_f32_i32(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                        constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  float a = seed, b = seed * 1e-3f;
  uint ia = 1664525u + uint(seed), ib = 1013904223u + tid;
  R16(F_DECL)
  R16(I_DECL)
  for (uint n = 0; n < iters; ++n) { R16(F_STEP) R16(I_STEP) }
  float s = 0; uint t = 0; R16(F_SUM) R16(I_SUM)
  out[tid] = s + float(t);
}

kernel void mix_f16x4_i32(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                          constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  half4 a = half4(half(0.999f)), b = half4(half(seed * 1e-3f));
  uint ia = 1664525u + uint(seed), ib = 1013904223u + tid;
  R16(HV_DECL)
  R16(I_DECL)
  for (uint n = 0; n < iters; ++n) { R16(HV_STEP) R16(I_STEP) }
  float s = 0; uint t = 0; R16(HV_SUM) R16(I_SUM)
  out[tid] = s + float(t);
}

kernel void mix_sg_f32(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                       constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  simdgroup_half8x8 sa8(half(lane) * 0.001h + half(seed * 1e-3f)), sb8(half(lane + 1) * 0.001h);
  float a = seed, b = seed * 1e-3f;
  R8(G_DECL)
  R16(F_DECL)
  for (uint n = 0; n < iters; ++n) { R8(G_STEP) R16(F_STEP) }
  float s = 0; R8(G_SUM) R16(F_SUM)
  out[tid] = s;
}

kernel void mix_sg_f16x4(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                         constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  simdgroup_half8x8 sa8(half(lane) * 0.001h + half(seed * 1e-3f)), sb8(half(lane + 1) * 0.001h);
  half4 a = half4(half(0.999f)), b = half4(half(seed * 1e-3f));
  R8(G_DECL)
  R16(HV_DECL)
  for (uint n = 0; n < iters; ++n) { R8(G_STEP) R16(HV_STEP) }
  float s = 0; R8(G_SUM) R16(HV_SUM)
  out[tid] = s;
}

kernel void mix_sg_i32(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]],
                       constant float &seed [[buffer(2)]], uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  simdgroup_half8x8 sa8(half(lane) * 0.001h + half(seed * 1e-3f)), sb8(half(lane + 1) * 0.001h);
  uint ia = 1664525u + uint(seed), ib = 1013904223u + tid;
  R8(G_DECL)
  R16(I_DECL)
  for (uint n = 0; n < iters; ++n) { R8(G_STEP) R16(I_STEP) }
  float s = 0; uint t = 0; R8(G_SUM) R16(I_SUM)
  out[tid] = s + float(t);
}
)MSL";

// FMA-lane (or simdgroup MAC) work per thread per iteration, used to turn times into rates.
struct Mode { const char *name; const char *fn; double perThreadPerIter; bool simdgroup; };
static const Mode kModes[] = {
    {"f32", "f32", 16, false},         {"f32x4", "f32x4", 16 * 4, false},
    {"f16", "f16", 16, false},         {"f16x4", "f16x4", 16 * 4, false},
    {"i32", "i32", 16, false},         {"i16", "i16", 16, false},
    {"sg", "sg", 8, true},             {"sgh", "sgh", 8, true},
    {"mix_f32_f16x4", "mix_f32_f16x4", 16 + 16 * 4, false},
    {"mix_f32_i32", "mix_f32_i32", 16 + 16, false},
    {"mix_f16x4_i32", "mix_f16x4_i32", 16 * 4 + 16, false},
    {"mix_sg_f32", "mix_sg_f32", 8, true},
    {"mix_sg_f16x4", "mix_sg_f16x4", 8, true},
    {"mix_sg_i32", "mix_sg_i32", 8, true},
};

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) { std::fprintf(stderr, "usage: ceiling <mode> [rounds] [iters] [groups]\n"); return 2; }
    const std::string want = argv[1];
    const int rounds = argc > 2 ? atoi(argv[2]) : 5;
    const uint32_t iters = argc > 3 ? (uint32_t)atoi(argv[3]) : 4000;
    const uint32_t groups = argc > 4 ? (uint32_t)atoi(argv[4]) : 20 * 8 * 4;   // 20 cores x 8 x 4 resident groups
    const uint32_t tpg = 256;
    const Mode *mode = nullptr;
    for (auto &m : kModes) if (want == m.name) mode = &m;
    if (!mode) { std::fprintf(stderr, "unknown mode %s\n", want.c_str()); return 2; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion3_1;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSource options:opt error:&err];
    if (!lib) { NSLog(@"%@", err); return 1; }
    id<MTLFunction> fn = [lib newFunctionWithName:@(mode->fn)];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { NSLog(@"%@", err); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const uint32_t nthreads = groups * tpg;
    id<MTLBuffer> out = [dev newBufferWithLength:nthreads * 4 options:MTLResourceStorageModeShared];
    float seed = 0.9991f;

    // Simdgroup-level work is counted per simdgroup; per-thread work per iteration is per-thread for ALUs.
    const double simdgroups = nthreads / 32.0;
    std::vector<double> times;
    double checksum = 0;
    for (int r = 0; r < rounds + 1; ++r) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:pso];
      [e setBuffer:out offset:0 atIndex:0];
      [e setBytes:&iters length:4 atIndex:1];
      [e setBytes:&seed length:4 atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { NSLog(@"%@", cb.error); return 1; }
      const double t = cb.GPUEndTime - cb.GPUStartTime;
      if (r == 0) { // consume the output so the work cannot be eliminated; first run is a warm-up
        const float *o = (const float *)out.contents;
        for (uint32_t i = 0; i < nthreads; ++i) checksum += o[i];
      } else {
        times.push_back(t);
      }
    }
    std::sort(times.begin(), times.end());
    const double tmed = times[times.size() / 2];
    // total work = per-thread units * iters * threads (simdgroup modes: per-simdgroup units * iters * simdgroups)
    const double units = mode->simdgroup ? mode->perThreadPerIter * iters * simdgroups
                                         : mode->perThreadPerIter * iters * (double)nthreads;
    std::printf("mode=%s median_s=%.6f min_s=%.6f max_s=%.6f rounds=%d iters=%u groups=%u rate=%.4e units/s",
                mode->name, tmed, times.front(), times.back(), rounds, iters, groups, units / tmed);
    if (mode->simdgroup) {
      // one simdgroup MAC (8x8x8) = 512 MAC = 1024 flop; per iteration 8 of them per simdgroup
      std::printf(" tflops=%.3f", units * 1024.0 / tmed / 1e12);
    } else if (std::string(mode->name).find("f32") != std::string::npos || std::string(mode->name).find("f16") != std::string::npos) {
      // mix modes add both fp ops; flops = 2 * lanes for fma
      std::printf(" gflops_lane=%.3f", units * 2.0 / tmed / 1e9);
    }
    std::printf(" checksum=%.6g\n", checksum);
  }
  return 0;
}
