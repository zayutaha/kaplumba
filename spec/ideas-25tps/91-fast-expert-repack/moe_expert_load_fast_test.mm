// Bitwise-equality test for moe_expert_load vs moe_expert_load_fast (spec 91 R2).
// Tests random staging bytes, several job counts (1, 2, 7, 16), random slot maps,
// every format in gguf_repack_group, real Qwen MoE shapes and a small shape.
// Compares full arena buffers old vs fast. Pre-filled with sentinel 0xDE to catch unwritten bytes.

#include "GgufFormatReference.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/MoE.h"
#include "ops/MoE.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace splash;
using namespace gguf_reference;
using splash::metal::CommandGraph;
using splash::metal::IndirectGrid;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;

namespace {

constexpr uint8_t kSentinel = 0xDE;

struct TestShape {
  const char *name;
  uint32_t gu_rows;
  uint32_t gu_cols;
  uint32_t dn_rows;
  uint32_t dn_cols;
};

const TestShape kShapes[] = {
    {"real_qwen_moe", 768, 2048, 2048, 768},
    {"small_shape", 64, 256, 64, 256},
};

const Fmt kFormats[] = {
    IQ3S,
    IQ3XXS,
    Q4K,
    Q5K,
    Q6K,
    Q80,
    IQ4XS,
    BF16,
};

const uint32_t kJobCounts[] = {1, 2, 7, 16};

bool runTestConfiguration(MetalBackend &backend, Fmt fmt, const TestShape &shape, uint32_t jobs, std::mt19937 &rng) {
  struct Proj {
    Fmt f;
    uint32_t rows, cols;
  };
  const Proj proj[3] = {
      {fmt, shape.gu_rows, shape.gu_cols},
      {fmt, shape.gu_rows, shape.gu_cols},
      {fmt, shape.dn_rows, shape.dn_cols},
  };

  MoeExpertLoadParams params{};
  uint64_t rowBytes[3], srcBytes[3], arenaOff = 0;
  for (int z = 0; z < 3; ++z) {
    const QuantFormat &q = kQuantFormats[proj[z].f];
    const uint32_t G = proj[z].cols / 32;
    rowBytes[z] = uint64_t(proj[z].cols / q.block_elements) * q.block_bytes;
    srcBytes[z] = rowBytes[z] * proj[z].rows;
    MoeExpertLoadProjection &p = params.projections[z];
    p.format = uint32_t(proj[z].f);
    p.rows = proj[z].rows;
    p.columns = proj[z].cols;
    p.row_bytes = uint32_t(rowBytes[z]);
    const uint64_t sizes[3] = {
        uint64_t(proj[z].rows) * G * q.plane0_bytes,
        uint64_t(proj[z].rows) * G * q.plane1_bytes,
        uint64_t(proj[z].rows) * (G / q.meta_groups) * q.meta_bytes,
    };
    for (int k = 0; k < 3; ++k) {
      p.planes[k] = arenaOff;
      p.slot_bytes[k] = sizes[k];
      arenaOff += sizes[k] * jobs;
      arenaOff = (arenaOff + 255) / 256 * 256;
    }
  }

  const uint64_t perExpert = srcBytes[0] + srcBytes[1] + srcBytes[2];
  const uint64_t stagingBytes = perExpert * jobs;
  const uint64_t arenaBytes = arenaOff;

  auto staging = backend.allocateBuffer(stagingBytes, metal::BufferStorage::Shared, "staging");
  auto arena_old = backend.allocateBuffer(arenaBytes, metal::BufferStorage::Shared, "arena_old");
  auto arena_fast = backend.allocateBuffer(arenaBytes, metal::BufferStorage::Shared, "arena_fast");
  auto slots = backend.allocateBuffer(jobs * sizeof(uint32_t), metal::BufferStorage::Shared, "slots");
  auto sources = backend.allocateBuffer(jobs * 3 * sizeof(uint64_t), metal::BufferStorage::Shared, "sources");
  auto grid = backend.allocateBuffer(4 * sizeof(uint32_t), metal::BufferStorage::Shared, "grid");

  // Pre-fill both arenas with sentinel to catch unwritten bytes.
  std::memset(arena_old.contents(), kSentinel, arenaBytes);
  std::memset(arena_fast.contents(), kSentinel, arenaBytes);

  // Generate random staging bytes valid for the format.
  std::vector<uint8_t> n0 = makeNative(proj[0].f, proj[0].rows, proj[0].cols, rng);
  std::vector<uint8_t> n1 = makeNative(proj[1].f, proj[1].rows, proj[1].cols, rng);
  std::vector<uint8_t> n2 = makeNative(proj[2].f, proj[2].rows, proj[2].cols, rng);

  auto *s = static_cast<uint8_t *>(staging.contents());
  auto *src = static_cast<uint64_t *>(sources.contents());
  auto *sl = static_cast<uint32_t *>(slots.contents());

  // Random slot permutation (e.g. shuffled slot mapping).
  std::vector<uint32_t> slotMap(jobs);
  std::iota(slotMap.begin(), slotMap.end(), 0);
  std::shuffle(slotMap.begin(), slotMap.end(), rng);

  for (uint32_t j = 0; j < jobs; ++j) {
    uint64_t off = perExpert * j;
    const std::vector<uint8_t> *n[3] = {&n0, &n1, &n2};
    for (int z = 0; z < 3; ++z) {
      if (srcBytes[z] == 0) continue;
      std::memcpy(s + off, n[z]->data(), srcBytes[z]);
      // Vary payload per expert while maintaining valid format data
      for (uint64_t i = 0; i < 256; ++i) {
        s[off + (i * 7919 + j * 131) % srcBytes[z]] ^= uint8_t(rng());
      }
      src[j * 3 + z] = off;
      off += srcBytes[z];
    }
    sl[j] = slotMap[j];
  }

  // Setup indirect grid.
  auto *dim = static_cast<uint32_t *>(grid.contents());
  dim[0] = splash::ops::MoE::expertLoadGroups(params);
  dim[1] = jobs;
  dim[2] = 3;

  // Run OLD kernel into arena_old.
  {
    CommandGraph graph_old;
    graph_old.add("moe_expert_load", {staging, arena_old, slots, sources}, params,
                  {dim[0], jobs, 3}, IndirectGrid{grid, 0}, {MOE_EXPERT_LOAD_THREADS, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph_old.dispatches()).wait());
  }

  // Run FAST kernel into arena_fast (via SPLASH_EXPERT_LOAD_KERNEL=fast).
  {
    setenv("SPLASH_EXPERT_LOAD_KERNEL", "fast", 1);
    CommandGraph graph_fast;
    splash::ops::MoE::addExpertLoad(graph_fast, staging, arena_fast, slots, sources, params, jobs,
                                    IndirectGrid{grid, 0});
    static_cast<void>(backend.submitCommandAsync(graph_fast.dispatches()).wait());
    unsetenv("SPLASH_EXPERT_LOAD_KERNEL");
  }

  // Compare buffers.
  const auto *old_ptr = static_cast<const uint8_t *>(arena_old.contents());
  const auto *fast_ptr = static_cast<const uint8_t *>(arena_fast.contents());

  // First verify old kernel actually wrote something (sentinel was overwritten).
  bool old_wrote = false;
  for (uint64_t i = 0; i < arenaBytes; ++i) {
    if (old_ptr[i] != kSentinel) {
      old_wrote = true;
      break;
    }
  }
  if (!old_wrote) {
    std::fprintf(stderr, "FAIL: format %s shape %s jobs %u: old kernel did not write any bytes!\n",
                 kQuantFormats[fmt].name, shape.name, jobs);
    return false;
  }

  // Byte-for-byte equality check.
  for (uint64_t i = 0; i < arenaBytes; ++i) {
    if (old_ptr[i] != fast_ptr[i]) {
      std::fprintf(stderr,
                   "MISMATCH: format %s, shape %s, jobs %u at byte offset %llu: old=0x%02X fast=0x%02X\n",
                   kQuantFormats[fmt].name, shape.name, jobs, static_cast<unsigned long long>(i),
                   old_ptr[i], fast_ptr[i]);
      return false;
    }
  }

  return true;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) {
      std::fprintf(stderr, "usage: moe-expert-load-fast <metallib>\n");
      return 2;
    }

    MetalBackend backend(argv[1]);
    std::mt19937 rng(42);

    int total = 0;
    int passed = 0;

    for (const auto &shape : kShapes) {
      for (const auto &fmt : kFormats) {
        for (const uint32_t jobs : kJobCounts) {
          total++;
          const bool ok = runTestConfiguration(backend, fmt, shape, jobs, rng);
          if (ok) {
            passed++;
          } else {
            std::fprintf(stderr, "moe_expert_load_fast_test: FAILED on %s, %s, jobs=%u\n",
                         kQuantFormats[fmt].name, shape.name, jobs);
            return 1;
          }
        }
      }
    }

    std::printf("moe_expert_load_fast_test: PASS (%d/%d configurations verified bitwise-identical)\n",
                passed, total);
  }
  return 0;
}
