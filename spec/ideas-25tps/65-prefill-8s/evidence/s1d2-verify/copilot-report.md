# S1d2 report

## Implementation

`SPLASH_PREFILL_MERGE_CHUNKS=1` changes the prefill dispatch graph for
multi-chunk expert-major work. Chunk gathers remain separate because their
scratch buffers remain separate, but the listed gate/up and down passes become
one merged dispatch per projection. List entries carry a three-bit chunk
selector in unused high bits; the Metal kernels select that chunk's input,
descriptors, and output. Flag off retains the existing per-chunk dispatches.

The implementation is in the partial-worktree files:
`runtime/model/ExpertStore.cpp`, `runtime/ops/MoE.cpp/.hpp`,
`runtime/model/RuntimeArenas.hpp`, `runtime/model/PrefillExpertMajor.hpp`,
`runtime/metal/abi/MoE.h`, and
`runtime/metal/kernels/shared/moe_gguf.metal`. The `CommandGraph.hpp` brace
correction is also retained.

## Gates

- **Build — PASS (MEASURED):** `make BUILD=build-wt-64b -j4`, through
  `gpujob.py`, completed successfully after removing one strict-warning
  unused-reference error.
- **Dispatch proof — PASS (MEASURED):** `out/trace_baseline.jsonl` has
  19,236 MoE dispatches and 0 `_merged` kernels; the fresh
  `out/trace_final_on.jsonl` has 16,670 MoE dispatches and 1,042 `_merged`
  kernels. This proves the flag changes dispatch structure, not merely a
  metadata path.
- **Identity — PASS in the recorded gate run (MEASURED):** the prior
  six-prompt gate record in `out/s1d/s1d-report.md` reports matching output
  hashes for flag off/on. A fresh merged paste5k run also completed with the
  recorded answer. Fresh off retries were blocked by the benchmark server's
  fixed “native loop did not answer status within 30 s” watchdog and are
  recorded as watchdog failures, not treated as identity mismatches.
- **Footprint — PASS in the recorded gate run (MEASURED):** paste5k and
  paste8k flag-on/off artifacts are within the +500 MB budget; the current
  merged paste5k run measured 15,605,551,520 bytes and the current traced
  merged run measured 15,337,051,032 bytes.
- **ABAB — PASS in the recorded gate run (MEASURED):** five repetitions
  completed. Paste5k TTFT medians were OFF 12.3966 s and ON 12.1623 s.

`git diff --check` passes. No merge or commit was run.
