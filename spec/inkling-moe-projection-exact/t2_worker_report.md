# T2 worker report

## Decision and observed API facts

- **Go.** The source checkout is `d40c250ff248938edebdb91fb6124514e32daeaa`.
- Apple’s Metal Shading Language Specification lists `threadgroups_per_grid` as a kernel input attribute (Metal 1 and later), with `uint3` as a valid type, and defines it as the number of threadgroups in the grid. This is the actual dispatched grid size, including for the indirect dispatch represented by `MTLDispatchThreadgroupsIndirectArguments.threadgroupsPerGrid`.
- In this source, `MoeTileCount` already owns the indirect grid triples. `MetalBackend.mm` dispatches them through `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:` without converting the dispatch to a direct grid. The kernel builtin therefore exposes the values the grouping wrote; no host ABI, parameter struct, scratch buffer, extra binding, or launch was needed.
- Source/API references inspected: `runtime/metal/abi/MoE.h` (`MoeTileCount` and grid comments), `runtime/metal/MetalBackend.mm` (indirect dispatch), Apple [Metal Shading Language Specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) (`threadgroups_per_grid` attribute), and Apple [indirect dispatch arguments](https://developer.apple.com/documentation/metal/mtldispatchthreadgroupsindirectarguments/threadgroupspergrid).

## Changes

- `runtime/metal/kernels/common/moe_gguf_expert_tile.h`: added `moe_gguf_diagonal_group`. For a grid width `W`, it maps `(x, y)` to `((x + y) mod W, y)` using overflow-safe modular addition. For each fixed `y`, this is a bijection over all `x` in `[0, W)`, and it leaves the expert tile coordinate unchanged.
- `runtime/metal/kernels/shared/moe_gguf.metal`: both the production GGUF down and merged gate/up entry points receive `[[threadgroups_per_grid]]` and use the mapped coordinate. Their compile-time kernel function types include the Metal builtin argument; this is a kernel argument declaration, not a host buffer or ABI struct change. All M8/M32 and sibling instantiations use those entry points. The inner K walk, accumulation sequence, activation, stores, and rounding are untouched. No scratch, persistent allocation, host dispatch, route, weight, KV, sampler, or cache code changed.
- `dev/tests/engine/gguf_moe_test.mm`: `runPlan` now requires the named production M8 or M32 gate/up and down pipeline when those tile sizes are selected. The existing test then compares the production output bit-for-bit against its full-grid two-pass test reference via `memcmp`, and also checks repeated production runs. M8 decode and M32 prefill plans reach this assertion. The two-pass helper substitutes only test gate/up pipelines; the production down path remains under test.
- `spec/inkling-moe-projection-exact/t2_worker_report.md`: this report.

## Exactness reasoning and limits

The mapping only changes which independent `(column tile, expert tile)` coordinates execute at each grid coordinate. Every original coordinate appears exactly once, including non-square grids; `y` is unchanged, so it selects the same routed expert tile. Each output column and its K inputs still run in the original order in one threadgroup, with the same per-step operations and BF16 rounding. No cross-threadgroup reduction or shared state joins these outputs. This proves schedule-level arithmetic preservation. The targeted GPU test still needs to confirm exact output bits on the actual Metal compiler/device.

## Test and remaining coordinator work

- **Not run here:** no build or GPU test was run, as required by worker rules.
- Focused command for T3, from the source checkout root: `make -f dev/Makefile build/engine-tests/gguf-moe`, then run `gguf-moe` with `build/engine-tests/production-and-test.metallib` using the checkout’s configured `METAL_TEST_ENV` wrapper (see `t1_source_audit.md` for the canonical invocation details).
- T3 still needs to run that test, deliberately sabotage the changed production coordinate mapping and observe the named exactness comparison fail, restore the source, then run the required regression tests and verify the build ID. No sabotage was performed by this worker.
- T4/T5 profile, matched Studio A/B, memory, service, and acceptance work remains coordinator-owned.

## Working tree

Changed source files: `runtime/metal/kernels/common/moe_gguf_expert_tile.h`, `runtime/metal/kernels/shared/moe_gguf.metal`, and `dev/tests/engine/gguf_moe_test.mm`. No files were staged or committed.
