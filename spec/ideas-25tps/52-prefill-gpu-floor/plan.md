# plan — spec/ideas-25tps/52

## Code base / ownership

- Worktree `~/.kaplumba/dev/wt-gpufloor`, branch `agent/gpufloor`, from `1d92fa3` (agent/prefill in the
  Splash repo of `~/.kaplumba/dev/wt-prefill`). Own build dir.
- **Owned:** `runtime/metal/kernels/**` (except the new `runtime/metal/kernels/shared/cpu_split.metal`, coordinator's), `runtime/metal/abi/MoE.h`, `runtime/metal/abi/Gguf.h`, `runtime/ops/MoE.*`,
  `runtime/model/ExpertStore.*`, `runtime/model/Qwen4Steps.*`, `runtime/model/Qwen4ExpTarget.*`,
  `runtime/model/QwenTarget.*`, `runtime/model/Runtime.cpp` (prefill paths), `runtime/engine/Scheduler.cpp`,
  dev/benchmarks + dev/tests for kernels.
- **Not owned (coordinator, spec 51):** `runtime/ops/LinearGguf.cpp`, `runtime/ops/Linear.hpp`,
  `runtime/ops/Linear.cpp`, new `runtime/ops/CpuPrefillSplit.*`, `runtime/metal/MetalBackend.*`, `runtime/metal/kernels/shared/cpu_split.metal`, Makefile/native.mk entries for those.
  If a change needs them, write the proposal in implementation_notes.md and tell the coordinator.

## Harness

- spec 49 `bench/run.py` (paste5k / paste8k / followup arms `NAME:K=V;K=V`, `BIN=`), `bench/ident.py`
  (greedy identity), env for expert-major: `SPLASH_PREFILL_EXPERT_MAJOR=1 SPLASH_PREFILL_ARENA_ROWS=2048
  SPLASH_PREFILL_GROUP_CHUNKS=3` (+ spec 49's lend settings, see its notes), `SPLASH_GPU_OP_TIMES=1` for
  per-op times.
- spec 50 microbenchmarks: `dev/benchmarks/gguf_moe_benchmark.mm` (`GGUF_MOE_DUMP`, `GGUF_MOE_PREFILL_ONLY`,
  `GGUF_MOE_ROWS` were in a removed scratch worktree — re-add as needed), `gguf_projection_benchmark.mm`
  (`SPLASH_BENCH_DUMP`), `sg_peak_benchmark.mm` (7.7 TFLOPS practical peak).

## Order

T0 profile + ranking → T1 MoE kernels → T2 dispatch-serialisation fusions → T3 attention/GDN/indexer →
T4 dead layer-47 compute → T5 end-to-end ABAB + identity + footprint + decode.

### Amendment 2026-11-16 (coordinator directive after T0): SSD stall first

T0 showed 4.16 s of GPU idle in the MoE phases (SSD-bound subsets) and 5.44 GB of cross-layer read-ahead dropped unused.
Before T1, in owned files (`model/ExpertStore.*`, `model/Runtime.cpp` prefill sizing):
- T2a: a long expert-major command's read-ahead keeps what it read (carried groups across plans; a stage keeps the places
  of groups a later subset or the next block loads; one extra empty subset; full-remaining-list plans), env
  `SPLASH_PREFILL_CARRY_AHEAD=1`. Identity: read scheduling only -> top-k logits bitwise equal; sabotage = stage a
  carried group from a wrong offset.
- T2b: the slot lend also grows the expert staging to `SPLASH_PREFILL_STAGING_PLACES` places for the command (paid with
  further lent slots: footprint unchanged), restored before the slots; lend/restore copies run on 8 threads.
- T4 is built alongside (env `SPLASH_PREFILL_LIVE_LAST=1`); the store skips the blind read of the last block under it.

## Risks

- MoE kernel changes are shared with decode (moe_gguf.metal m8 tiles): keep prefill instances separate.
- The coordinator runs model benchmarks for spec 51 too: one model process at a time (engine lock).
