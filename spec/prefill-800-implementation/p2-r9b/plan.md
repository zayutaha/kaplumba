# Technical plan

## Data flow

Baseline: current `Runtime::preparePrefill` emits the P0 chunk vector. Each chunk owns its MoE input/gather/route/tile/intermediate/output scratch and runs its routed subset. Candidate: build a group-level expert tile map over those same chunks; each routed entry identifies `(chunk, row, route slot, expert)`. The grouped gather reads only the referenced chunk's source row. Expert math may share tile launches across chunks, but per-token route and combine order and all chunk-local model/state transitions remain unchanged. Compare outputs before any integration.

## Touchpoints and ownership

- P2 agent owns only `runtime/ops/MoE.cpp`, `runtime/model/ExpertStore.cpp`, `runtime/model/RuntimeArenas.hpp`, `runtime/model/Model.hpp`, and the exact MoE Metal kernels/probe source discovered during T1. Do not edit CPU split files or `runtime/main.mm`.
- Baseline is T11-integrated source plus the reviewed P0 lock/guard commit. Start P2 worktree at that committed source; use its own `BUILD=/tmp/kaplumba-800-p2-build`.
- Evidence appends under `spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/`; no edits to frozen P0 evidence.

## Interface and memory design

A route descriptor must identify its original chunk and row; no concatenated activation buffer is needed if the gather can select among bound chunk inputs. If group-level grouped-input or intermediate/output buffers replace per-chunk buffers, retain the current total arena budget and prove no asynchronous consumer outlives the range being aliased. Preserve exact expert route sequence and per-token combine order. Never increase `prefillTokenBudget` or merge prompt/cache commands. Record checked byte counts at allocator page granularity and the interval from producer completion to last GPU reader before aliasing.

The T10b notes estimated ~2.0k group tiles at 4,788 tokens versus ~3.4k across three chunks, with a predicted −0.47 s MoE gain. P0 observed 4,713 tokens; route distribution and T11 tail changes make the old tile/time numbers non-transferable until recalculated.

## Sequence and gates

1. T1 read P0 evidence and identify actual route recorder, per-route probe and first-submit precompile route; compute route/padding ledger and candidate memory map. No build/GPU/model run.
2. T2 precompile only required kernel variants, then run the GPU-only per-route A/B probe and sabotage. Record timeout as unresolved. No model load.
3. T3 if exact and footprint plan passes, implement smallest change, run unit/kernel proof and sabotage, and commit.
4. T4 after T3, paired kernel ABAB ≥5. Keep MoE only if median gain ≥3% and ≥4/5 faster.
5. T5 only after T4, coordinator leases one direct model run; run full identity, model paired speed, paste8k/follow-up and `phys_footprint` gates. Commit/merge only if all pass.

## Requirement mapping

| Requirement | Task |
|---|---|
| Route/padding and T9 estimate recalculation | T1 |
| Scratch lifetime and footprint proof | T1 |
| Per-route equality and sabotage | T2 |
| Smallest implementation and per-route reproof | T3 |
| Isolated paired kernel gate | T4 |
| End-to-end answer/speed/memory/follow-up gate | T5 |

## Risks and fallback

- Cross-chunk grouping may alter reduction/atomic order even when each chunk's rows remain intact; compare actual per-route outputs before integration.
- Multi-source gather may add pointer selection, lose cache locality, or require buffers whose lifetimes overlap. If page-rounded peak exceeds baseline, stop.
- Current first pipeline submit timed out 8/8 at 120 s. Precompile the exact variants first; no performance conclusion from a timeout.
- If measured padding reduction is small after T11, keep existing per-chunk path and report the recalibrated upper bound.
