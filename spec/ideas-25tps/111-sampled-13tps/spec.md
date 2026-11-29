# Spec 111: Lossless Sampled Multi-Turn Acceleration to >= 13.0 tok/s

**Date:** 2026-11-25
**Baseline binary:** `~/.kaplumba/bin/stack-s110/splash` (commit `e9f7a3e`, worktree `wt-111`)
**Target model:** `~/.kaplumba/models/splash-iq3-abliterated` (`Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`, GGUF streaming, no pre-packed dir)

---

## Goal

Accelerate sampled multi-turn chat in [`splash-chat`](file:///Users/zayaantaha/.kaplumba/bin/splash-chat) (`nothink` mode: `temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`, `SPLASH_DRAFT_MATCH_SAMPLER=1`) to **`>= 13.0 tok/s` median (`tg4`)** with zero quality loss, identical greedy bit-exact behavior, and zero memory regression.

---

## Non-goals / Restrictions

1. **Zero quality loss:**
   - Greedy deterministic outputs must remain bit-identical (`4/4` MD5 match across `short`, `chat4`, `mid`, `paste5k`) relative to baseline `stack-s110`.
   - Sampled speculative verification must remain distribution-exact: any draft proposal temperature scaling or penalty timing change (`SPLASH_DRAFT_TEMP_SCALE`, `SPLASH_DRAFT_MATCH_PENALTIES`) must pass exact transformed proposal probabilities (`q_probs`) to target rejection sampling (`u * q < p`, residual `p - q`), with zero verifier relaxation.
2. **No memory regression:**
   - `--expert-memory 4650M --max-cache-disk 0 --ple-memory 25165824` budget retained.
   - `cur_fp <= 9.720 GiB` and `peak_fp <= 10.620 GiB` (well below baseline peak `10.594 GiB` target margin and 18 GiB admission ceiling), `0.0 MB` swap growth, measured via `footprint -f bytes --noCategories` and `vm.swapusage`.
3. **No Python in engine code**, no drafter retraining, no KV quantization below existing `--kv-format int8`, no new/external hardware assumptions.
4. **Sequential single-model GPU execution only** via `spec/ideas-25tps/bench_common/gpujob.py`.

---

## Requirements

- **R1 (Sampled Drafter + Verify Window Tuning):** Identify and enable lossless sampled runtime settings (`SPLASH_VERIFY_SAMPLED_MAX_ROWS=8`, `SPLASH_DRAFT_TEMP_SCALE=1.2`, `SPLASH_DRAFT_MATCH_PENALTIES=2`, `SPLASH_EXPERT_TOKEN_TABLE=1`, `SPLASH_AHEAD_READERS=6`, `SPLASH_READER_SPIN_US=200`, `SPLASH_EXPERT_LRFU_HALF_LIFE=2048`, `SPLASH_PACKED_MERGE=spec`, removing `-7.8%` regression flag `SPLASH_SPLIT_INVARIANT=1`) verified distribution-exact and bit-identical in greedy mode.
- **R2 (`SlotRecycler` `O(log N)` LRFU Victim Selection):** Replace the `O(N)` linked-list + hash-table scan inside `SlotRecycler::lowestScore()` with an exact indexed min-heap maintaining strict `(potential, oldest-in-recent)` tie-breaking parity with zero hot-path allocations.
- **R3 (`SsdReaders` 3-Tier Demand Priority):** Extend `SsdReaders::Priority` with `CriticalDemand > Demand > Speculative` so Gate/Up demand pieces always preempt Down demand pieces on shared SSD worker queues, and both demand tiers preempt speculative lookahead reads, without altering demand timeout budgets or speculative starvation protections.
- **R4 (`ExpertStore` Unblocked Projection-Split Critical Path):** Update `SPLASH_PROJ_OVERLAP=1` in `ExpertStore::Impl::stage()` / `stageDown()` so:
  - `guReads` and `againGu` issue at `Priority::CriticalDemand`, `downReads` and `againDown` issue at `Priority::Demand`.
  - `stage()` resolves only `gu` pieces and waits only on `guBatch` + `againGu` before returning immediately to launch GPU `load(gu) + gate_up`.
  - `resolveDeferredDown()` and `launchEarly()` execute inside `stageDown()` in strict order (`resolveDeferredDown()` before `launchEarly()` / `retireAhead()`) overlapped with GPU `gate_up` and SSD `downBatch`, while guarding error/drain paths (`drainProj()`).
- **R5 (Profile-Driven Critical-Path Closure, if needed):** Measure `T1 + T2 + T3` on GPU via `gpujob.py`; if `tg4` median is `< 13.2 tok/s`, profile remaining `work_ms` / `host_spin_gpu_ms` bottlenecks (e.g., `stageDown` ordering vs `againDown`, lookahead wait/overlap, or host-step dispatch overhead) and implement `T4` without violating R1–R3.
- **R6 (Verification & Sabotage Proof):** Every C++ optimization (`T1..T4`) has exhaustive unit/parity/failure tests verified by explicit §3.4 code sabotage (deliberately break invariant -> observe test failure -> revert sabotage) and Release `-Werror` + `MTL_SHADER_VALIDATION=1` + ASan/TSan checks where applicable.
- **R7 (Deployment):** Package verified release binaries under `~/.kaplumba/bin/stack-s111/` with `PROVENANCE.txt`, update `~/.kaplumba/bin/splash-chat`, prove `>= 13.0 tok/s` `tg4` median in interleaved `>= 3`-rep A/B vs current `splash-chat` (`stack-s110`), prove 4/4 greedy MD5 bit-identity, clean up worktrees/scratch artifacts, and commit spec deliverables.

---

## Acceptance Criteria

1. Interleaved `>= 3`-rep `tg4` (`nothink` sampled mode) benchmark via `gpujob.py` demonstrates **`stack-s111` median >= 13.0 tok/s** over current `splash-chat` baseline (`stack-s110`).
2. `4/4` greedy MD5 hashes (`short`, `chat4`, `mid`, `paste5k`) are bit-identical between `stack-s110` and `stack-s111` (including positive sabotage verification that altering output changes MD5).
3. `cur_fp <= 9.720 GiB`, `peak_fp <= 10.620 GiB`, `0.0 MB` swap growth.
4. All CPU & Metal engine unit tests pass (`-Werror`, `MTL_SHADER_VALIDATION=1`), every new test passed §3.4 sabotage checks, and [`splash-chat`](file:///Users/zayaantaha/.kaplumba/bin/splash-chat) works live end-to-end.

---

## Open Questions

None.
