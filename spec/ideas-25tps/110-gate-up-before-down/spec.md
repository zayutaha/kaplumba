# Spec 110 — Projection-Split MoE Overlap (Gate/Up Compute Before Down Arrives)

## Goal
Hide missing-expert GPU repack and `gate + up` matrix execution behind the SSD transfer of each block's `down` projection (`~1/3` of missing expert bytes) on Apple M4 Pro decode, increasing decode `tg/s` with **zero quality loss** and **zero memory increase**.

## Background & Bottleneck Evidence (`stack-s109` / Spec 109 telemetry)
- On `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` with `stack-s109`:
  - `tg4` greedy median = `12.88 tok/s` (`peak_fp = 10.566 GiB`, `0.0 MB` swap growth).
  - `decode.total_gpu_ms = ~40,848 ms`, of which `host_wait = ~28,987 ms` (`70.9%`) and **non-overlapped GPU work = `~11,861 ms` (`53.0 ms/cycle`)**.
- Currently (`ExpertStore::load` + `MoE::add`), every streaming decode MoE block waits for **all three** projections (`gate`, `up`, `down`) of every missing expert to finish reading from SSD before the GPU repacks (`moe_expert_load`) or computes `moe_expert_gguf_m32_gate_up` (`MoeTileExecutionMissing`).
- Yet `moe_expert_gguf_m32_gate_up` reads **only `gate` (`z=0`) and `up` (`z=1`)** (`2/3` of expert bytes) and writes `scratch.expertIntermediate`; it never reads `down` (`z=2`). Meanwhile, `Spec 92` (`SPLASH_DECODE_PIPELINE`) split *across experts* (breaking consecutive-expert coalescing and still waiting for `down` per expert), yielding zero net gain (`-0.5%`).
- Projection-split overlap (`SPLASH_PROJ_OVERLAP=1`, opt-in) preserves full consecutive-expert coalescing, prioritizes `z < 2` reads ahead of `z == 2` inside `Priority::Demand`, resumes the GPU for `moe_expert_load(z=0,1)` + `addRoutedMissingGateUp` as soon as `gate + up` finish, and overlaps `moe_expert_load(gate+up)` + `addRoutedMissingGateUp` against `down`'s remaining SSD reads (`~1/3` of missing expert bytes).

## Non-Goals & Restrictions (Standing)
- **Zero quality loss:** Bit-for-bit identical 4/4 greedy outputs (`short`, `chat4`, `mid`, `paste5k`) vs `stack-s109` (`BASE`).
- **Zero memory increase:** `phys_footprint_peak <= 10.70 GiB` (no increase past `stack-s109`'s `10.566 GiB`) and `0.0 MB` swap growth.
- **No external or new hardware ever.**
- **No KV quantization / No Python in engine code.**
- **Zero Metal kernel edits required** (`moe_expert_load` already dispatches `group.z` projections via `MoeExpertLoadParams` and `sources[y*3 + z]`).

## Requirements
- **R1 (`SPLASH_PROJ_OVERLAP` & `MoE` dispatch helpers):** Add `MoE::addRoutedMissingGateUp` and `MoE::addRoutedDown` in `runtime/ops/MoE.{hpp,cpp}` and flag-gated `SPLASH_PROJ_OVERLAP=1` scheduling in `ExpertStore` (`routedByLoad` + `addLoad`) for decode `ResidentSplitOverlap` when `rounds == 1` and `!pipeRounds`.
- **R2 (Priority Ordering & Non-Blocking Projection Split):** In `loadProjGateUp`, coalesce missing experts normally, emit `z < 2` (or `piece.merged`) tasks in `guBatch` (`Priority::Demand`) and `z == 2` tasks in `downBatch` (`Priority::Demand`), wait only for `guBatch` + `deferredGu` (`z < 2`) before waking GPU `moe_expert_load(gate+up)` + `addRoutedMissingGateUp`, while `downBatch` streams concurrently on the SSD readers and `startAheadLocked()` preserves all staged `taken` places.
- **R3 (Down Finish, Validation & Fault Safety):** In `loadProjDown` (overlapped host step before `addExpertDown`), finish `downBatch` + `deferredDown` + retries + `checks()` + read-byte accounting, populate `downSources` and `downGrid` (`grid` offset 16 bytes), and handle mid-command failures / `abandon()` / `~Impl()` by draining any live `downBatch` before returning or cleaning slots.
- **R4 (Unit Tests & AGENTS.md §3.4 Sabotage):** Verify `SPLASH_PROJ_OVERLAP=1` vs `0` produces bit-identical results in `expert_store_test.mm` (plus `gguf_moe` / `model_loading` / `ssd_readers`), covers all-miss, partial-hit, zero-miss, and fault/abandon paths, and observe explicit failure under deliberate sabotage before reverting.
- **R5 (Live Identity, Footprint & Speed Benchmark):** Prove 4/4 greedy MD5 bit-identity + sabotage check, `phys_footprint_peak <= 10.70 GiB`, `0 MB` swap growth, and >= noise-clearing positive median `tg/s` gain over `stack-s109` in 3x interleaved `tg4` reps via `gpujob.py` before any deployment.

## Acceptance Criteria
1. All C++ / Metal tests (`expert-store`, `moe-resident-trace`, `gguf-moe`, `moe-hybrid`, `ssd-readers`, `model-loading`, `metal-backend`) pass cleanly with `-Werror`, including AGENTS.md §3.4 sabotage failure observation.
2. Live benchmark `run110.py` passes 4/4 greedy MD5 identity (`stack-s109` vs `B110_OFF` vs `B110_OPT`).
3. Interleaved 3-rep `tg4` shows measurable `tg/s` improvement over `stack-s109` (`BASE`) at flat `phys_footprint` and `0.0 MB` swap; deploy to `stack-s110` only if winner clears noise cleanly, else retain `stack-s109` and record honest negative/neutral result.

## Open Questions
None (user directed continuous execution without questions, all constraints clear).
