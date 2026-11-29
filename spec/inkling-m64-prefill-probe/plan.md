# Plan

## Data flow

`KernelCalibration::of` produces the device MoE tile threshold. `selectMoe` selects M64 only for prefill after the routes-per-expert threshold is crossed. `MoE::plan` then names existing M64 gate/up and down Metal pipelines. Decode selection is independent and remains unchanged.

```text
M4 Pro 20-core + prefill rows
          |
    routes/128 experts >= 64? -- yes --> existing M64 kernels
          | no                         no selection change for other devices
          +------------------------- 32/8-row kernels
```

## Touchpoints

- Splash `runtime/ops/KernelCalibration.hpp`: add a narrowly gated Apple9 20-core MoE threshold, preserving other calibrations.
- Splash `dev/tests/engine/execution_plans_test.cc`: boundary checks for family/core/step selection and workspace limits.
- Splash `dev/tests/engine/gguf_moe_test.mm`: existing M64 exactness path; run unchanged as a regression.
- `spec/inkling-prefill-profile/evidence/profile-{8k,16k}.log`: source measurements and exact kernel identities.
- `spec/inkling-m64-prefill-probe/evidence/`: candidate live samples, dispatch profiles, status, and footprint.

## Sequence

1. Luna implements only the 20-core calibration and selection tests in an isolated worktree. Run focused tests, fail-first sabotage, then restore and rerun. Do not load a model.
2. Coordinator reviews and commits source; build candidate with exact installed Metal libraries. Confirm binary build and M64 functions.
3. Interleave original/candidate cold prefill runs at 8K and 16K, one process at a time, with unique salts and three repetitions per arm. Capture paired data and exact physical footprint.
4. If the candidate misses speed, exactness, dispatch, or memory gates, restore original and record rejection. Otherwise keep candidate as an uninstalled, reviewed build and proceed to full acceptance.
5. Always restore the original served backend and smoke-test Studio.

## Risks and fallbacks

- The M64 path was not previously measured on a 20-core Apple9. Existing M5/M4-10 results are not a forecast for this device; only the measured A/B decides.
- M64 may increase threadgroup synchronization or have different workspace. Unit tests and exact row equivalence precede live testing; measured footprint is a hard gate.
- The installed Metal library already contains M64 functions, avoiding a Metal compiler dependency. If hashes differ or a function is absent, stop and restore baseline.

## Requirement mapping

| Requirement | Task |
|---|---|
| 1 narrow prefill selection | T1 |
| 2 device/shape boundary tests | T1 |
| 3 sabotage and regression suites | T1 |
| 4 exact installed kernels/live dispatch | T2 |
| 5 interleaved speed/memory samples | T2 |
| 6 accept or revert | T2 |
