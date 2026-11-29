# Tasks

- [ ] T1 — Enable M64 only for 20-core Apple9 prefill when the Inkling route count reaches 64 per expert; add device/row/step boundary and workspace tests, run existing M64 equivalence tests and engine suite, and prove failure under old-calibration sabotage. Files: Splash `runtime/ops/KernelCalibration.hpp`, `dev/tests/engine/execution_plans_test.cc`. Do not load a model.
- [ ] T2 — Build against exact installed Metal libraries; prove M64 dispatch and run three interleaved original/candidate cold-prefill samples at 8K and 16K with sampled output parity and exact footprint. Restore original on any failed gate. Evidence: `spec/inkling-m64-prefill-probe/evidence/`.
