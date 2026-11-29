# Implementation notes

## 2026-11-29

- T1 profile showed existing `moe_expert_gguf_m32_gate_up_s0_softcap4_25` + `moe_expert_gguf_m32_down_s0` consume 55.6% of 8K and 53.4% of 16K prefill GPU time.
- Splash source `runtime/ops/KernelCalibration.hpp` already documents M64 selection evidence on other devices, but `KernelCalibration::of` assigns `kThirtyTwoRowMoe` to every Apple9 device. Comments explicitly say Apple9 10-core M4 saw no gain; 20-core Apple9 is unmeasured. This task tests only 20-core Apple9.
- Exact installed Metal library has both `moe_expert_gguf_m64_gate_up_s0_softcap4_25` and `moe_expert_gguf_m64_down_s0`; no Metal source or compiler dependency is planned.

## T1/T1b completion

- T1 source commit in isolated Splash checkout: `1386cd1` (`runtime/ops/KernelCalibration.hpp`, `dev/tests/engine/execution_plans_test.cc`). Focused CPU execution-plan tests passed, including Apple9 core/row boundaries and old-calibration fail-first sabotage. Full engine/M64 legacy tests remain unavailable: selected CLT lacks `xcrun metal`; test runner also requires absent `gguf_moe_test_m8_gate` in the installed metallib.
- T1b source/evidence commit: `5734f9a`. Extended `dev/benchmarks/gguf_moe_benchmark.mm` with `compare-m64`. It dispatches production M32/M64 kernels and reports encoded pipeline names. Deterministic synthetic fixture: H=2304, I=1152, E=128, topK=8, AF4G64 weights, BF16 inputs, 1,024 and 2,048 rows. Both outputs were byte-identical. Corrupting one M64 output bit caused expected mismatch at byte 2,359,296 and exit 1; clean parity reran successfully afterward.
- Benchmark build command: `xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc dev/benchmarks/gguf_moe_benchmark.mm /tmp/inkling-m64-prefill-t1-build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -o /tmp/inkling-m64-prefill-t1-build/engine-tests/gguf-moe-benchmark`. The standard Make prerequisite failed because `xcrun` cannot find `metal`; direct link used an existing engine archive and exact installed production metallib.
- T1b demonstrates production-kernel output parity only for generated fixture data. It does not prove exact GGUF weight/model parity or prefill speed. Do not deploy before T2 live exactness, dispatch, memory, and A/B gates.
