# Implementation notes

## 2026-11-29

- T1 profile showed existing `moe_expert_gguf_m32_gate_up_s0_softcap4_25` + `moe_expert_gguf_m32_down_s0` consume 55.6% of 8K and 53.4% of 16K prefill GPU time.
- Splash source `runtime/ops/KernelCalibration.hpp` already documents M64 selection evidence on other devices, but `KernelCalibration::of` assigns `kThirtyTwoRowMoe` to every Apple9 device. Comments explicitly say Apple9 10-core M4 saw no gain; 20-core Apple9 is unmeasured. This task tests only 20-core Apple9.
- Exact installed Metal library has both `moe_expert_gguf_m64_gate_up_s0_softcap4_25` and `moe_expert_gguf_m64_down_s0`; no Metal source or compiler dependency is planned.
