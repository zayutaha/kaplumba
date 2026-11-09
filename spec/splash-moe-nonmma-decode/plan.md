# plan — splash-moe-nonmma-decode

## Architecture
```
decode MoE layer (SPLASH_MOE_TILE=nm)            staged today
  route -> group -> moe_gather_table16           route -> group -> moe_gather_rows
  moe_gu_nm_<routed fmt>  (gate+up fused, 128 thr) moe_expert_gguf_m8_gate_up (gate+up fused, MMA)
  moe_prepare_table16     (intermediate -> T16)  (none)
  moe_dn_nm_<routed fmt>  (down, 128 thr)        moe_expert_gguf_m8_a
  combine                                         combine
```
Lane = output column, one simdgroup = 32 columns, 64 columns per threadgroup, K split in 2 slices (c1k2, 128 threads, slices
added in slice order through threadgroup memory). Each lane walks K alone: loads the group payload, decodes each 8-weight chunk
once into fp32, 8 fma per live row against the Table16 bf16 activations; rows run in blocks of 4 (NR = 1..4 compile-time,
rows 5-8 in a second block). No MMA, no simd_sum, no barrier in the K loop. Batch invariance: every (row, column) is a private
register chain whose operation order is a compile-time constant independent of NR, of the row's index and of the tile's other
rows (`#pragma clang fp reassociate(off)`, explicit fma).

## Touchpoints (engine tree)
| file | current | change |
|---|---|---|
| `runtime/metal/kernels/common/moe_nm.h` (new) | - | the nm kernel templates (gate/up fused, single-stream for shared tile and down), `NM_*` macros, dbg twins |
| `runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal` | register tile + `moe_expert_gguf_sg_*` | `#include "moe_nm.h"` at the end + instantiations (one .metal so no duplicate symbols; headers in common/ are dependency-tracked) |
| `runtime/ops/MoE.hpp` | `MoeGgufTile {Staged,Register,Hybrid}`; `moeGgufTile()` | add `NonMma`; `MoeShape::nmFormats`; `moeGgufTile(..., phase)`: env `nm` -> NonMma only for decode and only if `nmFormats`; helper `moeNmTakes(...)` host-side whitelist |
| `runtime/ops/MoE.cpp` | `addExpertGateUp/Down`, `oneGateUpPass`, `groupParams`, `workspaceFor` | NonMma: table16 gather/prepare, fused nm gate/up dispatch (64-col grid), nm down dispatch; staged/register/hybrid code untouched |
| `runtime/ops/ExecutionPlans.cpp` | `moeConfig` | prefill phase never gets NonMma |
| `runtime/model/QwenTarget.cpp` (`finish`) | computes `moeRegisterFormats` | also `moeNmFormats` over all blocks; one stderr line when nm requested and refused |
| `dev/tests/engine/{gguf_moe_test.mm,MoeFixture.hpp,execution_plans_test.cc,moe_nm_test.mm (new)}`, `dev/native.mk` | tests | NonMma tile in tile loops; fp32 twin test; policy tests |
| `dev/benchmarks/gguf_moe_benchmark.mm` | staged/register timing | nm column (Flash-Next shapes, no model) |

## Formats
Register-style per-format decode reused from `gguf_sg` (`operand<F>`, `F::grid/signs/coef/chunk`, `Shape<F>`). Added: Linear kinds
decode to fp32 code values; Q4_K/Q5_K (min per group) fold the scale into the weight, w = fma(s, code, m) per group (the MMA path
instead uses a row-sum correction); Seeded kinds (Q6_K, Q2_0) use code - zero with the group scale applied at group end.
Routed kernels are specialised per routed format (host picks the name from the block's format id); the shared expert tile
(`expert >= experts`) runs the same body with a run-time switch over the shared format set, gate and up as two single-stream passes
in the same threadgroup (gate and up of a shared expert may be in different formats).

## Memory
`MoeGgufTile::NonMma` plans are Table16 plans: `groupedSums` buffer exists as for Register (staged has 0). Measured in AC6. nm does
not read `groupedSums`; if the number is not negligible, a sums-free gather variant is the fallback task.

## Sequencing / risks
T1 kernels compile -> T2 host plumbing -> T3 gguf_moe_test -> T4 fp32 test -> T5 policy tests/bench -> T6 validate script.
Risks: (a) register pressure of the shared-format switch inside each routed kernel (check `maxTotalThreadsPerThreadgroup` >= 128
and bench vs prototype); (b) Metal compiler differences between standalone prototype and engine include set; (c) Q4_K/Q5_K fold
numerics (covered by AC3/AC4 bounds); (d) model's real activations/shapes (covered by AC7-AC9 only).
Fallbacks: if shared-format switch regresses speed, split shared tile into its own dispatch; if numerics exceed bounds, drop that
format from the whitelist (whole-model fallback applies).

## Requirement -> task map
R1 T2,T5 | R2 T1,T2 | R3 T1,T2 | R4 T3,T4 | R5 T2 (print in T5) | R6 T3,T4,T5 | R7 T7
AC1,AC2 T4 | AC3 T3 | AC4 T6 | AC5 T5 | AC6 T5 | AC7-9 T7 (run when model arrives)
