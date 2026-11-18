# S2b report: production CPU shared-expert prefill dispatch

## Scope

S2b wires the S2a whole-job CPU shared expert into streamed prefill routing. The
feature is disabled unless `SPLASH_CPU_SHARED_EXPERT=1`; the existing
`SPLASH_PREFILL_CPU_SPLIT` path remains independent. The CPU job waits for
routing, places its result after the routed tiles, and the GPU waits before
the routed combine. Shared tiles are omitted from streamed expert loading only
when the feature is enabled. `SPLASH_CPU_SHARED_EXPERT_SABOTAGE=1` is
diagnostic-only.

## Gates

| Gate | Result | Evidence |
|---|---|---|
| Build | **PASS** | Forced `make -B -j2 BUILD=build-wt-65s2 build-wt-65s2/splash` through `gpujob.py`; clang/Metal `-Wall -Wextra -Werror` completed successfully. |
| Flag-off identity | **PASS** | `SPLASH_CPU_SHARED_EXPERT=0`; `short` and `chat4` hashes matched baseline: `6da908628e8e94c681eeb7d13b395863`, `c351f25aec70024bfccf3b8a4b4fe762`. |
| Flag-on identity | **PASS** | `SPLASH_CPU_SHARED_EXPERT=1`; `short`, `chat4`, and `paste5k` matched the same baseline hashes, including `47452f3071195907d4b76af5ab70ec7e` for `paste5k`. |
| Sabotage detection | **PASS** | `SPLASH_CPU_SHARED_EXPERT=1 SPLASH_CPU_SHARED_EXPERT_SABOTAGE=1`; the `short` output changed to the detected sabotage result (`9576c4039d2a69139cf786ecab30dfb0`). |
| CPU execution | **PASS** | The long-run server log records shared jobs 1, 100, 200, and 300; measured host totals reached 2,218.7 ms. |

The timing probe was run through `gpujob.py` for five requested repetitions.
The final recorded `paste5k` TTFT was 11.3 s with the flag off and 11.0 s
with it on; these are **MEASURED** single final-run log values, not an ABAB
median, so no stronger timing claim is made.

`make test-engine-cpu` was also run through `gpujob.py`. Its CPU tests reached
`model-execution-plans` but failed the existing assertion “the slot-limited
prefill rows are not floor((slots - 32) / experts per token)”; the preceding
GGUF planner, linear-plan, attention-sweep, backend-benchmark, workspace,
ANE, execution-plan, and model-planning checks passed. This failure is outside
the S2b dispatch code and is recorded rather than suppressed.

## Changed implementation

- Added the shared-expert feature flag and lifecycle to `CpuColumnSplit`.
- Added the per-prefill event value to `PrefillStep`.
- Started the CPU shared job after MoE routing in Qwen, Qwen4Exp, and Flint
  prefill targets; ended it before routed combine.
- Accounted for routed tile count when locating shared output rows.
- Prevented streamed shared tiles from being loaded when the CPU path owns
  them.

