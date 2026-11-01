# T3g guarded profiler attempt

Date: 2026-11-01. Splash source commit adding the harness guard: `c9b7af4` (`dev/benchmarks/decode_profile.mm`). The profiler binary rebuilt successfully at `/private/tmp/splash-s2-integrated-build/engine-tests/decode-profile`. The existing guard test was compiled and run directly:

```text
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime \
  dev/tests/engine/process_footprint_guard_test.cpp \
  -o /tmp/splash-process-footprint-guard-test
/tmp/splash-process-footprint-guard-test
process footprint guard tests passed
```

One direct diagnostic invocation used the verified IQ3_S layout, INT8 KV, FP32 state, 9200M expert memory, 83 prompt tokens and three cycles. It had `ProcessFootprintGuard` active. The environment matched the documented DFlash/ARC/overlap/staged/one-group profile, except expert pools were shared (`SPLASH_EXPERT_ISOLATE_BLOCKS=0`) so the tool's built-in B1–B4 sweep could attempt its wider cases. No other model process was running.

The run did not complete and produced no profile output. At start, `top` showed 13 GiB unused and system swap usage 2.95 GiB. After about two minutes, `top` showed 259 MiB unused and swap at 4.05 GiB; the run was interrupted. Swap later peaked at 4.30 GiB while the process exited, and available RAM recovered. Treat all timing from this attempt as discarded. This is a host-pressure/observer-geometry failure, not evidence about the model's achievable speed or the kernel timing.

The tool always sweeps B1 through B4, even though the serving target is one lane. Before retrying, split out a B1-only profiling mode so the diagnostic preserves the production single-lane memory geometry and does not spend time on unsupported wider pools. Then rerun only after host swap/pressure is suitable; retain the process guard and serialize the model load.
