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

The tool initially swept B1 through B4 despite the one-lane serving target. This was corrected in Splash commit `b9b6b00` with `--max-width 1..4` (default `4`), limiting lane setup, KV extents and the width loop. The instrumented profiler rebuilt at SHA-256 `31307d4e0f1fecf29b238b6b61557bf6b016c4613aaa7f9b5eba957d71eaa58e`. Parser boundaries and fail-first behavior are recorded in T3g.2.

## B1-only retry

The guarded IQ3_S B1-only invocation used isolated pools (`SPLASH_EXPERT_ISOLATE_BLOCKS=1`), the same 9200M / INT8 / FP32 / ARC / overlap / staged settings, 83 prompt tokens, three cycles and `--max-width 1`. It exited before profiling the first cycle: `decode-profile: unable to allocate a lane's state: host memory reserve protected`. System swap was 2.22 GiB before and 2.51 GiB after; no other model process was running. No fused/per-dispatch timing was produced. Do not bypass the governor or count this as an engine throughput result. Retry only when host headroom supports the guarded lane allocation.
