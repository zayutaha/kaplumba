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

The guarded IQ3_S B1-only invocation initially exited before profiling with `host memory reserve protected`; swap rose from 2.22 to 2.51 GiB. Source inspection found the harness never marked its governor as serving, unlike production `RuntimeResources.mm::connectToGovernor`. Splash commit `ad0fa0f` fixed that lifecycle; the focused memory governor test passed. After that fix, the isolated run passed lane-state allocation but failed on an 86-slot pool while pre-filling all 83 tokens in one chunk. The source task later added bounded prefill and decode-only attribution; no profile output from these attempts is valid.

## Latest guarded attempt

Splash commit `c096d35` adds isolated prefill chunks of at most eight rows and skips prefill dispatch replay with `--decode-only`. The guarded invocation used `--max-width 1 --decode-only`, 83 prompt tokens, three cycles, isolated pools, INT8 KV, FP32 state and 9200M expert memory. After 24 seconds the host had 104 MiB unused and system swap had risen from 3.20 to 3.76 GiB. `/usr/bin/time -l` reported peak process footprint `17,042,411,672` bytes; the profiler produced no fused-cycle or per-dispatch output before interruption. The system-wide swap delta makes this diagnostic unsuitable for performance attribution. Full `time -l` log is `t3g-b1-decode-final.log` beside this note.

CLI boundary receipts: `--max-width 0` rejected as non-positive, `5` rejected outside `[1,4]`, and isolated `--max-width 2` rejected before backend setup. Fail-first removal of the isolated-width check reached the intentionally missing metallib; restoration rejected it as expected. Likewise, `--decode-only --profile-prefill --prefill-only --memory-limit 16G` reached backend initialization when the conflict check was sabotaged, then rejected with the specific incompatibility diagnostic after restoration. No model timing was produced by these CLI checks.
