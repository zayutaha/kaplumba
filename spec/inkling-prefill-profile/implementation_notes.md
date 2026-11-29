# Implementation notes

## 2026-11-29

- Baseline for the served model is 588–617 tok/s at 8K and 587–589 tok/s at 16K from `spec/inkling-performance-100tps/evidence/cold-prefill-baseline.jsonl`.
- Initial profile attempt set `KAPLUMBA_GPU_PROFILE=1` on the Splash server. It had no effect because the variable belongs to a separate Rust engine. Two ordinary cold requests completed (8K: 608.4 tok/s; 16K: 587.7 tok/s) and their logs show no kernel attribution. `xctrace` and `metal` are unavailable via the active Command Line Tools. The plan was amended to use Splash’s built-in `decode-profile` production-executor harness in `dev/benchmarks/decode_profile.mm`; see the profile log and request JSONL. These requests remain ordinary, not profiled measurements.
- The original backend is currently ready at port 9321 with build ID `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, and the Studio gateway is at port 18821.

- 2026-11-29: Built Splash's own instrumented production executor with `make BUILD=/tmp/inkling-studio-head-cache-t8-build PRODUCTION_AIRS= ENGINE_CXXFLAGS='-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4' /tmp/inkling-studio-head-cache-t8-build/engine-tests/decode-profile`. Reused exact verified Metal libraries (hashes in `profile_report.md`); no Metal compiler needed for C++ instrumentation.
- Exact token streams came from `/apply-template` and the same repeated text pattern as `spec/inkling-performance-100tps/bench/prefill_baseline.mjs`: 8,189 and 16,379 tokens.
- Successful 8K/16K tables are in `evidence/profile-8k.log` and `profile-16k.log`. Dominant prefill work was M32 MoE gate/up + down at 55.6%/53.4%; Q6K projections 11.4%/10.9%; attention 10.8%/14.3%. The 1-token answer cap failed in the harness because warmup consumed it; omitted for the successful one-cycle profile. No code or model change.
- Profile process peak footprint was 15,193,034,232 B (8K) and 16,695,020,976 B (16K), separate from the server's matching physical footprint. Restored exact original backend; `/status` is ready, build ID `src-0fd8c23…`, Studio HTTP 200.
