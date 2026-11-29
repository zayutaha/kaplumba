# Implementation notes

## 2026-11-29

- Baseline for the served model is 588–617 tok/s at 8K and 587–589 tok/s at 16K from `spec/inkling-performance-100tps/evidence/cold-prefill-baseline.jsonl`.
- Initial profile attempt set `KAPLUMBA_GPU_PROFILE=1` on the Splash server. It had no effect because the variable belongs to a separate Rust engine. Two ordinary cold requests completed (8K: 608.4 tok/s; 16K: 587.7 tok/s) and their logs show no kernel attribution. `xctrace` and `metal` are unavailable via the active Command Line Tools. The plan was amended to use Splash’s built-in `decode-profile` production-executor harness in `dev/benchmarks/decode_profile.mm`; see the profile log and request JSONL. These requests remain ordinary, not profiled measurements.
- The original backend is currently ready at port 9321 with build ID `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, and the Studio gateway is at port 18821.
