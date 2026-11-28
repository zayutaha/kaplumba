# T3 — What the profile attempt establishes

## Existing performance evidence

The controlled unprofiled baseline in `spec/inkling-performance-100tps/evidence/` remains the valid speed evidence:

- Sampled decode: prose 58.9–62.6 tok/s (median 60.7), code 54.8–61.5 (median 56.5), 8K cached follow-up 54.3–57.8 (median 55.3). The current 100 tok/s target fails in every category; several prose samples and all code/follow-up medians are below 60.
- Cold prefill: 1K median 603.2, 2K 623.9, 8K 616.4, 16K 587.9 tok/s. The 1,000 tok/s target fails at all four lengths.
- Expert cache: 7 GiB and 6 GiB screens reduced throughput materially and were rejected; see `spec/inkling-expert-offload-sweep/evidence/cap-screen-2026-11-28.md`.

The Rust environment profile switches initially tried through the Studio service emitted no report. Follow-up inspection found the exact matching C++/Metal source checkout (`~/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`, commit `d40c250`) and a direct per-dispatch harness at `dev/benchmarks/decode_profile.mm`. Its computed source build ID is `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, exactly the live `/status` build ID. This invalidates the earlier claim that the source was unavailable; direct source-matched profile results are now the next task.

## Recommended next boundary

Do not select a decode or prefill kernel until the source-matched direct harness completes. The prior `serve-native` env-hook attempts are still valid negative results, but not a blocker: the direct harness runs the exact runtime code and can attribute prefill and sampled decode dispatches. Its top-k/top-p differs from the web acceptance sampler, so use it only to rank kernels, then verify candidates through Studio with the accepted sampler.

No code or serving configuration changes are recommended from the available measurements yet. The expert-cache test proves lower caps do not help this build; the baseline proves the end-to-end goals remain unmet.
