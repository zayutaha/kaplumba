# T3 — What the profile attempt establishes

## Existing performance evidence

The controlled unprofiled baseline in `spec/inkling-performance-100tps/evidence/` remains the valid speed evidence:

- Sampled decode: prose 58.9–62.6 tok/s (median 60.7), code 54.8–61.5 (median 56.5), 8K cached follow-up 54.3–57.8 (median 55.3). The current 100 tok/s target fails in every category; several prose samples and all code/follow-up medians are below 60.
- Cold prefill: 1K median 603.2, 2K 623.9, 8K 616.4, 16K 587.9 tok/s. The 1,000 tok/s target fails at all four lengths.
- Expert cache: 7 GiB and 6 GiB screens reduced throughput materially and were rejected; see `spec/inkling-expert-offload-sweep/evidence/cap-screen-2026-11-28.md`.

The new profile captures do not identify per-kernel costs because the installed serving binary lacks the repository profile hooks. They must not be used to select a GPU kernel or predict a speedup.

## Recommended next boundary

There is no defensible decode-kernel or prefill-kernel candidate from this profile task. The immediate engineering prerequisite is to identify or build a source-matched `serve-native` engine that exposes sampled decode and prefill attribution, then repeat one cold prefill and one sampled Studio request. Scope that service/source alignment separately before changing product code. This keeps optimization evidence tied to the actual UI-serving binary.

No code or serving configuration changes are recommended from the available measurements. The expert-cache test proves lower caps do not help this build; the baseline proves the end-to-end goals remain unmet.
