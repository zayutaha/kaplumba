# Verified ideas shortlist — spec 70

Only ideas that PASSED a small CPU-only test appear here. Every entry has a MEASURED number, exact test,
and a sabotage that failed as expected. Nothing here has been built into the engine or run with a model.
Full agent reports: `LOG.md`.

---

## VERIFIED — host: generation stamp instead of sort+unique in `prepare()`

- **Source claim confirmed** at `MetalBackend.mm:1118-1137` (the idea agent cited stale lines 1193-1212,
  which are `encodeSpin`). `prepare()` builds `bound` (one pointer per buffer binding over all dispatches),
  sorts it, uniques it, then copies survivors into `retainedAllocations`, bumping atomic refcounts each time.
- **Change:** add a monotonically increasing command sequence and a `lastPreparedSequence` stamp on
  `MetalAllocation`; walk bindings once, push each allocation on first sight in this command. Same unique set,
  O(n) instead of O(n log n), no temp vector, no repeated refcount churn.
- **Test (CPU-only, verifier v9):** 16k synthetic pointers, ~200 distinct allocations across 1600 dispatches,
  5 runs × 1000 iterations, median:
  | method | ns/command | µs/step | ns/binding |
  |---|---:|---:|---:|
  | sort+unique+copy | 275,029 | 275.03 | 17.19 |
  | generation stamp | 5,074 | 5.07 | 0.32 |
  Saving **270 µs/command (98.2%)**, ~5.4× the 50 µs bar. Output sets identical (200 allocations, checksum 20100).
- **Sabotage:** forcing the generation counter to stall every 5th command collapsed the set from 200 to 0;
  assertion failed as expected. Implementation invariant: the generation must be monotonic, never reused —
  a stale-stamp collision silently drops allocations from `retainedAllocations`.
- **Caveat:** synthetic workload. The real `bound` size on a decode command is not yet measured; the gain must
  be re-confirmed on a real graph (GPU/model run) before shipping. No quality risk: output set is identical.
- **Verifier session:** `ses_e07321eb3ffeNOSN17LBSmicPQ`, report in verify70/v9/out/result.md.

---

## REJECTED after small test — released-prefill arena growth (memory-layout idea 1)

- Mechanism test PASSED arithmetically: with `configured == hardBudget`, current `decodeLimit` = 10,700,000,000
  (no growth) vs proposed 11,773,741,824 (H + 1 GiB, under the 18.75 GB cap); sabotage `released=0` collapsed
  both to H.
- **KILL for our config:** the neutralization only bites when the launcher passes an explicit
  `--max-memory <automatic`. The measured 10.7 GB baseline (spec 69 `t9/tenGB`) had
  `configured_memory_limit_bytes = 0`, so the patch changes nothing there. Peak-footprint/swap impact also
  unmeasured. Verifier: `ses_e0733620fffeTCzGp7V5riFY4p`, report in verify70/v3/out/result.md.

---
