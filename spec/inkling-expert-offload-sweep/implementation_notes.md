# Implementation notes

- 2026-11-28: User's standing request is to continue reducing expert-memory use while preserving exact weights/KV and improving sampled decode/prefill on the same Mac; no external hardware or launcher edits.
- Baseline from `spec/inkling-performance-100tps/evidence/baseline-summary.md`: active expert cap 8 GiB, 2,567/3,072 experts resident; process peak footprint 15 GB; sampled decode 54.3–62.6 tok/s; cold prefill 587.5–624 tok/s. Full 100/1,000 targets are not met.
- T1 must distinguish the expert-weight streaming/cache from `--max-cache-disk 0` chat-state cache; do not assume the latter changes weight reads.
- No lower cap has been tested yet. Existing model and Studio remain running at 8 GiB while T1 is read-only.
