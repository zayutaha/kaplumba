# Implementation notes

- Started 2026-11-28 after all 8/7/6 GiB cache-cap screens rejected lower expert-cache limits for speed; current 8 GiB service remains restored.
- Active overall goals remain 100 sampled decode tok/s and 1,000 cold prompt tok/s through 16K, exact weights/KV, and no measured memory growth. Existing baseline is in `spec/inkling-performance-100tps/evidence/`.
- Research target is the local engine's existing profile hooks; no kernel or product changes are authorized by this spec.
