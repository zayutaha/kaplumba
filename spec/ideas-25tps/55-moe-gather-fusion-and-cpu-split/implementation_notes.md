# Implementation Notes — spec/ideas-25tps/55

## 2026-11-16 Setup & Baseline

- Baseline state: engine commit `cce0192` in `wt-gpufloor`.
- Measured performance with all env flags active: 4.7k paste 12.55 s (375+ tok/s), 7.2k paste 20.41 s (351 tok/s), peak footprint 15.42 GiB, 4/4 exact md5 match.
- Goal: Make all verified optimizations default directly in the engine binary so performance is permanent and out-of-the-box.
