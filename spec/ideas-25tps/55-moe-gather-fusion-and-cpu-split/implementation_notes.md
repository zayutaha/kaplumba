# Implementation Notes — spec/ideas-25tps/55

## 2026-11-16 Setup & Baseline

- Baseline state: engine commit `cce0192` in `wt-gpufloor`.
- Measured performance with all env flags active: 4.7k paste 12.55 s (375+ tok/s), 7.2k paste 20.41 s (351 tok/s), peak footprint 15.42 GiB, 4/4 exact md5 match.
- Goal: Make all verified optimizations default directly in the engine binary so performance is permanent and out-of-the-box.

## 2026-11-16 T1 & T2 Verification

- In-engine defaults committed in `wt-gpufloor` (`fff1c9d`):
  - `prefillLiveLast()` default ON
  - `carryAhead()` default ON
  - `SPLASH_RESIZE_GPU_COPY` default ON
  - `MoE::listedPassMode` default 2 (paired work items)
  - `stagingPlaces` default 320
- Built clean with `make build/splash build/splash.metallib`.
- Identity verification (Task 2): 4/4 exact md5 match:
  - short: `6da908628e8e94c681eeb7d13b395863`
  - chat4: `c351f25aec70024bfccf3b8a4b4fe762`
  - mid: `f9ffc9b414f9eae148f9dff3ea6fa8a1`
  - paste5k: `47452f3071195907d4b76af5ab70ec7e`
- Out-of-the-box engine requires zero environment variables to achieve full baseline speed and exact bit-level greedy identity.
