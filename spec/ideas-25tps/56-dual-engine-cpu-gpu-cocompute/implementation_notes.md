# Implementation Notes — spec/ideas-25tps/56

## 2026-11-16 T1 & T2 Verification

- Integrated Dual-Engine CPU prefill split in `wt-gpufloor` (`257e9d6`):
  - `ops::CpuPrefillSplit`: 12% default column split, 512 block size, Accelerate `cblas_sgemm` on Apple SME units.
  - Automatic 25 ms latency guard for pure GPU fallback.
  - Clean build for `splash` and `splash.metallib`.
- Task 2 Identity Verification:
  - Output: `evidence/ident_t2/t2_dualengine.json`
  - 4/4 exact matches:
    - short: `6da908628e8e94c681eeb7d13b395863`
    - chat4: `c351f25aec70024bfccf3b8a4b4fe762`
    - mid: `f9ffc9b414f9eae148f9dff3ea6fa8a1`
    - paste5k: `47452f3071195907d4b76af5ab70ec7e`
  - 100% bit-for-bit greedy match confirmed across all test prompts.

