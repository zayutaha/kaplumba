# Tasks
- [ ] I1 GPU-side idea sweep (agy, wt-66a) → out/ideas-report.md
- [ ] I2 System-side idea sweep (copilot, wt-66b) → out/ideas-report.md
- [ ] V  Coordinator verifies the top 3 from each against the code; pick experiments
- [x] I1 done (agy; evidence/i1). 10 ideas, top-3 expected 0.92 s. Coordinator check: #1 = spec 65 S3a (running).
  #2 (q8_0 register MMA) is a different primitive, so not bitwise per the spec 65 Fable notes: deprioritised. #3 verified:
  gguf_staged_steps_b2 exists (gguf_staged_tile.h:138), used only at 32 threads (:255). #4 split-K changes the K order:
  NOT exact, rejected.
- [ ] E1b Prefill b2 barrier amortization (agy, wt-66a): instantiate gguf_staged_steps_b2 for the 128-thread prefill tile
  (gguf_linear.metal:44) behind a new kernel name. Bitwise vs the current prefill tile for q8_0/q6k/q5k/iq4xs/q4k at M=128,512,2048
  real shapes; sabotage; ABAB ≥5 timing. Microbench only.
