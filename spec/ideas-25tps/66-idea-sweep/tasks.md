# Tasks
- [ ] I1 GPU-side idea sweep (agy, wt-66a) → out/ideas-report.md
- [ ] I2 System-side idea sweep (copilot, wt-66b) → out/ideas-report.md
- [ ] V  Coordinator verifies the top 3 from each against the code; pick experiments
- [x] I1 done (agy; evidence/i1). 10 ideas, top-3 expected 0.92 s. Coordinator check: #1 = spec 65 S3a (running).
  #2 (q8_0 register MMA) is a different primitive, so not bitwise per the spec 65 Fable notes: deprioritised. #3 verified:
  gguf_staged_steps_b2 exists (gguf_staged_tile.h:138), used only at 32 threads (:255). #4 split-K changes the K order:
  NOT exact, rejected.
- [x] E1b KILLED (8ac1ec7 on agent/ideas-66a; evidence/e1b). b2 is bitwise (18/18, sabotage caught) but 7-28% SLOWER on every shape: 32 KB of threadgroup RAM halves occupancy (as Fable warned). Old: Prefill b2 barrier amortization (agy, wt-66a): instantiate gguf_staged_steps_b2 for the 128-thread prefill tile
  (gguf_linear.metal:44) behind a new kernel name. Bitwise vs the current prefill tile for q8_0/q6k/q5k/iq4xs/q4k at M=128,512,2048
  real shapes; sabotage; ABAB ≥5 timing. Microbench only.
- [x] I2 done (agy rerun; evidence/i2). Top 3: (1) CPU shared expert = spec 65 S2a (running); (3) repack on a second queue =
  S3a (running); (2) NEW: issue layer L+1 expert staging (hostDeferred) before layer L's combine and L+1's attention/GDN,
  to hide the ~0.69 s E1 host-step expert wait (QwenTarget.hpp:660, ExpertStore.cpp:4209). Exactness: same bytes and slots.
  Risk: slot budget (L and L+1 resident together). Queue as spec 65 S5 after S3a reports how exposed the waits are.
