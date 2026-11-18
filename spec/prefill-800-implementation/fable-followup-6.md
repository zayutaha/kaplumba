Results since your last answer, all in the repo:
- S1a (spec/ideas-25tps/65-prefill-8s/evidence/s1a): your quad kernel is bitwise exact but SLOWER: -4% (uniform routing),
  -12% (real skew), even with 44-45% quad coverage. Tail/coop variants are also ≤ m32l. m32l alone runs 5.8-6.0 TFLOPS.
- S1c (evidence/s1c): the production gap (4.94 vs 5.8) is dispatch shape, not the kernel:
  - 3 chunks × ~10 subsets per layer → more padding (+0.28 s);
  - 3,072 dispatches at ~130 us fixed cost each (+0.17 s);
  - small subsets with low occupancy (+0.21 s).
  - Profiled mode doesn't slow the kernels.
- R1 (evidence/r1): only 0.21 GB is re-read; the unique-expert floor is ~46.1 GB physical. 800 is dead.
- T4n (spec/ideas-25tps/59-followup-ttft-300ms/evidence/t4n, t4n2): your 1-SG idea was slower. TileN=16 with 1 SG
  (4x more threadgroups) is bitwise and runs at 1.0-1.3x staged.
- An idea sweep is in spec/ideas-25tps/66-idea-sweep/evidence/i1.

Questions. Read the code, cite file:line, and label MEASURED/DERIVED/GUESS.

1. **Merging chunks (S1d, now being built).** Why does prefill split 4,788 tokens into 3 chunks per layer
   (QwenTarget.hpp ~651-695, ExpertStore.cpp subset construction ~3624/4200)? Is it scratch memory, the slot budget, or
   something else? What is the exact peak-memory cost of running each layer's routed experts as one dispatch per subset
   over all chunks' rows? And what's the best exact subset layout (fewer, fuller subsets) under the current slot budget?
2. **Dense projections (4.95 s, the biggest bucket now).**
   - Rank the sweep's dense ideas: b2 barrier amortization for the 128-thread prefill tile (gguf_staged_tile.h:138),
     fusing projections that share an input, the HC fusions.
   - Which are truly bitwise, and what does each realistically save?
   - Is there an exact way to get the q8_0 tile (2.10 s) above ~7 TFLOPS?
3. **An honest floor.** With all exact ideas known so far, what is the realistic fresh paste5k TTFT? Where would the
   next 1-2 s come from, if anywhere?
