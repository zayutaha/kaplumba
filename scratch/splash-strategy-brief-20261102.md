# Splash IQ3_S 50 tok/s — strategy brief (2026-11-02)

## Objective

Reach **>=50 tok/s sustained decode** (>=1,000 generated tokens, greedy and sampled independently) for
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` (mixed 3.50 bpw, 48 MoE layers, 24,576 experts,
10 active experts/token) on an Apple M4 Pro, 20 GPU cores, 273 GB/s unified memory, **24 GiB RAM**.

Hard constraints:
- No quality loss. Greedy output must match target-only exactly; sampled generation must follow the
  target conditional distribution.
- INT8 KV is approved for this spec; FP32 recurrent state. No additional lossy transforms.
- Live 18 GiB process footprint guard; peak OS `phys_footprint` <=17.5 GiB; zero host swap growth.
- One model process at a time; no `gpuq` gating; direct launch.
- Single user; no batching for its own sake.
- No Python product/engine code. Runtime is C++/Objective-C++/Metal; tools may be Ruby.

## Current measured state (do not treat simulations as live)

- Best live native rates: **11.0–11.5 tok/s** (per-request native `/status`
  `decode_output_tokens / decode_wall_ms`, TTFT excluded).
- One complete native trace: 128 output IDs / 54 decode cycles / **11.616 s** = **11.019 tok/s**;
  mean complete cycle **215.1 ms**; ~2.37 output IDs/cycle.
- Same trace: **8.974 s** of measured host-step gaps between GPU command buffers; GPU command
  envelope **2.628 s**. Subtracting host gaps gives a **zero-host-gap counterfactual 48.44 tok/s**
  (2.642 s for 128 IDs). This is not measured throughput; it is the compute-side ceiling if all
  host/read waits vanished.
- Expert demand source reads: **24.28–24.32 GB / 128 outputs** in the isolated 9.2 GiB profile
  (~190 MB/output). Another high-cache trace recorded **38.07 GB demand + 4.17 GB prefetch**
  (2.03 GB unused) for 128 outputs. Source counters, not physical device bytes.
- Whole-device `disk0` decode-window reads: **30.693 GB / 11.383 s** (~240 MB/output) in T7.3aa;
  this is system-wide and not process-attributed.
- Expert cache: **4,128 slots**, 86 slots/block, 24,576 experts = **16.8%** of experts; isolated
  per-block ARC; routed hit rate **~76%**; memory-pressure `warning`.
- Storage ceiling: **3.35 GB/s** measured with `F_NOCACHE` 1 MiB random `pread`s at 8/16/32/64
  workers (plateaus by 8–16 workers). At 50 tok/s, 128 tokens take **2.56 s**, so the byte budget is
  **~8.6 GB/128 outputs (67 MB/output)** at 3.35 GB/s. Current demand is 24 GB, so **~64% fewer
  demand bytes** are required (and ~72% vs the 30.7 GB system-wide window). At 5 GB/s the budget is
  ~12.8 GB/128 outputs, still ~47% below current demand.
- Cache capacity: 9,200 MiB expert memory fits with 8K context and SSD KV; 9,500 MiB loads only
  with `--max-context auto` = 8,185 and disables SSD KV/state staging; 10,500 MiB refuses before
  Ready (minimum required 18,948,792,088 B vs hard budget 17,995,923,456 B, deficit 952,868,632 B).
- Offline Belady replacement at the current 86 slots/block: **57.7% fewer miss bytes** (arena-byte
  proxy), implying ~90% hit rate; 128 slots/block: **86.9% fewer** but ~12.9 GB arena. These are
  offline fixed-route results, not live source-byte or speed evidence.
- Prefetch: DFlash top-10 candidate lists cover **59.90–61.53%** of known-size actionable cold
  miss bytes at two prompts; known-size precision ~55–60%. Prefetch is only ~11% of demand bytes.
  Widening to `bounded:4` collapsed to 5.90 tok/s with 15.45 GB unused prefetch.
- Verify width: fixed2 vs fixed3 saved ~7% total reads (30.002 vs 32.408 GB) and was +0.77%
  ratio-of-sums (11.1928 vs 11.1068); fixed1 was slower (8.787); target-only 9.39. Sampled auto
  currently uses maximum rows for exactness (7.829 tok/s) and is slower than fixed2/3 (~10.5).
- Shared expert pools are 26.6% slower than isolated (11.492 vs 8.439 tok/s) and read 38% more
  demand bytes. Keep isolation.
- Page-cache mode `SPLASH_WEIGHT_NOCACHE=1` is ~7–7.5% faster than `=0` on this profile.

## Important: the older 50 tok/s spec is not live evidence

`spec/splash-dflash-50tps-100cache/handover.md` claims 117.2–122.3 tok/s and 99.99–100% cache
hits. Its own `implementation_notes.md` retracts this:
- `tools/benchmark_dflash_50tps.rb` replays traces with **hardcoded round and row times**;
- `tools/verify_target_scoring.rb` uses **synthetic random ground truth**;
- `tools/verify_lookahead_extractor.rb` reads **future routes from a completed trace**.
Those numbers are not live engine throughput or parity. Similarly, the 99% cache-hit simulations
used perfect future routes / unlimited lookahead; the predictor-99 spec concluded 99% every-window
hits is infeasible on 24 GiB (needs 21.02–28.77 GB arena for its IQ2_XS routes). Do not propose
re-running those simulations as a solution.

## The central question

The byte/bandwidth arithmetic appears to make 50 tok/s impossible by prefetch alone:

- Perfect prefetch hides reads but does not reduce them. At 24 GB demand and 3.35 GB/s, the floor is
  ~7.16 s for 128 outputs = **17.9 tok/s**, even with 100% overlap.
- To reach 50, demand bytes must fall to ~8.6 GB/128 outputs (or effective bandwidth must rise
  enough to admit ~8.6–12.8 GB within 2.56 s).
- The zero-host-gap compute ceiling is **48.44 tok/s**, so even zero read stalls leave a ~3% compute
  gap to close for 50.

Please answer the following, quantitatively and concretely:

1. **Sanity-check the bound.** Is the 64–72% byte-reduction requirement correct? Check units,
   scopes (demand vs prefetch vs system-wide vs source vs physical), and whether the 3.35 GB/s
   random-read ceiling applies to actual expert extent sizes. Identify any arithmetic or scope error.
2. **Rank levers.** By expected impact, risk, and time-to-evidence:
   - future-aware / next-use retention (Belady-inspired, using DFlash lookahead or route history) to
     raise the hit rate from ~76% toward 90–97%;
   - byte-aware prefetch admission/scheduling and demand priority (current `bounded:1`, 11% coverage);
   - storage path: larger coalesced expert reads, Metal I/O, queue depth, piece size, alignment;
   - cache capacity reallocation: KV/state/shared prefill/runtime reserves, 90–100 slots/block;
   - verify-width/yield trade-offs and exactness-preserving adaptive width;
   - any other architecture: hot-set pinning, expert replication, compressed in-memory cache,
     hybrid CPU/GPU, different expert layout, etc.
3. **Propose a 3-experiment sequence.** Prioritize offline trace replay (CPU-only) before live model
   runs. For each experiment give: hypothesis, exact metrics, expected byte/tok/s impact, falsification
   criteria, source/file touchpoints, and whether it needs a new spec task. The first experiment should
   be runnable from existing traces without loading the model.
4. **Reject what cannot work.** Explicitly call out ideas that cannot close the gap or that repeat the
   old oracle/simulation mistake.
5. **If 50 is impossible under the constraints**, say so with a bound/proof and propose the best
   achievable operating point and what would have to change (hardware, quantization, quality) to reach 50.

Useful evidence paths (repo-relative):
- `spec/splash-iq3-expert-prefetch-50tps/handover.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3g-cache-headroom/report.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3e-high-cache-native-20261101.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3aa-physical-read-budget-20261102/report.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3x-storage-read-ceiling-20261102/`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t7.3m-miss-gap-and-cache-budget-screen.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-route-capture/report.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t73af1-shared-isolated-20261102/report.md`
- `spec/splash-iq3-expert-prefetch-50tps/evidence/t74d-greedy-width-repeat-20261102/report.md`
- `spec/splash-dflash-50tps-100cache/implementation_notes.md` (retraction)
- `spec/splash-expert-cache-predictor-99/handover.md` (99% infeasible on 24 GiB)

Be direct. Distinguish measurement from model. Do not invent throughput. If you propose a code
change, name the actual Splash source file/function and the exactness gate it must pass.
