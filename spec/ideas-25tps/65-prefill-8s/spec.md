# Spec 65: paste5k prefill toward ~8 s (exact)

## Goal
Cut paste5k TTFT from ~12.3 s (installed load-62 build; ~11.5 s with the accepted P3.1 CPU split) toward ~8 s
(~600 tok/s), with bitwise-identical output. User approved the plan on 2026-11-18. The basis is spec 64 (X1-X3):
storage floor ~6.0 s; routed experts 4.48 s on the GPU at 4.94 TFLOPS in the paste trace (5.6-5.8 in the 2048-row
microbench) vs ~7.1 dense; the CPU sustains 1.6-1.75 TFLOPS on whole exact jobs without slowing the GPU.

## Restrictions
Bitwise-identical output on the 6 ident.py prompts (fixed verify rows). Peak phys_footprint ≤ baseline + 500 MB.
Decode not slower. No new hardware. C++/ObjC++/Metal only in the engine. New behaviour behind SPLASH_* flags, default
off, until accepted. All builds/runs via gpujob, with env inside the command. ABAB ≥ 5, medians + spread, on a quiet
machine (record swap and the other jobs running).

## Steps (each measured; stop a step that doesn't pay)
- S1 Faster routed-expert GEMM kernels (Fable plan #1 + #2): full M tiles plus specialised small tails sized to the
  real per-expert row histogram, cooperative dequant into threadgroup memory reused across the M tile, same
  per-output K order as today's moe_expert_gguf_m32l_* kernels (bitwise-equal outputs).
  - S1a: microbenchmark only (dev/benchmarks/moe_cpu_gpu_bench.mm, agent/radical-64b). Real weights, uniform and
    real-skew routing. Gate: bitwise equal to m32l; useful TFLOPS ≥ 6.5 (vs 5.6-5.8). Kill: < 6.2.
  - S1b: integrate behind a flag; paste5k ABAB; 6-prompt identity; decode unchanged.
- S2 Whole independent CPU jobs (shared expert, then more dense projections), concurrent with GPU routed experts,
  using the existing exact cpuMatmulBf16, one sync per job.
- S3 Hide or remove the expert slot copy (moe_expert_load 0.65 s GPU) and bf16→f32 conversions (0.17 s).
- S4 Scale check at paste8k, ~16k and the other prompts (spec 64 user requirement).

## Acceptance
Each step's ABAB result with identity, memory and decode gates; the combined build's paste5k TTFT.

## Amendment A1 (2026-11-19): 600 tok/s hard floor, 5k-16k

User interview 2026-11-19 (answers verbatim in substance):
- Target: **≥ 600 tok/s end-to-end prefill** (request submission → first visible token, fresh server, empty
  conversation, nothink) is a **hard floor at every prompt length from ~5k up to 16k tokens**, including paste5k.
  Reported baseline "412 t/s" ≈ today's paste5k (~11.8 s for 4,788 tokens ≈ 405 tok/s); paste8k ~18.5 s ≈ 430 tok/s.
- Exactness unchanged: greedy output token-identical at temperature 0 (6 ident.py prompts bitwise, fixed verify rows).
- **Short prompts (< 2,048 tokens) must not change**: any new path is gated off below 2,048 prompt tokens, and
  short/chat4/mid TTFT must measure no slower (ABAB) than the accepted build.
- Memory: **keep the +500 MB total peak phys_footprint cap** (S1d2 already uses ~+395 MB; S2b gave back 80 MB).
  New steps must fit the remainder or free memory elsewhere. More prefill scratch is allowed only inside that cap;
  scratch stays fixed-size, flash-style attention, no O(L²) buffers (AGENTS.md §8).
- Thinking mode out of scope for now (nothink only).
- Interaction with other specs: user deferred to the coordinator. Decision: this spec owns prefill speed; spec 59
  (follow-up TTFT) and spec 67 (decode) must not regress (decode and follow-up gates below).

### Targets (seconds = tokens / 600)
| prompt | tokens | today | 600 tok/s budget |
|---|---|---|---|
| paste5k | 4,788 | ~11.8 s | ≤ 7.98 s |
| paste8k | ~8k | ~18.5 s | ≤ ~13.6 s (exact: tokens/600) |
| paste16k | ~16k | not measured | ≤ ~27.3 s (exact: tokens/600) |

### Known feasibility risk (must be stated, not hidden)
paste5k is blocked by storage on current evidence: the distinct-range SSD replay of the bytes paste5k needs takes
**8.744 s** median, and a contiguous perfect-placement proxy takes **7.471 s**
(spec/prefill-storage-feasibility report). Both are at or above the 7.98 s budget before any non-overlapped compute.
Compute is also short: GPU-only exact floor ~9.5 s for paste5k; GPU + CPU co-compute best case ~6.0-6.5 s
(memory prefill-exact-floor, spec 58). So paste5k at 600 needs BOTH a faster read path AND near-perfect CPU/GPU
overlap. For 8k-16k the expert bytes grow far slower than the token count, so storage stops binding and compute
(including attention, which grows with context) is the limit.

### Added requirements
- R-A1 Baseline curve: end-to-end tok/s, prefill GPU ms, SSD bytes and read-wait for 2k / paste5k / paste8k /
  ~12k / ~16k on the accepted build (ABAB-style repeats ≥ 3, quiet machine). Confirm the context limit admits 16k.
- R-A2 Storage track (paste5k), NO on-disk layout changes (user 2026-11-19: "scratch the disk reordering, we've done
  that many times"). Only: start expert reads earlier and hide more read wait behind compute, on the existing file.
- R-A3 Compute track (all lengths): CPU/GPU co-compute and overlap beyond S2b, and long-context attention, so
  prefill compute ≤ budget at 8k and 16k.
- R-A4 Short-prompt guard: < 2,048 tokens takes the old path; measured no slower.
- R-A5 Gates per step: 6/6 identity bitwise + sabotage seen to fail, ABAB ≥ 5 on the target prompt, paired
  phys_footprint (cumulative ≤ +500 MB), decode not slower, follow-up TTFT (spec 59 prompts) not slower.

### Acceptance (A1)
The integrated build reaches ≥ 600 tok/s (paired median over ≥ 5 ABAB runs, ≥ 4/5 runs individually ≥ 600) on
paste5k, paste8k and paste16k, with every R-A5 gate passing. If T-A1 shows paste5k read wall > 7.98 s with no
layout change possible,
paste5k at 600 is reported to the user as unreachable on this machine with the numbers; it is NOT silently
downgraded to best-effort. Only the user can waive it.

### Open questions
- OQ-A1 Disk reordering is excluded, and the measured paste5k read replay (8.744 s) already exceeds 7.98 s. If T-A1
  confirms the read wall > 7.98 s, does the user waive 5k or accept a different measurement (e.g. reads started
  while the user is still typing, spec 59 type-ahead path)?
- ~~OQ-A2 second on-disk copy~~ moot: disk layout work excluded (2026-11-19).
