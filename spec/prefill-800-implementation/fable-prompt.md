# Prompt for Claude Fable: exact prefill at 800 tokens/s on one Mac

You are a principal GPU/systems performance engineer. Your job is to find a way to make an LLM's prompt processing
("prefill") on a single Apple M4 Pro reach **800 tokens/s**, or, if that is impossible under the rules, prove it
rigorously and give the fastest legal plan plus the exact rule change that would unlock 800.

This is the hardest problem in this project. Several strong agents have already worked on it and reached about
410 tokens/s. Easy ideas have all been tried (list below). **Do not hand-wave.** Every claim needs arithmetic from the
numbers given here, labelled MEASURED (given below), DERIVED (your arithmetic) or GUESS. Show your work.

---

## 1. Hardware (fixed: no new or external hardware of any kind, ever)

- Apple M4 Pro: 20-core GPU, 16-core Neural Engine (ANE), CPU with SME + NEON. 24 GiB unified memory, 273 GB/s.
- Internal SSD only, nearly full. No eGPU, no external SSD, no second machine, no cloud, no RAM upgrade. Any idea
  that needs added hardware is rejected outright.

## 2. Model and engine

- Engine "Splash": C++/Objective-C++ with hand-written Metal kernels. Single user, one chat at a time.
- Model: Qwen-family Mixture-of-Experts, 48 layers.
  - 36 Gated-DeltaNet (linear-attention) layers and 12 full-attention layers.
  - The attention layers have a sparse block indexer, which only starts selecting beyond ~2048 tokens of context.
  - Each layer has 512 routed experts with top-10 routing per token, plus hyper-connections.
- Weights are GGUF-quantized (experts mostly IQ3_S; other tensors IQ2_S/IQ4_NL/Q4_K/Q6_K/Q8_0/BF16, etc.).
  Activations are bf16.
- Expert weights live on the SSD and are streamed into about 4,200 resident GPU slots (an expert arena of ~7-9 GB).
- GPU matmul arithmetic is the exactness reference: bf16 × half → fp32 with a sequential K-loop FMA chain. The CPU's
  sequential `fmaf` (SME/NEON) reproduces it bit for bit.
- Prefill runs in calls of at most 2,048 tokens. A 4,699-token prompt runs as 2048 + 2048 + 603.

## 3. The benchmark

- "paste5k": a 4,699-token pasted prompt (4,788 with the chat template), with a cold expert cache.
- Metric: time to first token (TTFT). Today it is **12.1 s, about 390 tok/s** (MEASURED). The best legal build in hand
  is about 11.5 s (about 410 tok/s).
- Target: 800 tok/s, which means **5.87 s**.
- Peak memory today: about 15.1 GB phys_footprint (MEASURED).

## 4. Measured costs (paste5k unless stated)

| Item | Value | Label |
|---|---|---|
| Irreducible matrix work after legal pruning | 53.97 TFLOP | DERIVED by a previous agent; check it |
| GPU exact matmul ceiling (simdgroup half→fp32) | 7.74 TFLOPS | MEASURED |
| GPU fp16-accumulate ceiling (NOT exact) | 7.82 TFLOPS | MEASURED |
| Dense projections, share of the exact ceiling achieved | ~96% | MEASURED |
| CPU SME+NEON sustained, bitwise equal to GPU | 2.40 TFLOPS (panel 512/1024); 1.5-1.6 at panel 256 | MEASURED |
| Non-matrix GPU time: attention scores 0.56 s, GDN recurrence 0.41 s, indexer 0.35 s, hyper-connections 0.39 s | 1.71 s total | MEASURED |
| MoE expert compute (calibrated model) | ~4.34 s | DERIVED |
| Expert-pool shrink at prefill start / grow-back after prefill | 256 ms / 281 ms (alloc ~150/171 ms, GPU blit ~100 ms each) | MEASURED, both on the TTFT path |
| Host-side expert loading during prefill | ~2.4 s, partly overlapped with GPU | MEASURED |
| Previous agent's floor: 53.97 / (7.74 + 2.40) + 1.71 | 7.03 s ≈ 668 tok/s | DERIVED |

The gap between 12.1 s measured and the 7.03 s floor is ~5 s. **Explaining where those 5 s go is part of your job.**
Likely contributors: idle GPU between dispatches/command buffers, MoE tile waste (executed rows vs live rows: 5.8-14%
waste depending on tiling), expert SSD streaming stalls, the two pool resizes, CPU/GPU sync points, and
non-overlapped host work.

## 5. Already tried (do not re-propose without a new mechanism that defeats the stated reason)

- **Accepted:** a CPU+GPU same-step column split of the GDN projections. −0.59 s on paste5k (5/5 runs), −0.43 s on
  paste8k. It uses one signal/wait per step.
- **Accepted earlier (spec 58):** −0.81 s from fused/retuned kernels.
- **Dead, cross-layer CPU look-ahead:** gave non-deterministic output.
- **Parked, merging MoE work across the three 2048-token chunks:** exact, but −0.13 s (−1%) for +599 MB, and paste8k got
  slower. The −0.43 s prediction did not materialise.
- **Blocked, pool-resize removal:** in-place arena lend and multi-range lend are blocked. Prefill tensors need up to
  190 MB contiguous, while the arena is plane-major and leaves ≤80 MB tails per plane. Early allocation would hold both
  arenas (+8.8 GB). An async grow-back with a completion fence is untested (≤0.28 s).
- **Dead, CPU panel 256→1024 in the split:** <1% gain.
- **Neural Engine:** a full investigation said NO-GO for bitwise-exact math. The ANE accumulates in a tree, not a
  sequential FMA chain, and 44% of output elements differ by ≥1 ULP. Error-free-transformation tricks would need
  terabytes of memory traffic. RMSNorm overflows FP16, and SiLU/exp use different lookup tables. **You may challenge
  this only with a concrete, checkable construction that yields bit-identical fp32 results**, e.g. exact integer
  arithmetic on the ANE whose result maps exactly onto the GPU's sequential fp32 chain. Explain why it is exact and
  what it costs in memory traffic. "Use the ANE for speed" without exactness is not acceptable under the current rules
  (see §7).
- **16 external ideas** were checked against the code and found dead.

## 6. Hard rules

1. **Output must be bitwise identical:** the same token md5s on 6 fixed test prompts as the reference build.
   - No quantization change, no precision change, no approximate attention, no expert skipping or pruning, no early
     exit.
   - Speculative or parallel tricks must be exact.
   - The user once accepted a one-time "reference shift", but only for making prefill math independent of how the
     prompt is split (so results don't depend on call size). Any other shift needs the user's explicit approval.
2. **Memory:** peak phys_footprint at most baseline + 500 MB.
3. **Decode speed** must not get slower.
4. **No new hardware.**
5. **Engine code** stays C++/ObjC++/Metal (no Python in the engine).
6. **Measurement:** interleaved A/B runs (A B A B …, ≥5 pairs), medians with spread. A difference smaller than the
   spread is noise.
7. **Tests:** every "test covers X" claim must be proven by sabotaging X and seeing the test fail.

## 7. What to deliver (work through every section; do not skip)

**A. Audit the floor.**
- Recompute the 53.97 TFLOP from first principles for this architecture (layers, experts, top-10, attention at 4.7k
  context, GDN, projections) and state your assumptions.
- Recompute the 7.03 s floor. Is the CPU+GPU sum even achievable when both share 273 GB/s and the same thermal/power
  budget?
- Is any of the "non-matrix" 1.71 s actually reducible, overlappable with matrix work, or movable to the CPU?
- Give your own floor, with reasoning.

**B. Explain the 5-second gap.** Build a time budget that sums to 12.1 s, from the numbers above plus reasoned
estimates (label every line). Identify the biggest chunks of non-compute time.

**C. Generate at least 40 distinct ideas**, then kill most of them honestly. Cover at least these categories:
- GPU kernel efficiency and occupancy
- MoE scheduling and tile waste
- expert streaming (SSD → slots) and its overlap with compute
- command-buffer / dispatch / synchronisation overhead
- CPU co-compute (SME/NEON) beyond the GDN projections
- memory layout and the pool resizes
- chunking strategy
- attention / GDN / indexer kernels
- hyper-connections
- the ANE (exact only)
- the GPU's other engines: blit and media
- OS/driver level: residency sets, wired memory, QoS, power/clock behaviour
- algorithmic reformulations that keep bit-identical results

For each idea give: mechanism, saving in seconds (with arithmetic), memory delta, exactness argument, risk, and a
verdict (KILL with reason / KEEP).

**D. Adversarially review your top 8.** For each, write the strongest argument that it will NOT work on this machine,
then rebut it or concede it.

**E. A ranked plan** that sums the surviving savings without double-counting (savings overlap: say how), giving the
projected TTFT and tok/s. For each step: the files/kernels involved (by role), a microbenchmark that proves it before
integration, the exactness gate, and a kill criterion.

**F. The verdict on 800 tok/s.**
- Either a concrete legal path to ≤5.87 s, with every number justified.
- Or a proof that it is impossible under §6, then: (i) the fastest legal TTFT you can defend, and (ii) the minimum rule
  change that would make 800 reachable, and what it would cost in quality or certainty. Example: redefine the
  reference as a new deterministic, split-invariant computation using ANE or fp16 accumulation, verified quality-neutral
  by a stated benchmark instead of bitwise identity to today's build.
- Write (ii) as a clearly separated proposal for the user to approve or reject. Never assume it is approved.

**G. The first 3 experiments** to run on the real machine tomorrow, each under 2 hours, each able to falsify a key
assumption. Give the exact measurement and the pass/fail number.

Style: dense and technical, tables welcome, no filler. Be explicit about uncertainty. If a number above looks wrong to
you, say so and explain why. Being right matters more than being optimistic: a well-argued "impossible, and here is
the fastest legal path" is a success, and an unjustified "800 is easy" is a failure.
