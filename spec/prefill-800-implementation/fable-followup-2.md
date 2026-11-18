We ran your three experiments on the real machine. Results below (MEASURED unless labelled). One correction to your
model first, then the new goal.

## Correction: the engine is layer-major across chunks
For each layer, the engine runs every chunk's router, then loads the UNION of experts any chunk routes ONCE, then runs
each chunk's routed work. So each layer's experts are loaded once per prompt, not once per 2048-token call. Your
"three sweeps" byte model and the "keep an early-layer cohort resident across chunks" idea don't apply.

## E1: byte + critical-path ledger (paste5k, 4,788 tokens, two back-to-back runs)
| Item | Run 1 | Run 2 |
|---|---|---|
| Prefill to first token | 12,258 ms | 12,272 ms |
| Physical bytes read by the process (proc_pid_rusage ri_diskio_bytesread) | 46.35 GB | 46.32 GB |
| Effective read rate over the prefill window | 3.78 GB/s | 3.78 GB/s |
| Expert slot loads | 20,798 (≈43.05 GB, DERIVED at 2.07 MB each) | same |
| GPU compute intervals, summed per layer | 10.935 s | 10.938 s |
| GPU waiting on expert loads | 688 ms (5.6%) | 698 ms (5.7%) |
| Unattributed | ~0.64 s | ~0.64 s |
- The page cache gives no measurable relief: run 2 read the same bytes. (purge was not permitted, so run 1 was not
  a verified cold cache.)
- Per layer: 0.77-0.98 GB of slot payload for most layers; layer 47 needs only 25 slots (0.05 GB).
- Pool: 48 shrink events during the request (one per pool), no grow before the first token.
- **Verdict: compute-bound.** Expert loads mostly overlap with GPU work.

## E2: concurrent exact CPU+GPU matmul, M = 2048 rows, ABAB 5+5
A = GPU only (full N). B = best concurrent split (GPU takes c columns, CPU SME/NEON the rest, one signal/wait).
All splits bitwise equal to GPU-only; a one-element CPU shift is caught.
| Shape | A GPU-only | B best split | Split point |
|---|---|---|---|
| GDN qkv 2560→10240 | 15.32 ms, 7.01 TFLOPS | 14.16 ms, 7.58 | 9216/10240 |
| GDN gate 2560→6144 | 9.04 ms, 7.13 | 7.49 ms, 8.61 | 4864/6144 |
| GDN out 6144→2560 | 9.13 ms, 7.06 | 7.81 ms, 8.25 | 2048/2560 |
| attn q 2560→12288 | 17.89 ms, 7.20 | 14.61 ms, 8.82 | 9792/12288 |
| HC down 10240→320 | 2.20 ms, 6.09 | 3.35 ms, 4.00 (split loses) | 256/320 |
| HC up 320→10240, shared expert | not finished | | |
- Aggregate over the finished shapes: GPU-only 6.95 TFLOPS, best split 7.56. So the 9.645 TFLOPS you needed for 800
  is not reachable this way.
- With a background GPU blit copy running (~1.4 GB/s): almost no change, except HC down GPU-only slows to 3.52 ms.
  Note that the real loader moves ~3.8 GB/s.
- GPU-only dense projections reach 91-93% of the 7.74 TFLOPS exact ceiling. HC down is the weak one (79%).

## E3: placement-sparse buffer probe (macOS 27.0, M4 Pro)
- Supported. Tile size 256 KiB. Correctness test passes, and all 4 sabotages (bad map, bad guard, bad refill,
  missing event wait) fail as they should.
- Unmap + remap round trip: 0.045 ms median. Kernel penalty from the sparse buffer: 0.22 ms on a 192 MiB streaming
  pass, ABAB 5+5. Round trip plus penalty is 0.27 ms, against your 50 ms gate.
- Constraints found: the sparse buffer must use Private storage (Shared failed). Ordinary buffers can't be
  allocated from the placement heap; its tiles are addressed by raw offsets. So any CPU-touched panel needs its own
  path.

## New goal (user decision)
Stop chasing 800 for now. The SSD question is parked. Goal: **make the GPU math part as fast as possible** under the
same rules (bitwise identical; peak memory ≤ baseline + 500 MB; decode not slower; no new hardware; C++/ObjC++/Metal
only).

The gap to explain: 10.94 s of measured GPU compute, against your ~56.65 TFLOP ÷ 7.74 TFLOPS ≈ 7.3 s for the matrix
work plus ~1.71 s of non-matrix work (attention scores 0.56, GDN recurrence 0.41, indexer 0.35, hyper-connections
0.39). That leaves ~1.9 s of compute time unexplained, even before any idle time.

## What I want now
1. **Explain the 10.94 s.** Give a per-component budget: routed experts (gate/up/down, IQ2_S/IQ3_XXS/IQ4_NL dequant
   inside the GEMM), shared expert, router, GDN projections, GDN recurrence, attention projections and scores, the
   indexer, hyper-connections, PLE, norms/elementwise. For each: FLOP, the rate it should reach, and the time. Where is
   the most likely hidden ~2 s? Name your suspects: MoE tile waste from row padding, dequant cost per FLOP in the
   expert GEMMs, small-N GEMMs like HC down/up and the router, launch/dispatch gaps inside a layer, memory-bound
   elementwise ops.
2. **The trace we should add** to measure (1): per-kernel-class GPU time per layer, from fields that come from Metal
   counters or GPU timestamps. Give the exact schema, so one more run answers it.
3. **A ranked plan to cut GPU math time,** using E2's split numbers, E3's sparse mapping (now known to work, with the
   Private-storage constraint) and the layer-major order. For each step: the saving in seconds with arithmetic,
   probability, memory delta, why it stays exact, a microbenchmark that proves it first, and a kill criterion. Rank
   by expected seconds saved per engineering day.
4. **The expert GEMMs specifically.** That's where most FLOP live, and we have no measured TFLOPS for them yet. Given
   top-10 of 512 at 4,788 tokens and layer-major union loads, how should the routed-expert GEMMs be tiled and batched
   to approach the dense rate, while staying bitwise exact (fixed per-output K order)?
5. Your single best estimate of the achievable paste5k TTFT after your plan, and the one experiment to run next.

Same style as before: arithmetic, MEASURED/DERIVED/GUESS labels, no filler.
