# Spec 61: decode as one command buffer with GPU event waits (agy r62 idea 1)

## Goal
Cut decode cycle time by replacing the ~49 per-cycle command-buffer segments (host deferred steps) with one
pre-encoded command buffer whose layers wait on MTLSharedEvents signalled by the host when that layer's expert data
and slot table are ready. Targets the measured GPU pickup (1.82 ms) + signal (1.66 ms) idle and the finalize->submit
gap (2.28 ms) per cycle; agy's -9.5..-11.5 ms (incl. overlapping 10.78 ms host planning) is unproven.

## Coordinator review (2026-11-17)
- Plausible and exact (same kernels, same inputs). Main risk: each layer's dispatch arguments (expert slots, row lists)
  are decided by the host AFTER that layer's router runs; one pre-encoded buffer only works if those kernels read
  their slot/route tables from GPU buffers the host fills before signalling (indirect arguments), not from values baked
  in at encode time. T1 must establish this from the code before any build.
- Realistic saving: 4-6 ms/cycle (~3-5% tok/s) MEASURED-ceiling; more only if host planning really overlaps.
- Other r62 survivors noted, not taken now: idea 2 (bigger prefill chunks) changes chunk boundaries, so it is NOT
  bitwise vs reference until spec 59's split-invariance lands; idea 3 contradicts spec 60 T3 (drive near full speed);
  ideas 4-7 are small (≤42 ms prefill, ≤2.5 ms decode).

## Restrictions
Greedy-bitwise identical decode; sampling unchanged; memory not higher; no new hardware; no Python in engine;
gpujob only; behind SPLASH_DECODE_ONE_CB=1 (default off).

## Requirements / acceptance
- T1 Feasibility (no build): map every per-cycle host-deferred step (ExpertStore.cpp ~4058-4085, MetalBackend.mm
  ~582-635, QwenTarget.cpp ~551-572) and what host-decided values each subsequent dispatch needs; verdict on whether
  they can move to GPU-readable buffers. Plus the microbenchmark: 48 small dispatches separated by CPU-signalled
  MTLSharedEvent waits in one CB vs 48 separate CBs; measured idle per boundary.
- T2 (only if T1 is GO) Prototype behind the flag; identity x3 + sabotage; sampled tok/s ABAB x5; footprint.
