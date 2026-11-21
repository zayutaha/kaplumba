# W1 — L23 (direct-to-Metal reads) / stance: literature

**Result: ZERO surviving ideas.** Every 2023–2026 "direct storage → GPU" method is either already the
status quo here, or requires a kernel rewrite / on-disk sidecar whose measured ceiling is ≤2.3% of a
decode cycle — far below the ≥100% speedup needed. No new-hardware angle is involved.

## What L23 literally is on disk (so literature cannot "discover" it)

- The staging buffer is **already a shared Metal buffer** in unified memory:
  `backend.allocateBuffer(..., metal::BufferStorage::Shared, "experts/staging")`
  (`Runtime/.../ExpertStore.cpp:3910`, also `:1340`). `pread` writes straight into
  `staging.contents()` (`ExpertStore.cpp:1872-1875`). So the "zero-copy DMA into GPU-accessible
  memory" of GPUDirect/cuFile fame is already how this engine reads.
- Reads are already page-aligned (`kPageBytes = 16 KiB`, `ExpertStore.cpp:301`; `Places` widen to
  whole pages, `:536`) and the shipped config sets `SPLASH_WEIGHT_NOCACHE=1` plus
  `SPLASH_EXPERT_READ_CACHE=1` (`~/.kaplumba/bin/splash-chat:26,35`) — i.e. expert reads go through a
  *cacheable* fd deliberately (the OS page cache is the L2, +1.72 tok/s, FACTS.md:87-88).
- The remaining "staging copy" is **not a memcpy**: `moe_expert_load` / `gguf_repack.metal`
  bit-transforms native GGUF into 9 MDGG planes per projection
  (`gguf_repack.metal:203-216`, `ExpertStore.cpp:3172,4125`; spec 31 `implementation_notes.md:9-24`).
  `20-missing-33ms`: "staging→arena is a GPU kernel (no CPU copy to remove)" (F8a-a:26).
- One-lane staging **already ships** (`SPLASH_EXPERT_STAGING_LANES=1`, splash-chat:27;
  F8e-c:132: 15.7→16.8 tok/s, no footprint change). The 0.220 GB staging is fixed because staging
  must hold a whole verify cycle in one SSD round; smaller → 2 rounds (F8b-b:21).

## Literature survey (exact methods, 2023–2026, named + mapped to dead list)

| paper / engine | method | exact? | new here? | kill (path:line) |
|---|---|---|---|---|
| **MoEShift** (`llama-moe-slot.cpp`, spec 31 T1) | `preadv` packed gate/up/down straight into GPU slot tensor; works because llama.cpp kernels read native GGUF | exact only if kernel consumes native bytes | no — audited | our GEMV reads MDGG planes; raw read is wrong; tile-major scatter ≫ IOV_MAX(1024); page alignment lost. `31-direct-arena-reads/implementation_notes.md:24-42`; F8a-a:57 |
| **NVIDIA GPUDirect Storage / cuFile** (SSD→GPU DMA, no host bounce) | kernel-bypass DMA into pinned GPU memory | exact (transport only) | no — status quo | Apple Silicon unified memory + shared MTLBuffer + aligned `pread` = same property, already in `ExpertStore.cpp:1872-1875,3910` |
| **LLM-in-a-flash** (Apple, 2023/24) — row/column bundling, windowing | larger sequential reads; fetch only needed slices | exact | no | packed/defrag/window already shipped (`README.md:30`; F8e-a:43,46; defrag +22.8%, byte-identical) |
| **PowerInfer-2 / Fiddler / MoE-Infinity / ExpertFlow / ProMoE** | expert prefetch / placement / CPU-GPU orchestration | mostly **not** exact (predictors) | no | prefetch/prediction kills 05,09,11,14,36,39,46,72 D30; FACTS.md:114 |
| **vLLM Marlin / Machete, TensorRT, llama.cpp k-quants** — pre-shuffled GPU-native weight layout stored on disk | pre-repack once offline so kernels read directly, zero runtime repack | **yes, bitwise** (same planes) | partially — see Idea 1 | needs 51.7 GB sidecar vs 38 GiB free now; repack elimination ≤2.3% of cycle (F8e-c:138-139; 69 plan:56-62) |
| **agy Idea 7** "zero-copy page-aligned SSD direct DMA into Metal staging" (61) | page-aligned shared buffer + F_NOCACHE | exact | no — literally already implemented | F8b-a:42 ("survived sweep only; F_NOCACHE already on, no measurement"); premise duplicates `ExpertStore.cpp:301,1875,3910` |

## Candidate idea records (both KILL — recorded so the ceiling is on the record)

### IDEA 1 — Pre-shuffled MDGG-plane sidecar (vLLM/TensorRT-style on-disk native layout)
- lens / stance: L23 / literature (vLLM Marlin & Machete pre-shuffled weight layouts; TensorRT kernel-native layouts; llama.cpp native GGUF kernels).
- mechanism: one-time offline converter writes the 9 MDGG planes per projection into a sidecar exactly as `gguf_repack.metal` would produce them; `ExpertStore::readPiece` then `pread`s those bytes directly into a page-aligned arena slot (add ~9 KB/slot alignment padding, ≈21 MB), skipping `moe_expert_load` and emptying the 0.220 GB staging buffer.
- exact because: the bytes are identical to the current repack output (same bit transform, same tile order) — the GEMV sees the same planes, so greedy tokens and sampling distribution are unchanged. Proof = byte-compare a converted expert against a runtime-repacked one for all 7 layouts.
- memory delta: −0.220 GB staging, +~0.021 GB slot alignment padding; net −0.199 GB → ≈+100 slots, total unchanged (≤10.7 GB).
- gain arithmetic: repack elimination 2.59 ms/cycle @15GB (FACTS.md:43-44) ≈1.5% of 168 ms/cycle; F8e-c:138 puts the whole 48-dispatch removal at ≤2.28% of cycle. +100 slots ≈ +0.7 pt hit (22 cache curve, +2.3 GB→+7 pt) ≈ 1–2% fewer reads → ≈1–3% total ⇒ 12.19 → ~12.5 tok/s (DERIVED, GUESS-heavy). **Not 24.4.**
- dead-list check: closest = 69 R7 zero-copy mmap + 60/61 direct-arena reads. Changed condition claimed: disk free went from **5.8 GiB** (69 `plan.md:59`, MEASURED then) to **38 GiB** (`df -h /System/Volumes/Data`, MEASURED now, 460 GiB size / 392 GiB used). Still insufficient: sidecar is 51.7 GB (69 `plan.md:59`; 2,104,554 B/slot × 24,576, `plan.md:56-57`) > 38 GiB; a 6-of-7-layout trim needs ~43.72 GiB (F8e-c:139) > 38 GiB. Also F8e-c:138 caps the time prize at ≤2.28%. Changed condition does not flip the kill.
- cheapest offline test: on saved GGUF, run the same repack bit transform offline and byte-compare to a runtime-repacked expert for each of the 7 layouts; size the sidecar. No model load, no build.
- confidence: **low** — exactness provable, but disk shortfall and a ≤2.3% time ceiling kill the payoff.

### IDEA 2 — MoEShift-style native-layout GEMV kernel (fuse repack into the matvec)
- lens / stance: L23 / literature (MoEShift / llama.cpp native-GGUF kernels; "read bytes once, in the layout the kernel consumes").
- mechanism: replace `moe_expert_load` + GEMV consumers with kernels that dequantize native IQ3_S/IQ3_XXS/… blocks inline from a shared buffer; `pread` lands native bytes directly into an arena slot; no staging, no repack dispatch.
- exact because: identical dequant arithmetic per weight (gate/up/down) → bitwise-identical MoE output, pending a per-format unit test against the current kernel.
- memory delta: −0.220 GB staging, ~0 format growth; +≈100 slots; total unchanged.
- gain arithmetic: same ≤1.5–2.3% time ceiling as IDEA 1 (FACTS.md:43-44, F8e-c:138), plus ~1–2% from slots ⇒ ~12.5 tok/s (DERIVED/GUESS).
- dead-list check: closest = 31 T1 / 60 idea "direct arena reads (skip the 2.6 ms repack)" KILL; "impossible: IQ3_S bytes bit-transformed and tile-ordered" (`60-decode-speed-freebuff/ideas.md:152`, F8b-a:33). Changed condition: 69 `plan.md:63-64` explicitly leaves this as "a large kernel rewrite — a separate multi-session project", i.e. never attempted, not disproven. But exactness is unproven across all 7 formats and the payoff ceiling is ≤2.3% — not a 2x path.
- cheapest offline test: write ONE native-IQ3_S GEMV micro-kernel in isolation and diff its dequant output against `gguf_repack.metal` + current GEMV for random 2048-row blocks. No model load.
- confidence: **low** — possible in principle, but unproven exactness, huge effort, negligible payoff.

## Why zero survive

1. The prize L23 targets (a CPU/host copy) does not exist: reads already DMA into GPU-visible unified memory, and the sole remaining step is a bit-exact GPU transform (F8a-a:26, 31 T1).
2. Removing that transform is worth ≤2.3% of a cycle (F8e-c:138) — the calibrated model (FACTS.md:128-145) needs bytes/token ÷2.56 or fixed time hidden, neither of which this touches.
3. Freeing the 0.220 GB staging is blocked one-lane-deep (F8b-b:21) and already at 1 lane (splash-chat:27).
4. The on-disk pre-shuffled sidecar is exact but disk-bound (51.7 GB needed vs 38 GiB free, MEASURED) and time-bound (≤2.3%). No literature method on disk or known to me evades both.

No new/external hardware, no cloud, no mlock/file-backed arena, no format or quantisation change proposed.
