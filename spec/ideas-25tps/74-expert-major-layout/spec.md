# Spec 74 — expert-major layout of experts.bin (spec 73 PLAN-BEST-EXACT Stage 1)

## Goal
Make each expert's three projections (gate, up, down) adjacent on disk. Then the SSD serves an expert's reads from one
neighbourhood instead of three regions ~0.3–0.5 GB apart, which raises the SSD rate while busy. That rate is the binding
decode resource at the 10.7 GB config. Target metric: **tg/s, multi-turn sampled (recommended preset)**. Forecast
+0.69…+0.93 tok/s over the Gate 0 median: P1b measured FAR/NEAR ×1.065–1.088 on the real file
(`73-decode-2x-verified/work/p1b/p1b-a.md`, r4-b §2 row E).

## Decisions (user, 2026-11-21)
- Build the best exact plan at 10.7 GB, stage by stage. This is Stage 1.
- The repack tool may be Python. It is one-off offline tooling in this spec's `bench/` dir and never runs during chat.
- Rewrite `~/.kaplumba/models/splash-iq3-packed/experts.bin` IN PLACE. Disk has 38 GiB free and the file is 51.15 GB,
  so a full copy does not fit. Rollback = reverse transpose, or rebuild from the GGUF
  (`69-ten-gb-no-loss/bench/rebuild_packed_experts.py`, ~1 h).

## Non-goals / restrictions
- No change to any expert byte. Same bytes at new offsets, so outputs must be bit-identical.
- No engine source change unless T1 proves one is needed. The engine already reads through `.idx`
  (`ExpertStore.cpp:303-330`).
- No memory increase: phys_footprint, wired, Cached Files and swap must not rise. No quant or format change. No new
  hardware.
- One model process at a time, only via `bench_common/gpujob.py`, with `--expert-memory 4950M` and
  `72-sixteen-live-tests/assert_config.sh`.
- Never run the repack while a model process or another SSD benchmark is running.
- Workers never commit; the coordinator commits.

## Requirements
- R1 The repack transposes block by block, in place. Block b's region (its 3 tensors, contiguous in today's file) is
  rewritten so that each expert e occupies [gate e][up e][down e]. Each projection starts 16 KiB aligned. That is the
  engine's z order (`ExpertStore.cpp:494`) and the order `SPLASH_PACKED_MERGE` expects (`:869-870`). A block's region
  size is unchanged.
- R2 The repack is crash-safe and resumable:
  - a journal file (≤1.2 GB, on the same volume) holds the block's original bytes, plus a state file;
  - after a kill at ANY point, a re-run finishes or restores that block and never leaves a block half-written without
    its journal.
- R3 (AMENDED 2026-11-21 after T2: per-block atomic idx rewrite after each verified block; original kept as
  `experts.idx.tensor-major`; proven by the crash matrix + S6 sabotage.) Was: The new `experts.idx` (src dst bytes, same format) is written atomically (temp + rename), only after all 48 blocks
  are done and verified. Until then the old `.idx` must still describe the file, so ordering matters. Find a safe
  scheme and prove it. For example, keep `.idx` consistent per block, or tell the engine not to run during the repack.
- R4 Verification: SHA-256 of every projection (48×512×3 = 73,728) read through the NEW `.idx` equals the SHA-256
  read through the OLD `.idx` before the repack. The hashes are recorded before the repack starts.
- R5 Reverse mode: the same tool transposes back to tensor-major. Tested on synthetic files; used only as rollback.
- R6 Live result: the new layout must reach a sampled tg/s median ≥ Gate 0 median + 0.48 (70% of LOW). Also needed:
  - greedy tokens identical to the Gate 0 greedy reference;
  - SSD rate while busy (traced, `73…/bench/ssd_split.py`) up ≥ +4.5%;
  - memory gates flat.

## Acceptance criteria
- Tool tests pass on synthetic files, each sabotaged once to show it fails:
  - round trip;
  - crash at every phase, then resume;
  - hash check catches a corrupted byte;
  - a reverse-mode round trip is identical.
- The real file is repacked; R4 passes on all 73,728 projections.
- R6 passes against Gate 0. Results are in `evidence/` and `implementation_notes.md`.
- If R6 fails: record it, keep or roll back per the user's call, and stop (spec 73 R8 pilot gate).

## Open questions
- None blocking. Optional, after R6 passes: an A/B of `SPLASH_PACKED_MERGE=1` on the new layout. On the old
  tensor-major file it was slower (69 notes:328-340); on expert-major it is untested.
