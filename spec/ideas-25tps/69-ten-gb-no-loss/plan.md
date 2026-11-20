# Plan — 69
1. Measure first (T1–T2): ledger + arena sweep. Knobs: expert-memory MiB (9200M cap in handover), slot count.
   Footprint from /usr/bin/time -l only (never peak_resident_pages_bytes, AGENTS §10.3).
2. Free reclaim (T3): each candidate behind an env flag, ABAB vs off, ledger delta + tg/s.
   Touchpoints: prefill scratch owner, embedding loader (weights.rs), ExpertStore read path (F_NOCACHE to stop
   page-cache double copy), Metal buffer sizing, draft loader.
3. Give reclaimed MB back to the arena only if under 10 GB; otherwise bank it.
4. Smarter cache (T4) at the 10 GB point: next-use eviction + hot-set pinning (spec 38 work); then prefetch (T5).
5. Combined gate (T6): A1–A4.
Risks: kept/ready gains already plateaued in spec 38 ("Belady caps eviction"); if R4/R5 give <1 tok/s, the
remaining gap must come from R3 bytes put back into arena. Fallback: report the best ≤10 GB point + curve.
Mapping: R1→T1, R2→T2, R3→T3, R6→T3d, R4→T4, R5→T5, A*→T6.

## Amendment A4 (2026-11-20): R7 is the only rung that can close the 4.7 tok/s gap
Evidence (implementation_notes.md, "DECISIVE"): at 2,362 slots LRU=53%, Belady=74.2% (= today's 15 GB
speed). But every *causal* eviction policy fails to capture that gap: decayed frequency and LRFU are flat
or worse, and a one-block-lookahead hybrid is exactly flat at 56.2%. A whole cycle of lookahead reaches
only 61.3%. So R4/R5 cannot deliver; stop spending GPU time on eviction flags.

R7 design — move the expert arena from **anonymous** memory to **clean file-backed** mmap:
1. `experts.bin` is 51.15 GB, each projection 16 KiB-aligned (code map §5). mmap it in ≤5 chunks of
   ≤12 GB (Metal max buffer length 14.3 GB), wrap each with the existing
   `MetalBackend::wrapSharedMemory()` (`MetalBackend.mm:2140-2175`, already used for weight shards).
2. Populate the GPU slot table **once** with each (block, expert)'s fixed file offset instead of a
   dynamically claimed arena slot. No staging→arena repack kernel on the hot path.
3. Residency is the page cache: `madvise(MADV_WILLNEED)` on lookahead-predicted expert ranges,
   `MADV_DONTNEED` on cold ranges to bound file-cache growth.
4. Memory accounting (gate A1 + A2): dropping the 4.2 GB anonymous arena cuts footprint from ~10.4 GB
   to ~6.2 GB (A1 passes). Letting the file cache hold ~11 GB keeps
   `Cached Files + footprint ≈ 17.2 GB`, unchanged from today's 17.4 GB (A2 passes). The 7 GB already
   in the page cache today becomes directly usable by the GPU for the first time.
5. Effective cache 11 GB ≈ 5,300 slots; measured LRU curve at 6,000 slots = 82.6% hits, comfortably
   above the 74% needed for ~15 tok/s.

**Principal risk**: GPU access to a file page that is not resident. Apple Silicon cannot recover from a
GPU page fault, so WILLNEED must complete before the kernel reads the page. Test this FIRST with a
standalone probe (mmap one 2 GB window, wrap it, random GPU reads with/without pre-touch) before
touching ExpertStore. If GPU faults are fatal, fallback is to keep a small anonymous "safety" arena for
lookahead-unpredicted experts and mmap only the predicted hot set.

Rung order after A4: R7 probe → R7 full flag-gated implementation → T6 combined gate.

## Amendment A5 (2026-11-20): R7 probe result and HARD BLOCKER — needs user decision
Probe (`/private/var/folders/.../opencode/r7probe/probe.mm`, standalone Metal, 512 MiB mmap of a file,
4,096 scattered 16-byte GPU reads):
- wrap with `newBufferWithBytesNoCopy` works; all command buffers complete (`status=4`), **no fatal GPU
  page faults** — the original principal risk is removed.
- cold (no pre-touch): **12.11 ms**; after `madvise(MADV_WILLNEED)`: **6.15 ms** (issue cost 12.54 ms);
  after CPU pre-touch: **5.87 ms** (cost 16.28 ms); already resident: **0.16 ms**. So residency is
  worth ~75x, and pre-touch must be issued with enough lead time.

New blocker — **layout mismatch + no disk space**:
- `experts.bin` stores native GGUF projections (six sizes: 460,800 / 524,800 / 627,200 / 704,000 /
  870,400 / 921,600 B; 73,728 projections; 50,292,326,400 B total).
- The GPU arena stores 9 separately aligned planes per expert (`arenaBytes` in ExpertStore.cpp:514;
  `gguf_repack.metal` converts native → planes). Measured 4,968,955,904 B / 2,362 slots = 2,104,554 B
  per repacked slot vs 50,292,326,400 / 24,576 = 2,045,992 B native — repacked is ~2.9% **larger**.
- So the GPU cannot read the mmap'd file directly. Options and their blockers:
  1. Pre-build a separate repacked file: needs ~51.7 GB. **Only 5.8 GiB free on /System/Volumes/Data.**
  2. Repack in place: does not fit (~2.9% larger). Could use a sparse 51.7 GB companion file filled
     lazily with hole-punching, but the working set (~11 GB) still exceeds the 5.8 GiB free disk, so
     the directly-usable cache would cap at ~5 GB ≈ 2,400 slots — **no gain over today's arena**.
  3. Rewrite the MoE kernels to consume native GGUF layout directly (fuse repack into GEMM): no disk
     cost, but a large kernel rewrite — a separate multi-session project.
This is a hardware-level capacity limit (internal disk), not a software dead end. Per spec A3 rule 2c,
it requires a user decision; the question is recorded here and asked in the session.
