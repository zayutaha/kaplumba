# Implementation notes

## Phase 0 results (2026-11-05)
Build: `clang -O2 -o ssd_ceiling bench/ssd_ceiling.c -lpthread`; probe: `clang -O2 -o ssd_probe bench/ssd_probe.c -lpthread`.
Run: `ssd_ceiling run <gguf> results.csv --reps 3` (234 rows, 0 errors); `ssd_ceiling summarize results.csv > results.md`. Evidence: `evidence/{results.csv,results.md,run.log,sanity.txt,sanity_sabotage_short.txt,probe.csv,frag_original.txt}`.
Box: M4 Pro, **APPLE SSD AP0512Z (512 GB)**, APFS on FileVault (hardware AES), pmset powermode=2 (high), no thermal/perf warnings, no model/backup/Spotlight activity. PhysMem before 14G used/10G unused, after 23G used (page cache), swap used 1.9G of 3G both before and after (unchanged).

### Harness findings (important, cost hours)
- `purge` needs root. **`msync(MS_INVALIDATE)` on a MAP_SHARED mmap of the whole file evicts it from the page cache without root** (resident 18.7% -> 0.0%). First sweep (pid 57695) was aborted: 18.7% of pages were resident from earlier runs, so the mincore reject-sampler spun forever at 4 MB ranges (~100% rejected). Fixed: `evict()` before every config; mincore filter kept.
- Sanity (evidence/sanity.txt): S1 bytes==requested, errors 0; S2 content == mmap, 0 mismatches; S3 cache-on re-read of same 1 GiB: pass0 3.51 GB/s, pass1 114.6, pass2 117.8 (impossible rates => cache-defeat is essential); S3b F_NOCACHE re-read of cached region 122 GB/s (F_NOCACHE does NOT bypass resident pages); S4 after evict() resident=0 and F_NOCACHE re-read 3.63 GB/s. Sabotage `-DSABOTAGE_SHORT` build: errors=1000207 (flagged, failure mode = error count +1e6 on short read).

### Headline numbers (medians of 3 interleaved reps, GB/s; spread <=0.1 unless noted)
Today pattern (3 preads/expert, 32 threads, barrier per burst), F_NOCACHE on / off: N=2 2.62/2.71, N=4 2.85/3.01, N=8 3.17/3.29, N=16 3.20/3.43. (Live decode ~2.2 effective is consistent: burst size 2-16 is latency-bound.)
Sorted-by-offset: no gain (3.23/3.43 at N=16). repack2M (N contiguous 2 MB per burst): 2.63..3.41 on, 2.72..3.60 off at N=2..16.
Random aligned sweep, no barriers (nocache on): 256K QD64 2.66; 512K QD64 2.90; 1M QD64 3.59; 2M QD32 4.01 / QD64 3.99; 4M QD4 4.23; 8M QD4 4.23, QD64 4.18. Cache-off: 8M QD4 4.25 (best of whole sweep), 2M QD64 4.06. QD beyond 4 for >=2 MB adds nothing; latency just grows (8M QD64 p50 133 ms).
**Ceiling on the shard as stored: ~4.25 GB/s. Gate (>=4.5) FAILS on the existing file for every pattern; today's pattern reaches 3.2-3.4.**
F_NOCACHE: on/off differ <10%; off is slightly better for small/odd reads (512K QD4 3.14 vs 2.79), slightly worse for large sequential (16 MB x4: 3.62 vs 3.82 on).

### Extra scope: why not the rated ~5 GB/s? (all disk commands under lockf)
1. Sequential baseline (cold region, nc on): 64 MB x1 thread 3.69; 16 MB x4 3.88; 64 MB x4 3.83; 8 MB x8 3.60; 4 MB x16 3.49; 1 MB x32 3.31. `dd bs=64m` 8 GiB: 3.87 GB/s. So sequential == random-2MB: **not an access-pattern limit.**
2. System state: powermode 2, no thermal warning, no backupd, FileVault On (HW crypto), only Spotlight indexing enabled (idle). Nothing to fix. Drive is the 512 GB SKU (fewer NAND channels than larger SKUs; the 5 GB/s figure may be for 1 TB+).
3. Knobs (16 MB x4 seq, 3 reps; baseline 3.82-3.85): QoS ui/def/bg 3.81/3.82/3.73 (no effect, bg -3%); F_RDAHEAD on/off 3.82 (no effect; with cache-on 3.57-3.6); fd per thread 3.78-3.87 (none); dest alignment 16K/64K/1M 3.82-3.89 (none); **mmap+MADV_WILLNEED+touch 1.76-1.84 (2x worse)**; aio_read 3.60-3.88 (same as pread); 32 MB x8 3.80; 2 MB random 64/128 in flight 3.92-3.99. dispatch_io/lio_listio not tried (aio and 128-deep pread saturate at the same ~3.9; same kernel path).
4. **Fragmentation is the finding.** F_LOG2PHYS_EXT on the shard: 1 GiB windows have 2662-4637 extents (avg 0.2-0.4 MiB, min 4-10 KiB) at 1-40 GiB; only the tail (50 GiB) is 1.4 MiB avg (evidence/frag_original.txt). A fresh `dd` copy of 12 GiB (scratch dir under ~/Downloads, 8.1 s, deleted afterward) has avg 15-57 MiB extents. Interleaved A/B, same binary, cold, nc on:
   - first measurement (minutes after writing the copy): copy seq 16MBx4 6.79 (x3 identical), copy rand 2MB x64 6.54-6.57, x8 6.54; original 3.87 / 3.96 / 3.33.
   - later (tens of minutes): copy rand 2MB x64 5.12-5.19, seq 5.57-5.65, 8M x4 5.85-5.93, 2M x2 5.64-5.70, 2M x16 5.54-5.65, 1M x16 5.18-5.23, 512K x16/64 4.5-4.6, 256K x16 3.96; original 2MB x64 3.91-3.98 same session.
   - Decay 6.8 -> 5.6 -> 5.2 over the session on the copy while the original stayed 3.9: freshly written data likely reads faster (SLC/recent-write effect or unmapped-page state), so **the durable gain from a defragmented/repacked file is >= +30% (3.9 -> 5.1-5.6) and ~5.5 GB/s with >=2 MB reads**; 6.5-6.8 may be a transient. Re-measure a repacked file that has aged before relying on >6. Small reads (<=512 KB) are capped ~4-4.6 even on the clean copy, so keep experts as >=1-2 MB contiguous ranges.
   - Untested: whether 4.25 -> 5.x comes from fragmentation or from the data having been rewritten (NAND placement). Both are fixed by the same remedy (repack into a fresh contiguous file), but only a fragmentation-only cause can be fixed by defrag alone.
### Verdict (R8)
- Existing shard, any pattern: max 4.25 GB/s (8 MB x QD4, random); today's pattern 3.2-3.4 (N=16) / 2.6 (N=2). Gate NOT met.
- Repacked, contiguous, fresh file: 5.1-5.9 GB/s measured with 2-8 MB reads at QD 2-4 (QD>=4 is enough); gate MET (>=4.5) but with a decay caveat above. Required: expert-contiguous 2 MB reads, 2-4 outstanding, F_NOCACHE on, pread (not mmap).
- Dead ends: QoS, RDAHEAD, fd-per-thread, alignment, aio, QD>4, sorting, mmap (all null or worse).

## T-small-repack results (2026-11-05, T6-T9)
Tool `bench/repack_test.c` (build/verify/frag/replay/rand/sweep). Details, tables, commands: `evidence/small-repack.md`. Scratch copies were deleted after commit.
- 12 layers 0,4,..,44 (12.14 GB; all expert tensors are in shard 1, shard 2 has none; types g/u/d 18/18/20, 22/22/20, 22/22/42, 18/18/42, 21/21/20). Both copies written in 11.9 s total; extents avg ~10 MiB (orig_layout 1150 extents, repacked 1182) vs 0.2-0.4 MiB on the shard.
- Trace replay (7386 sets, 79.56 GB/arm, aged median of 3): A_today_frag 3.09, A_today_clean 4.36, B_clean 4.37, A_pipe2 4.93, B_pipe2 4.80, B_pipe4 5.03. Fresh: 3.12/4.44/4.42/5.01/4.87/5.09. **Repack gives 1.00x over the clean original layout; defrag gives 1.41x; pipelining another 1.10-1.15x.**
- Raw sweep best aged: repacked 5.68 (4 experts x 2 in flight), orig_layout 5.45 (8 experts); 1 expert: 5.40 vs 4.60. Fresh 6.6-6.8 (inflation 18%, decays within minutes-hours as in Phase 0).
- **Gotcha (cost an hour):** F_NOCACHE reads that are not 16 KiB aligned on both ends still populated the page cache (25-75% of the file resident, fake 8-11 GB/s) for multi-expert reads of orig_layout. Align reads to 16 KiB (read superset) in any engine/harness; always mincore after the run, not just before. The contaminated CSV is kept as `evidence/small-repack-sweep_UNALIGNED_CONTAMINATED.csv`.
- Implication: the free wins are (1) a defragmented/rewritten shard (+41%), (2) >= 2 layer-sets / >= 6 reads in flight (+10-15%), (3) 16 KiB-aligned reads. A repacked layout is not needed for throughput on this SSD (only if the engine can keep < 6 reads in flight).
- Sabotage checks recorded: verify FAILs on a flipped byte in either file; replay with SABOTAGE_SHORT exits 3 with mismatch=887.

## T10-T15 live defrag A/B (2026-11-05) -- details in evidence/live-defrag-ab.md
- Fresh `dd bs=64m` copy of IQ3_S shard 1 (sha256 equal) gave **8.78 -> 10.78 tok/s (+22.8%)** on Splash 9513de3 binary 38942cbe, arm ra-off, 1024 outputs, 3 interleaved runs per arm, byte-identical output; effective read 2.29 -> 2.86 GB/s. Extents 0.28 -> 4.27 MiB avg.
- Gotchas: Splash accepts only model dirs whose parent is named `.resolved` (install/assembly.py:348) -> separate models root; its log prints the model.json path, not the opened file (use lsof); `time -l` around the server misses the engine, use proc_pid_rusage(ri_lifetime_max_phys_footprint); `pgrep -f live_ab.py` in a wait loop matches the waiting shell itself.
- Alignment audit: expert reads are 16 KiB-aligned (ExpertStore.cpp:1305-1313); unaligned only in readRepackRows fallback.

## T16-T19 default copy (2026-11-05) -- details in evidence/default-copy.md
- Fragmented original shard 1 deleted (sha256 verified equal to the fresh copy first, 4c1eb2ce...). Final files: `~/.kaplumba/models/splash-iq3/` (shard 1 = the T11 fresh copy, 12,250 extents avg 4.27 MiB; shard 2 `mv`ed, 1,950 extents avg 14.09 MiB). Free disk after: 88.9 GiB (was 37.9).
- A second `dd` copy made with 88.9 GiB free was WORSE (13,925 extents, avg 3.75 MiB) -> discarded. Free-space total does not buy contiguity on this APFS volume; extents come in a few MiB regardless.
- Symlink backup (before T18): `.resolved/df8b34.../target/<shard N>` -> `/private/tmp/kaplumba-splash-ggufs/iq3/<shard N>` -> `/Users/zayaantaha/Downloads/<shard N>`. Now both point directly at `/Users/zayaantaha/.kaplumba/models/splash-iq3/<shard N>`. model.json in that dir still names the /private/tmp path (log only; left alone). IQ2_XS and Q2_0 resolved dirs still use /private/tmp/kaplumba-splash-ggufs/{iq2,q2}.
- Smoke: 11.0 tok/s at 128 tokens through the default path; lsof shows splash-iq3/ opened. Runner needs an absolute OUT dir.
- Rollback is impossible for the old layout (original deleted by user decision); the md5/sha of the model is in evidence/live-defrag-setup.txt.
