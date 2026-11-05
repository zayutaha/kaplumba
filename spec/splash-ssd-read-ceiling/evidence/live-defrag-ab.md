# Live defrag A/B (T10-T15)

## Alignment audit (T14, read-only; Splash worktree /private/tmp/splash-t8a-coldscore at 9513de3)
Question: are demand and read-ahead preads 16 KiB-aligned at offset AND length (F_NOCACHE preads that are not fill the page cache, Phase 0)?

- `runtime/model/WeightSource.cpp:28` -- the only expert-path `pread`, inside `readWeightBytes` (:23), is a plain loop; it does NO alignment itself. `:38` sets `F_NOCACHE` (default on; `SPLASH_WEIGHT_NOCACHE=0` turns it off and enables `F_RDAHEAD`, :44-46). Alignment is entirely the caller's job.
- `runtime/model/ExpertStore.cpp:253` `kPageBytes = 16 << 10`; the comment at :246-252 states the rule (F_NOCACHE reads must start and end on pages in file and memory, else they go through the buffer cache).
- Demand AND read-ahead share one builder, `ExpertStore::Impl::addGroup` (:1291-1319), called from demand `stage` (:1464, :2128, piece size `kLoadStepBytes` = 4 MiB, `WeightImages.hpp:19`) and read-ahead (:1963, `kAheadPieceBytes` = 1 MiB, :244). For an expert whose rows are stored contiguously in the GGUF (`storedRepackRows`, `GgufPreparation.cpp:597`): `start = floor16K(offset)` (:1305), `run.bytes = min(alignUp16K(offset+bytes), file size) - start` (:1309), pieces are multiples of 1 or 4 MiB from `run.offset` (:1310-1313, :1344 `readFile(run.offset + piece.from)`). **Offset and length are 16 KiB-aligned**; the leading `inPage` bytes are skipped when addressing (:805, :1308).
- Memory side: staging slots have `width = alignUp(nativeBytes, 16 KiB) + 16 KiB` (:361), so destination offsets are page multiples too.
- Only exception on this path: the final page of a file (shard 1 size % 16384 = 2560), clipped by `min(..., file->bytes())`; touches one page per file, irrelevant.
- **Unaligned fallback**: when `storedRepackRows` returns nullopt (`GgufPreparation.cpp:604`: a non-`Stored` reader, a row permutation, or a multi-expert run crossing an order boundary), `readPiece` takes `readRepackRows` (`ExpertStore.cpp:1347`) -> `readRows` -> `rows.file->readData(offset + start*rowBytes ...)` (`GgufPreparation.cpp:332`), which is unaligned at both ends. I did not determine whether any IQ3_S expert tensor takes this path.
- Other preads: `GgufFile.cpp:65` (header buffer) and `SlotFile.cpp:278,455` (slot file, not expert reads).
- Empirical cross-check: after every one of the 6 live runs (1024 tokens, ~265 GB demand each) the page-cache residency of all three gguf files (original shard 1, shard 2, defrag shard 1) was 0.00% (`resident_after` in runs.jsonl). So the live read path did not fill the page cache; the Phase 0 contamination problem does not occur in Splash's default path. Verdict: **aligned, no change needed** (the only unproven corner is the unaligned fallback above).

## Setup (T11/T12)
- Binary `/private/tmp/splash-t8a-build/splash` SHA-256 `38942cbe...` (verified), source 9513de3. Harness = `/private/tmp/splash-t1/five_theories.py` imported unchanged for prompt (PROSE), BASE_ENV, launch args, request body (greedy, seed 42, `reasoning_effort: none`, stream), arm env of `ra-off` (`SPLASH_EXPERT_READ_AHEAD=off`: demand bytes == total traffic, so the I/O effect is not diluted by read-ahead). Runner: `bench/live_ab/live_ab.py` (one fresh server per run, `lockf -k /private/tmp/claude-501/kaplumba-disk.lock`, direct launch, 18 GiB guard on).
- A model dir = the harness's `.selections/67b829a2...` (-> `.resolved/df8b3430...` -> `/private/tmp/kaplumba-splash-ggufs/iq3/*` -> `~/Downloads/*.gguf`).
- B model dir = `~/.kaplumba/models/splash-iq3-defrag/root/.resolved/df8b3430...` (copy of the same selection, `target/` symlinks -> `~/.kaplumba/models/splash-iq3-defrag/ggufs/` = fresh shard 1 + original shard 2). Splash refuses a model dir whose parent is not named `.resolved` ("not a model directory Splash prepared", `install/assembly.py:348`), hence the separate root. Splash's log still prints the original gguf path (it prints the model.json record), so `lsof -p <engine>` was used to prove B opens `.kaplumba/models/splash-iq3-defrag/...00001...gguf` (fd 8) plus the original shard 2 (fd 9); A opens `~/Downloads/...00001...` (`bench/live_ab/lsof_check.py`).
- Copy: `dd bs=64m` 63.65 s, sha256 equal to the original (and to the model.json digest). Extents (full walk): original 186,621 extents, avg 0.28 MiB, median 0.02 MiB, 96.1% < 1 MiB; fresh copy 12,250 extents, avg 4.27 MiB, median 2.32 MiB, 0.1% < 1 MiB (lower than the 10 MiB of the 12 GB test copy: only ~39 GiB was free while writing 54.8 GB). Shard 2 unchanged (1,950 extents, avg 14 MiB).
- Before every run all three gguf files were evicted with `msync(MS_INVALIDATE)` on a MAP_SHARED mmap and mincore showed 0.00% resident (the fresh copy started at 24% resident right after the sha pass, 0% after evict); after every run residency was again 0.00%.

## Per-run (1024 outputs, greedy, order A B A B A B)
| run | arm | tok/s (log) | tok/s (1024/first-token-to-done) | tok/cycle | hit | demand GB | MB/token | eff GB/s | wall s | phys_footprint peak GiB | swap used before->after |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | A | 8.8 | 8.84 | 2.4 | 69.00% | 264.97 | 258.8 | 2.29 | 128.5 | 17.93 | 4817M->4746M |
| 2 | B | 10.8 | 10.82 | 2.3 | 68.52% | 271.16 | 264.8 | 2.87 | 104.6 | 17.93 | 4746M->4712M |
| 3 | A | 8.8 | 8.78 | 2.4 | 68.84% | 266.90 | 260.6 | 2.29 | 129.4 | 17.76 | 4712M->4688M |
| 4 | B | 10.8 | 10.78 | 2.3 | 68.58% | 271.91 | 265.5 | 2.86 | 105.0 | 17.93 | 4688M->4741M |
| 5 | A | 8.7 | 8.69 | 2.3 | 69.14% | 267.04 | 260.8 | 2.27 | 130.5 | 17.93 | 4741M->4716M |
| 6 | B | 10.8 | 10.77 | 2.3 | 68.58% | 271.91 | 265.5 | 2.86 | 105.0 | 17.93 | 4716M->4766M |

phys_footprint = `ri_lifetime_max_phys_footprint` via `proc_pid_rusage` on the engine pid (same source as `/usr/bin/time -l`, which cannot be used here: the server python does not wait for the engine and the stop signal kills `time` before it prints; wrapping the server only gave the python's 0.7 GB). Read after the request finished. 17.93 GiB is just under the 18 GiB guard, in both arms.

Medians [min-max] (3 runs each): 
| | tok/s (1024/ftd) | MB/token | eff GB/s | hit | ms/token |
|---|---|---|---|---|---|
| A original | 8.78 [8.69-8.84] | 260.6 [258.8-260.8] | 2.29 [2.27-2.29] | 69.00% [68.84-69.14] | 113.9 |
| B fresh copy | 10.78 [10.77-10.82] | 265.5 [264.8-265.5] | 2.86 [2.86-2.87] | 68.58% [68.52-68.58] | 92.8 |

## Verdict
- **tok/s improved +22.8% (8.78 -> 10.78), with no overlap between arms (spread < 0.15 tok/s per arm, gap 2.0).** Effective read rate +25% (2.29 -> 2.86 GB/s). No engine change, same binary, same flags.
- Bytes did not change: MB/token is +1.9% higher for B (265.5 vs 260.6) and hit rate 0.4 pt lower; this is cycle-to-cycle routing drift, not a cause of the gain (it works against B).
- Versus prediction: the replay predicted +41% read rate (3.09 -> 4.36 GB/s). Live decode realised +25% GB/s. The live rates (2.3/2.9) are below the replay rates because live GB/s divides by whole decode time (compute, sync, and bursts that are smaller/serial), so the same absolute saving shows up as a smaller ratio. Consistency check (inference, not a measurement): at 260 MB/token the replay rates imply 84 ms vs 60 ms of pure read time per token, a 23 ms saving; the observed saving is 21 ms/token (113.9 -> 92.8 ms). So the live gain matches the replay's absolute time saved; it is about 55% of the "fully I/O-bound at replay rate" prediction (11.9 -> 16.5 tok/s) because roughly 30+ ms/token is not overlapped with I/O.
- **Output identity: PASS.** All six 1024-token outputs are byte-identical (`cmp`; sha256 prefix `c49a9d69...` x6; output_tokens 1024 each). This compares decoded text, not raw token ids; the SSE stream does not carry ids. Greedy plus verify-gated speculation is deterministic here (the "outputs can differ run to run" warning in the Splash log did not materialise in 6/6 runs). The identity check was not separately sabotaged beyond `cmp` on distinct files.
- Caveats: one prompt, one binary; first runs after the write were hours-fresh not days-aged (the Phase 0 decay of fresh-write inflation was 18% on raw reads; live arms did not drift: B was 10.82, 10.78, 10.77 across ~25 minutes). Extent avg of the fresh copy is only 4.27 MiB, so a copy made with more free space (or a purpose-built contiguous layout) may do better. The B file lives on the same volume, and swap used was ~4.7 GB in all runs (pre-existing).
- State: fresh copy and the B model root are left in place (`~/.kaplumba/models/splash-iq3-defrag/`, 55 GB, df shows 37 GiB free). Originals untouched. No model process left running.
