# T6b — isolated backing footprint and page-fault screen (2026-11-29)

The production M32 expert fixture was run in separate processes so anonymous and file-backed expert planes were not simultaneously allocated. Each process used the same installed metallib, AF4G64 fixture, 1,024 BF16 rows and 12 M32 GPU commands. The mapped arm calls `madvise(MADV_DONTNEED)` after `msync` before wrapping the mapping; this drops the mapping's resident pages but does not guarantee that macOS evicts the file cache.

| Run | Backing | M32 median | Peak `phys_footprint` | Max RSS | Page faults | Block input ops |
|---|---|---:|---:|---:|---:|---:|
| 1 | anonymous | 18.5251 ms | 1,360,709,096 B | 1,275,985,920 B | 1 | 0 |
| 1 | mapped | 18.5301 ms | 787,400,192 B | 1,276,002,304 B | 34,996 | 0 |
| 2 | anonymous | 18.5280 ms | 1,360,872,960 B | 1,276,035,072 B | 1 | 0 |
| 2 | mapped | 18.5264 ms | 787,301,888 B | 1,275,920,384 B | 34,996 | 0 |

The mapped result preserves bitwise nonzero output from the earlier paired execution and is again bitwise equal between production M32/M64 plans here. Mean process-footprint reduction was **573,439,988 B (42.1%)**, with speed difference under 0.03%. The page faults show first GPU use faulting mapped pages back in; zero block input ops show these were OS-cache hits, not SSD reads. No actual cold-storage latency was measured.

Host observations were noisy and taken after runs: `top` unused 4,056 MiB before, 5,550 MiB after anonymous, 5,318 MiB after mapped; `vm.swapusage` remained 1,753.62 MiB used and 1,318.38 MiB free in the before/after snapshots. `memory_pressure -Q` after both reported 80% free. Do not infer total host RAM savings from this. T6b is a go for an opt-in full-image trial to establish production scale, not an 8 GB acceptance.

Reproduction build/run commands and exact output/sabotage checks are in `t6a-mapped-moe.md`. Isolated arms use:

```sh
/usr/bin/time -l <gguf-moe-benchmark> <installed-splash.metallib> compare-m64-only anonymous 1024
/usr/bin/time -l <gguf-moe-benchmark> <installed-splash.metallib> compare-m64-only mapped 1024
```
