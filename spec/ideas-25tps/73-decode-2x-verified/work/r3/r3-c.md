# R3c — can an unprivileged macOS process evict specific file pages?

## Verdict

**Yes — one call does it: `msync(MS_INVALIDATE)` on a `MAP_SHARED` file mapping, no root, no
write, exact.** It drops 100% of clean file pages in the targeted range and leaves adjacent
ranges untouched. It works on a read-only (`PROT_READ`) mapping, and it evicts pages that were
loaded by `pread` through a *different* fd (the engine's real read path) — proved below.
Measured cost **≈30 µs/MB** (0.42–0.52 µs per 16 KiB page, ~29 µs per 896 KiB expert piece),
≈1.9 µs for a single-page call. `madvise(MADV_DONTNEED/FREE/FREE_REUSABLE)`, `posix_madvise`,
`MS_KILLPAGES`, `MS_DEACTIVATE`, `F_FLUSH_DATA`, `F_FULLFSYNC` and `F_GLOBAL_NOCACHE` do **not**
drop pages synchronously on this box.

This makes page-cache *replacement* steerable in principle, but it does **not** change the
no-go: at today's effective capacity the absolute best page-cache contents (Belady@2.5 GB)
give 451.1 MB/cycle → **18.5 tok/s** on the P0 ledger (r2-d.md:134), and the invalidation cost
at engine scale is another ~12 ms/cycle. Neither 24.4 nor anything close is reachable by this
family. No engine change is proposed.

## Machine / sources

- MEASURED (commands): `sw_vers` → macOS 27.0 (26A5425a); `sysctl -n hw.pagesize` → 16384;
  `sysctl -n hw.memsize` → 25,769,803,776; `df -h /Users/zayaantaha/Library/Caches` → 39 GiB free
  of 460 (APFS). No model, no build, no engine, no `spec/**/bench/` harness run.
- MEASURED (headers/man): `/Library/Developer/CommandLineTools/SDKs/MacOSX27.0.sdk/usr/include/sys/mman.h:185-191`
  (`MS_INVALIDATE 0x2`, `MS_KILLPAGES 0x4`, `MS_DEACTIVATE 0x8`), `:203-221` (`MADV_*` 0–9);
  `sys/fcntl.h:248-264` (`F_FLUSH_DATA 40`, `F_NOCACHE 48`, `F_FULLFSYNC 51`,
  `F_GLOBAL_NOCACHE 55`); `man madvise`, `man msync`, `man mincore` (man pages document only
  `MS_ASYNC/MS_SYNC/MS_INVALIDATE` and `MADV_*` through `MADV_FREE`, not the Apple-specific
  flags). `mman.h:224-230` defines the `mincore` bits used (INCORE 0x1, MODIFIED 0x4|0x10).
- Baseline (used, not re-simulated — R3c is a syscall measurement, not a cache simulation):
  739.5 phys MB/cycle (c1-a.md:66,95-97; r2-d.md:22), P0 ledger FACTS.md:159-162, rate 4.25
  GB/s, idle 25.3 ms, τ 2.4295 (r2-d.md:35-37). Reproduced arithmetic:
  739.5/4.25 = 174.0 ms busy + 25.3 idle = 199.3 ms → 2.4295×1000/199.3 = **12.19 tok/s**.
- Scripts (all under `work/r3/r3-c/`): `r3c_probe.py` → `r3c_probe_out.json` (matrix of 20
  calls, 32 MiB scratch file), `r3c_cost.py` → `r3c_cost_out.json` (15-rep medians),
  `r3c_pread_path.py` → `r3c_pread_path_out.json` (pread-path proof). `r3c_probe_out_v1.json`
  is the first run (before the F_NOCACHE clear was fixed to MS_INVALIDATE); superseded.

## Which calls drop clean file pages (MEASURED, 32 MiB = 2048 pages, mincore immediately before/after)

| call | rc | resident before → after | dropped | call µs/MB (single 32 MB) | mtime changed | data intact |
|---|---|---|---|---|---|---|
| **`msync(MS_INVALIDATE=0x2)` rw MAP_SHARED** | 0 | 2048 → 0 | **100%** | 28.8–47.7 | no | yes |
| **`msync(MS_INVALIDATE=0x2)` READ-ONLY mmap** | 0 | 2048 → 0 | **100%** | 28.8 | no | yes |
| `msync(MS_INVALIDATE\|MS_SYNC=0x12)` rw | 0 | 2048 → 0 | **100%** | 30.7 | no | yes |
| `madvise(MADV_DONTNEED=4)` rw / ro | 0 | 2048 → 2048 | 0% | 4.8 / 3.8 | no | yes |
| `posix_madvise(POSIX_MADV_DONTNEED=4)` | 0 | 2048 → 2048 | 0% | 4.3 | no | yes |
| `madvise(MADV_FREE=5)` | 0 | 2048 → 2048 | 0% | 5.0 | no | yes |
| `madvise(MADV_FREE_REUSABLE=7)` | 0 | 2048 → 2048 | 0% | 4.1 | no | yes |
| `msync(MS_KILLPAGES=0x4)` rw / ro | 0 | 2048 → 2048 | 0% | 3.9 / 0.1 | no | yes |
| `msync(MS_DEACTIVATE=0x8)` rw | 0 | 2048 → 2048 | 0% | 3.4 | no | yes |
| `fcntl(F_FLUSH_DATA=40)` | 0 | 2048 → 2048 | 0% | 0.45 | no | yes |
| `fcntl(F_FULLFSYNC=51)` | 0 | 2048 → 2048 | 0% | 299.8 | no | yes |
| `fcntl(F_GLOBAL_NOCACHE=1→0)` | 0 | 2048 → 2048 → 2048 | 0% | — | no | yes |

Notes on the no-drop calls: after `MADV_DONTNEED/FREE/FREE_REUSABLE` mincore still reports all
pages resident, but the *re-fault* is ~6× slower (49–56 µs/MB vs ~4–8 µs/MB control) — the pages
are marked inactive/reusable, not discarded. No test under real memory pressure was run (would
need to perturb the host and is out of scope): **whether they drop pages minutes later is NOT
FOUND**. They are not usable as a synchronous replacement primitive.

### Sabotage row (mandatory)

| sabotage (same script, broken assumption) | rc | resident before → after | expected | observed |
|---|---|---|---|---|
| `madvise(bogus advice=999)` | **−1 / EINVAL** | 2048 → 2048 (0% drop) | no drop if mincore is really measuring the call, not a constant | PASS |
| `CONTROL madvise(MADV_NORMAL=0)` / `MADV_WILLNEED=3` | 0 | 2048 → 2048 (0% drop) | no drop | PASS |

If the measurement were a constant "100% dropped" artefact, the EINVAL row would have reported a
drop; it did not. `r3c_cost.py` repeats `msync(MS_INVALIDATE)` 15× at five sizes and gets
100.0% drop on every single rep (`drop_pct_min = drop_pct_max = 100.0`) — also a sabotage against
a one-off/cached result.

### Cost of the working call (MEASURED, 15 reps, medians; `r3c_cost_out.json`)

| range | pages | median µs | µs/MB | µs/page | min–max µs |
|---|---|---|---|---|---|
| 16 KiB | 1 | 1.875 | 114.4 | 1.875 | 1.29–4.71 |
| 896 KiB (one expert projection) | 56 | 29.0 | 31.6 | 0.518 | 23.5–40.8 |
| 2.1 MiB | 132 | 64.9 | 30.0 | 0.491 | 52.3–69.8 |
| 8 MiB | 512 | 213.6 | 25.5 | 0.417 | 190.9–239.2 |
| 32 MiB | 2048 | 964.7 | 28.8 | 0.471 | 821.8–1221.6 |

So ≈30 µs/MB for realistic pieces; significant fixed cost only below ~8 pages.

### Decisive test: evicting *pread*-loaded pages through a never-faulted mapping (`r3c_pread_path_out.json`)

A 896 KiB `PROT_READ` `MAP_SHARED` mapping at offset 4 MiB is created and **never read through**;
all data traffic is `pread` on other fds.

| step | resident pages / 56 |
|---|---|
| initial, never touched | 0 |
| cached `pread` via other fd | 56 |
| **`msync(MS_INVALIDATE)` on unused mapping** | **0** |
| `F_NOCACHE=1` `pread` via other fd | 0 |
| cached `pread` again | 56 |
| second `msync(MS_INVALIDATE)` | 0 |

This proves the primitive can steer the UBC for the engine's actual pread-based read path with a
zero-resident-memory mapping handle (51 GB experts.bin can be mapped for address space only; no
footprint growth, no mlock, no wired memory).

### Admission control re-measured on scratch (MEASURED, 8 reps; `r3c_cost_out.json`)

| read | pages resident after | median read µs | µs/MB |
|---|---|---|---|
| `F_NOCACHE=1`, 896 KiB | **0%** (0/56, 8/8 reps) | 356.3 | 388.3 |
| `F_NOCACHE=0`, 896 KiB control | 100% (56/56) | 314.4 | 342.6 |
| `F_NOCACHE=1`, 2.1 MiB | **51.5%** (68/132, 8/8 reps) | 529.5 | 244.8 |
| `F_NOCACHE=0`, 2.1 MiB control | 100% (132/132) | 530.2 | 245.2 |

The 2.1 MiB figure reproduces P1b's 52.6% (FACTS.md:180) on a different file; the 896 KiB
figure confirms the engine-sized pieces (448–896 KiB, FACTS.md:157) can be admitted bypass.
Cold-read cost of F_NOCACHE is ~+13% at 896 KiB and ~0% at 2.1 MiB — these are scratch-file
single-thread timings, NOT the engine's 4.25 GB/s rate.

### Side effects (MEASURED)

- Clean pages: mtime unchanged, data byte-for-byte intact after re-fault, in all matrix rows.
- Dirty page (one 16 KiB page modified through a writable mapping): `MS_INVALIDATE` and
  `MS_INVALIDATE|MS_SYNC` both had `MINCORE_MODIFIED=1` before, changed mtime, dropped the page,
  and preserved the written value `0xAA` on re-fault — i.e. they **write dirty data back**, they
  do not discard it. Expert reads use a read-only path, so no dirty pages are involved; do not
  apply this to writable staging/arena mappings if a write-back is unwanted.
- `F_FULLFSYNC` costs ~300 µs/MB and issues a device flush without touching residency; no use.

## Ledger impact — why this does not rescue the target

- DERIVED: best possible page-cache *contents* at today's effective 2.5 GB = 451.1 MB/cycle
  (r2-d.md:43) → 106.1 ms busy + 25.3 idle = 131.4 ms → **18.5 tok/s** (r2-d.md:134). This is
  an absolute ceiling on the cache-content family at fixed capacity; steering via `msync` can at
  best approach it, never exceed it.
- DERIVED: closing 739.5 → 451.1 MB/cycle removes 288.4 MB/cycle ≈ 412 expert pieces
  (632,403 reads / 366 cycles = 1,728 reads/cycle, c1-a.md:27-35; 0.70 MB/read, FACTS.md:157).
  Invalidating ~412 pieces × 29 µs = **11.9 ms/cycle** (+6% on the 199.3 ms cycle) →
  2429.5/143.3 = **17.0 tok/s**. Invalidating every read costs 1,728 × 29 µs = 50 ms/cycle.
  Even with the cost fully hidden, 18.5 < 24.4.
- DERIVED target check (R3 rule): 24.4 tok/s at idle 25.3 needs ≈316 MB/cycle; at 451.1
  MB/cycle the cycle is 131.4 ms → 18.5 tok/s, i.e. 24% short of 24.4.

## Dead-list check (WORKER-RULES §7)

- `spec/ideas-25tps/README.md:30` and `SIXTY_SHORTLIST.md:82-85` kill the "arena/page-cache
  exclusive victim cache" (D07): the kill targets **`F_RDADVISE`-on-arena-eviction** and says the
  F_NOCACHE half already ships. That is a different mechanism (prefetch-in, not evict-out).
  `ExpertStore.cpp:385-395` and `splash-chat:25-48` show `SPLASH_WEIGHT_NOCACHE=1` applies to
  weights, while `SPLASH_EXPERT_READ_CACHE=1` makes *all expert reads cacheable* — so the README's
  "engine already uses F_NOCACHE" is about weights, not experts. No prior dead-list entry tests
  `msync(MS_INVALIDATE)` on expert pages; this report is a feasibility measurement, not a
  re-proposal of the killed prefetch idea.
- FACTS.md:111-122 §Dead checked: "page-cache double-copy, file-backed arena / mlock" killed;
  this proposal needs neither (the mapping is never faulted, no memory growth).
- `67-decode-2x/spec.md` and `72-sixteen-live-tests/tasks.md`: no `msync`/`madvise` entry.
- No new hardware, no quality change (clean-page invalidation cannot alter file bytes), no
  memory growth, no model load, no build.

## Cleanup

Scratch file was `/Users/zayaantaha/Library/Caches/k73-r3c/big.bin` only:

```
BEFORE:  32M  /Users/zayaantaha/Library/Caches/k73-r3c
AFTER:   du: /Users/zayaantaha/Library/Caches/k73-r3c: No such file or directory  (dir removed)
```

Scripts and JSON results remain in `work/r3/r3-c/` (no engine source touched).
