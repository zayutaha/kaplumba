# Small-repack experiment (T-small-repack, spec/splash-ssd-read-ceiling T6-T9), 2026-11-05

Question: can the real Splash miss pattern reach >= 4.5 GB/s on a freshly written, unfragmented copy, and does a
per-expert repacked layout beat the original gate/up/down block layout? Subset = 12 layers (0,4,8,...,44) of the IQ3_S
GGUF, 12.14 GB of expert bytes, all expert tensors live in shard 1 (shard 2 has none). Mix: types g/u/d = 18/18/20, 22/22/20,
22/22/42, 18/18/42, 21/21/20 (per-expert 1.79-2.34 MB; type-42 down sized from the header gap = 460800 B/expert).

Files (in `~/.kaplumba/scratch-repack-test/`, deleted after this commit): `orig_layout.bin` (12 137 841 536 B, tensor blocks verbatim in
source-offset order) and `repacked.bin` (12 197 036 032 B, per (layer,expert) gate|up|down, each expert on a 16 KiB boundary, natural expert order).
Written with 8 MB sequential `write()`, F_NOCACHE, `fsync` + `F_FULLFSYNC`, 11.9 s for both. Tables: `small-repack/{orig,frag}_table.txt`.

## Integrity
- Full byte compare of every expert (6144 experts x 3 ranges, 24.27 GB compared) against the shard: PASS (`small-repack/verify.txt`, and again after the files were rewritten for the fresh sweep: `verify_after_rewrite.txt`).
- Sabotage (AGENTS section 3): flipped one byte in `repacked.bin` (layer 20 expert 300) and one in `orig_layout.bin` (layer 44 down block); verify printed `MISMATCH repacked layer 20 expert 300`, `MISMATCH orig block layer 44 kind 2`, `FAIL`; restored -> PASS (`verify_sabotage.txt`, `verify2.txt`).
- Replay sabotage (`-DSABOTAGE_SHORT`, 16 KiB short reads): `mismatch=887`, exit 3 (`replay_sabotage.txt`). Every real arm: bytes read == requested, mismatch 0.
- Cache control: F_NOCACHE, mincore sample before each arm, `msync(MS_INVALIDATE)` if anything resident, mincore again after; all valid runs 0.00% resident after the run.

## Extents (F_LOG2PHYS_EXT, whole file walked; `small-repack/frag.txt`)
| file | extents | avg | median (count) | byte-weighted median | min | max | extents < 1 MiB |
|---|---|---|---|---|---|---|---|
| orig_layout.bin | 1150 | 10.07 MiB | 8.00 MiB | 10.22 MiB | 0.008 MiB | 160 MiB | 27 (2.35%) |
| repacked.bin | 1182 | 9.84 MiB | 8.00 MiB | 10.80 MiB | 0.266 MiB | 80 MiB | 72 (6.09%) |
| original shard (Phase 0) | - | 0.2-0.4 MiB | | | 0.004 MiB | | |
So the fresh copies are ~25-50x less fragmented than the shard. After the rewrite, repacked.bin: 1182 extents, avg 9.84 MiB.

## 1. Raw random read sweep (coordinator's request), unit = k adjacent experts, N units in flight, F_NOCACHE, random layer/expert, >= 3 s and >= 2 GB per config (actually 3.0 s, 8-20 GB), 3 interleaved reps (B,A alternate per config), median (min-max) GB/s
Reads are the 16 KiB-aligned superset of the expert range (see "Harness finding"); GB/s counts requested bytes. "Unit" in orig_layout = k adjacent experts per tensor block = 3 concurrent reads (gate, up, down) of k x per-expert bytes, so in-flight N = 3N reads outstanding. For repacked a unit is ONE contiguous read of k experts.
Command: `repack_test sweep <file> <B|A> <table> 0,4,...,44 <k> <qd> <label> <csv>` driven by `small-repack/sweep.sh {aged|fresh}`; csv `small-repack-sweep.csv`.

### Aged (files written 15:00, sweep ~15:32-15:38, i.e. 32+ min)

repacked.bin (1 read per unit) [aged] median (min-max) GB/s
| unit \ in-flight | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 expert(s) | 3.10 (2.29-3.12) | 5.40 (5.26-5.42) | 5.40 (5.34-5.40) | 5.36 (3.26-5.39) | 5.33 (5.29-5.38) |
| 2 expert(s) | 4.51 (4.50-4.52) | 5.51 (5.50-5.57) | 5.50 (3.49-5.60) | 5.53 (4.74-5.59) | 5.54 (5.53-5.57) |
| 4 expert(s) | 5.02 (4.94-5.08) | 5.68 (4.61-5.70) | 5.64 (5.16-5.68) | 5.59 (5.58-5.71) | 5.60 (4.25-5.69) |
| 8 expert(s) | 5.30 (5.28-5.30) | 5.56 (4.08-5.62) | 5.62 (4.59-5.65) | 5.61 (5.53-5.66) | 5.56 (5.24-5.61) |

orig_layout.bin (3 reads per unit) [aged] median (min-max) GB/s
| unit \ in-flight | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 expert(s) | 4.36 (3.69-4.51) | 4.60 (4.55-4.63) | 4.59 (4.26-4.60) | 4.54 (4.51-4.62) | 4.52 (4.52-4.60) |
| 2 expert(s) | 5.01 (5.00-5.11) | 4.99 (4.93-5.09) | 4.98 (4.49-5.06) | 4.77 (3.74-5.08) | 5.05 (5.01-5.06) |
| 4 expert(s) | 5.35 (5.29-5.37) | 5.33 (3.18-5.37) | 5.28 (4.20-5.28) | 5.27 (4.27-5.36) | 5.28 (3.94-5.32) |
| 8 expert(s) | 5.44 (4.35-5.47) | 5.45 (3.78-5.46) | 5.44 (5.43-5.46) | 5.45 (5.44-5.46) | 4.77 (4.76-4.77) |

contaminated rows (resident>1%): 0

### Fresh (files rewritten 15:38:30, sweep 15:38-15:44, i.e. 0-6 min after write)

repacked.bin (1 read per unit) [fresh] median (min-max) GB/s
| unit \ in-flight | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 expert(s) | 3.46 (3.42-3.70) | 6.58 (4.78-6.58) | 6.58 (6.56-6.61) | 6.58 (6.52-6.58) | 6.58 (6.56-6.59) |
| 2 expert(s) | 5.14 (5.13-5.20) | 6.72 (6.71-6.73) | 6.61 (6.47-6.71) | 6.70 (6.66-6.71) | 6.71 (6.69-6.71) |
| 4 expert(s) | 5.86 (5.84-5.88) | 6.77 (6.76-6.77) | 6.77 (6.76-6.78) | 6.76 (6.75-6.78) | 6.76 (6.75-6.77) |
| 8 expert(s) | 6.24 (6.18-6.28) | 6.74 (6.66-6.76) | 6.77 (6.73-6.78) | 6.74 (6.70-6.76) | 6.70 (6.69-6.73) |

orig_layout.bin (3 reads per unit) [fresh] median (min-max) GB/s
| unit \ in-flight | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 expert(s) | 5.92 (5.91-5.93) | 6.18 (6.18-6.19) | 6.15 (6.07-6.16) | 6.15 (6.14-6.16) | 6.14 (6.13-6.15) |
| 2 expert(s) | 6.47 (6.47-6.49) | 6.45 (6.43-6.46) | 6.45 (6.35-6.45) | 6.44 (6.43-6.46) | 6.44 (6.44-6.46) |
| 4 expert(s) | 6.66 (6.65-6.67) | 6.64 (6.64-6.66) | 6.66 (6.65-6.67) | 6.64 (6.64-6.66) | 6.65 (6.64-6.65) |
| 8 expert(s) | 6.75 (6.68-6.76) | 6.76 (6.75-6.77) | 6.75 (6.70-6.77) | 6.73 (6.73-6.75) | 6.23 (6.20-6.24) |

contaminated rows (resident>1%): 0

Reading the sweep:
- Best repacked config: aged 5.68 GB/s (4 experts, 2 in flight), plateau 5.5-5.7 for >= 2 experts/unit and >= 2 in flight; fresh 6.77. 1-expert reads need >= 2 in flight (aged 5.40; fresh 6.58); at 1 in flight only 3.10 (aged) / 3.46 (fresh).
- 1-expert reads alone reach >= 4.5 GB/s: YES for repacked at in-flight >= 2 (5.3-5.4 aged, 6.6 fresh); NO at in-flight 1 (3.1 / 3.5).
- orig_layout, one expert = 3 separate reads (524-921 KB each): 4.36 at 1 unit in flight (3 reads), 4.5-4.6 at >= 2 units. i.e. just at the 4.5 gate aged (4.52-4.60), well above fresh (5.9-6.2). Best aged 5.45 GB/s (8 experts per tensor-block read). Fresh best 6.76.
- repacked vs orig for single-expert units, aged, >= 2 in flight: 5.4 vs 4.6 = 1.17x. At in-flight 1: orig is better (4.36 vs 3.10) because it already issues 3 concurrent reads. Larger units (>= 4 experts) make the two layouts equal within 5-8%: layout matters only for small units.
- Aged-vs-fresh: raw throughput drops 6.6-6.8 -> 5.4-5.7 (-18%). Same drop as Phase 0 (6.5-6.8 -> 5.2-5.6).
- Outliers (min column dips e.g. 2.29, 3.26, 3.18): single-rep dips, unexplained, medians unaffected.

## 2. Trace replay (28 600 recorded layer-sets filtered to the 12 layers = 7386 sets, 40 178 expert misses (5.44 avg), 79.56 GB requested per arm)
Command: `small-repack/round.sh <tag>` (one interleaved round of the six arms; each `repack_test replay <file> <A|B> <table> sets.txt 0,4,..,44 <window> <label> small-repack.csv` under `lockf`). Fresh round started 3 min after the first write finished; aged rounds 1-3 started at 15:21 (21 min after write) and ran 3.5 min each. Raw per-run rows: `small-repack.csv`; stderr `small-repack/replay.log`.
| arm | fresh (1 round) GB/s | aged median GB/s | aged min..max | aged n |
|---|---|---|---|---|
| A_today_frag |  3.124 | 3.091 | 3.074..3.116 | 3 |
| A_today_clean |  4.440 | 4.360 | 4.351..4.392 | 3 |
| B_clean |  4.422 | 4.371 | 4.357..4.422 | 3 |
| A_pipe2_clean |  5.008 | 4.927 | 4.889..5.000 | 3 |
| B_pipe2_clean |  4.866 | 4.796 | 4.582..4.855 | 3 |
| B_pipe4_clean |  5.087 | 5.028 | 4.941..5.082 | 3 |

(`window` = layer-sets in flight: today = 1 (barrier per layer), pipe2 = 2, pipe4 = 4. A = 3 reads per expert, B = 1 read per expert, 32 worker threads.
A_today_frag is the original shard on the same 12 layers; aged column for it is just the 3 repeats.)

Ratios (aged medians): A_today_clean / A_today_frag = 4.36 / 3.09 = **1.41x** (defragmentation alone). B_clean / A_clean = 4.37 / 4.36 = **1.00x**. B_pipe2 / A_pipe2 = 4.80 / 4.93 = 0.97x. B_pipe4 / A_pipe2 = 1.02x.
Fresh vs aged on the replay: 4.44 vs 4.36 (A_today_clean), 5.09 vs 5.03 (B_pipe4): the replay shows almost no fresh-write inflation (pattern is latency/barrier-bound at ~5.4-expert layer-sets), unlike the raw sweep (-18%).
The replay A_today_frag (3.09-3.12) matches Haiku's full-shard A_today (3.00) within 4%, so the subset is representative.

## 3. Random 2 MB / 8 MB test, aged (8 threads, 4 GiB, `small-repack-rand.csv`)
| file | 2 MiB | 8 MiB |
|---|---|---|
| repacked.bin | 5.40 | 5.77 |
| orig_layout.bin | 5.41 | 5.67 |
Phase 0 fresh-copy figure, aged: 2 MB x64 5.12-5.19, 8M x4 5.85-5.93: consistent (the 8 threads here are near its QD-4..8 plateau).

## Harness finding (cost an hour; negative result recorded)
`F_NOCACHE` with reads that are NOT 16 KiB-aligned on both ends left 25-75% of the file resident in the page cache for the orig-layout multi-expert reads (k >= 2: 25% / k = 4: 56% / k = 8: 72% resident after a 3 s run) and inflated throughput to 5.8 / 8.2 / 11.5 GB/s (physically impossible; `small-repack-sweep_UNALIGNED_CONTAMINATED.csv`, kept as the evidence). The repacked file (16 KiB-aligned starts) and k = 1 reads did not show it. The rerun reads the aligned superset (round down start, round up end; at most +16 KiB each end) and counts only requested bytes; resident-after = 0.00% in all 240 sweep rows. The trace replays (unaligned A reads, 1 expert) were checked with mincore after every arm and were 0.00% resident, so they are unaffected. **Implication for Splash: when reading unaligned multi-expert ranges with F_NOCACHE, align the read to 16 KiB or the OS page cache will absorb and distort the reads (and cost memory).**

## Verdict
(i) **Free win from defragmentation alone**: A_today_clean = 4.36 GB/s aged (4.44 fresh), +41% over the same pattern on the fragmented shard (3.09). It does NOT reach 4.5 by itself (closest 4.44 fresh; 4.35-4.39 aged). With 2 layer-sets in flight, A_pipe2_clean = 4.93 aged / 5.01 fresh: reaches it.
(ii) **Repacked** B_clean = 4.37 aged: below 4.5; B_pipe2 = 4.80 aged and B_pipe4 = 5.03 aged reach it. **B >= 1.3x A on the clean file: NO** (1.00x same-window; 0.97x at pipe2; 1.02x pipe4 vs pipe2). The repacked layout helps only the raw 1-expert-read sweep (1.17x aged at >= 2 in flight), and loses at 1 in flight. Pipelining (>= 2 layer-sets in flight, equivalent to >= 3-6 reads outstanding at all times) matters more than the layout: +13% (A) / +10% (B) for pipe2.
(iii) **Best realistic**: ~5.0 GB/s aged (B_pipe4 5.03; A_pipe2 4.93; 5.09 fresh); 5.4-5.7 is the raw-sweep ceiling that the trace cannot reach because layer-sets are small (5.4 experts, ~11 MB). Implied I/O-only token ceiling (tok/s = GB/s / MB-per-token): at 240 MB/token: 5.0 GB/s -> 20.9 tok/s (4.4 -> 18.3; today's 3.0-3.1 fragmented -> 12.7); at 120 MB/token (Phase 2 hit rate): 5.0 -> 41.8 tok/s (4.4 -> 36.7; 3.1 -> 25.8). So 42-47 tok/s needs both the halved miss volume AND ~5.0-5.5 GB/s; 4.4 (defrag only, no pipelining) tops at ~37. The repack step itself buys <= 0-17% depending on how the engine issues reads; defrag + 2-4 layer-sets in flight buys 3.1 -> 5.0 (+60%).

## Commands (all disk commands under `/usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock`)
```
clang -O2 -Wall -o repack_test spec/splash-ssd-read-ceiling/bench/repack_test.c -lpthread
repack_test build  $S1 ~/.kaplumba/scratch-repack-test 0,4,8,12,16,20,24,28,32,36,40,44
repack_test verify $S1 ~/.kaplumba/scratch-repack-test 0,4,...,44
repack_test frag   ~/.kaplumba/scratch-repack-test/repacked.bin
evidence/small-repack/round.sh fresh|aged1|aged2|aged3      # replay arms
evidence/small-repack/sweep.sh fresh|aged                   # raw sweep
repack_test rand   <file> 2097152|8388608 8 4294967296 <label> small-repack-rand.csv
```
$S1 = /private/tmp/kaplumba-splash-ggufs/iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf; sets = the Haiku trace `read-ab/sets.txt` (28 600 lines `cycle layer e1 e2 ...`, 162 285 misses).
Caveats: one 12-layer subset (layers spread, not all 48); trace is from live decode of one prompt set; fresh numbers were taken 0-6 min after the write (replay fresh round: 3-6 min after); the "aged" sweep started 32 min after the first write. The drive's wear/free-space state is unchanged. Free disk before/after the experiment: 91 GiB -> 68 GiB while the files existed.
