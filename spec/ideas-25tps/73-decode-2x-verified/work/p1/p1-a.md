# P1 — offline proof: does an expert-major file layout raise the live SSD read rate?

## Bottom line
**The claim as stated is NOT verified.** The mandatory sabotage fails: on the expert-major file B,
reading each expert as **3 separate projection reads** is as fast as reading it as one ~2.1 MB read
(12.7 vs 12.7 GB/s), and far above the tensor-major control A' (~6.0–6.3 GB/s). The rate gain is
therefore **not caused by "one bigger read"**. A control rebuild proves it is also not "fresh file".
The only mechanism that survives is **spatial locality**: keeping an expert's 3 projections adjacent
makes reads fast even when they are issued separately. Caveats (below) — 12.7 GB/s exceeds the
measured 6.69 GB/s SSD ceiling and the test files showed volatile cache residency — mean even that
effect is not a validated forecast of live tok/s. Do not book the DERIVED 1.7–1.8× as a verified gain.

## Step 1 — mapping (block, projection, expert) → (offset, size)
Sources: `bench/rebuild_packed_experts.py:44-53` (tensor-major build order), `gguf_expert_inventory.py`
(GGUF tensor order per block = `[down, gate, up]`), `GgufImage.cpp:156,157,175` (engine proj
`0=gate, 1=up, 2=down`), `ExpertStore.cpp:1761,1802,1820` (read lengths).
- Tensor index `t = 3*block + {gate:1, up:2, down:0}[proj]`; idx line `= t*512 + expert`.
  `experts.idx` has 73,728 lines (144 tensors × 512 experts). Provenance checked: idx line 512's
  `src=1376286720` equals `blk.0.ffn_gate_exps.weight` offset in the GGUF inventory.
- **Match rate 144/144 = 100.0%**: the modal single-expert `bytes` for every (block,proj) equals the
  idx page-rounded size `align16(size)` or that value + one 4 KiB…16 KiB page (page rounding of the
  GGUF-file read path, `ExpertStore.cpp:1820`). Per-read breakdown over 632,403 `read_start`s:
  `packed` (exact mapped page size) 462,335 = **73.1%**; `packed ±1 page` 169,687 = **26.8%**;
  multi-expert/other 381 = 0.06%. Structural invariants all pass (offsets page-aligned, per-tensor
  stride = `align16(size)`, last offset + raw size = 51,153,717,248 B = file size).
- **Sabotage (offset +1 page on one projection) → checker FAILS**: structural errors 3, stride
  `t67 e6: 655360 != 638976`, `t67 e7: 622592 != 638976`. Normal run CHECKER: PASS.
  Outputs: `check_mapping_normal.out`, `check_mapping_corrupt.out`.

## Step 2 — test files (cache dir `/Users/zayaantaha/Library/Caches/k73-p1/`)
Six blocks with the most decode reads (sticky `route_begin` phase; 121,827 decode reads across them):
**0, 1, 2, 22, 18, 38** (`analyze_decode.out`). Replay uses ALL of them, full 84.331 GB per arm.
- `k73-Aprime.bin` — tensor-major control, same layout/offsets as today's `experts.bin`, 6,358,564,864 B.
- `k73-B.bin` — expert-major, each expert's gate|up|down back-to-back, expert start 16 KiB-aligned,
  6,358,564,864 B (identical size: every projection slot is already page-multiple, **0% padding**).
- Built with F_NOCACHE on every read and write fd. `mincore` (ctypes) residency right after build:
  A' **0.0%**, B **0.0%**, and the six blocks' ranges in the original `experts.bin` **87.5%**
  (339,584 / 388,096 pages). **Per the assignment rule, the original's ranges are resident, so the
  replay uses only A' vs B** and does not assert a rate against the original file.

## Step 3 — closed-loop replay (8 threads, bounded in-flight K, F_NOCACHE preads)
Interleaved A' B A' B A' B at K=7, then extra K arms and the sabotage. Each arm reads exactly
**84,330,758,144 B (84.331 GB)**; B/A' = 1.000000, extra = **0.0000%**. Full log `replay_full.out`;
repeat after an equal-footing A' rebuild in `replay_control.out`.

| arm | K | reads | rate while busy GB/s | lat p50 / p90 ms |
|---|---|---|---|---|
| A'1 / A'2 / A'3 | 7 | 121,827 | 5.922 / 5.981 / 5.980 (**median 5.980**, spread 0.059) | 0.791 / 1.045 |
| B1 / B2 / B3 | 7 | 41,417 | 11.948 / 12.722 / 12.734 (**median 12.722**, spread 0.787) | 1.110 / 1.202 |
| B (K=4) | 4 | 41,417 | 12.884 | 0.619 / 0.670 |
| B (K=12) | 12 | 41,417 | 12.743 | 1.907 / 2.022 |
| A' (K=12) | 12 | 121,827 | 5.644 | 1.377 / 1.974 |
| **B-split (sabotage)** | 7 | 121,827 | **12.667** | 0.500 / 0.558 |

After A' was rewritten with B's identical 8-thread scattered write pattern (A' then *newer* than B):
A' median **6.265**, B median **12.653**, B-split **12.716** GB/s — gap unchanged. 5,045 of 41,010
expert visits (98.0%) merged gate|up|down into one read; the rest stayed separate.

## Step 4 — sabotage outcome: FAILS as written
- **B-split must be near A' (≈6 GB/s), not near B (≈12.7 GB/s). Measured 12.7 = B.** The gain is
  neither "bigger reads" nor "fresh file" (A' rewritten equally fresh/scattered still 6.27).
- Root cause isolated (`diagnose.out`, 12.5 GB per arm, both files 0% residency at start):

  | replay on | reads / expert | GB/s |
  |---|---|---|
  | A' tensor-major | 3 far-apart | 6.308 / 6.282 |
  | B expert-major | 1 contiguous 2.1 MB | 8.733 (cold) → 10.854 (warm) |
  | B expert-major | 3 **adjacent** 0.7 MB | **10.683** |
  | B expert-major | 3 **far-apart** (~2 GB apart) | 6.968 |

  Local reads are ~1.5–1.7× faster than far-apart reads **regardless of whether they are merged**;
  three adjacent reads even beat one merged read in the cold pass. The expert-major *layout* (adjacency)
  is what helps; the "one ~2.1 MB read" is not the mechanism.

## Step 5 — verdict and derived cycle effect (with the failure flag)
- Today's pattern A' **5.980 GB/s** (control rerun 6.265) vs expert-major B **12.722 GB/s** (12.653)
  at K=7 on identical bytes: **2.13× (1.99× on rerun)** — but this is a **layout/locality** effect,
  **not** the verified "bigger read" effect the sabotage was meant to confirm.
- DERIVED from FACTS §P0 (742 MB physical/cycle, 175 ms busy, 25 ms idle):
  `742/5.980 = 124.1 ms` → `742/12.722 = 58.3 ms`; cycle `149.1 → 83.3 ms` = **1.79×**;
  `12.19 → 21.8 tok/s` (control rerun: 1.72×, 20.9). Anchoring the ratio 2.13× to the *live* 175 ms
  busy gives 82 ms busy / 107 ms cycle = 1.87× → 22.8 tok/s. Using the *cold* B_one rate (8.733)
  gives only 1.30× → 15.8 tok/s. **None of these may be reported as a verified gain**: the mandatory
  sabotage failed.
- Caveats: (1) only 6 of 48 blocks; (2) no concurrent GPU load, so no bandwidth contention or the
  10.7 ms/cycle seam idle; (3) F_NOCACHE is not the shipped page-cache flags — B's `mincore` residency
  swung 0%→40%→0% across runs and 12.7 GB/s exceeds the 6.69 GB/s ceiling on the 51 GB file, so a
  cache/SLC-tier component is likely and the absolute rates are not transferable; (4) the 26.8% of live
  reads that take the GGUF-file path (+1 page) were normalized to the packed slot size here.

## Cleanup
All test files written only under `/Users/zayaantaha/Library/Caches/k73-p1/`. Max on-disk footprint
12.98 GB (<16 GB); cumulative bytes read from `experts.bin` ≈19.1 GB (<30 GB). Deleted at end:

```
=== BEFORE ===
 12G	/Users/zayaantaha/Library/Caches/k73-p1
=== AFTER ===
du: /Users/zayaantaha/Library/Caches/k73-p1: No such file or directory
directory gone
```

Scripts and raw `.out` logs retained in `work/p1/p1-a/` (no data files outside the job dir).

## Sources of numbers
All rates, byte counts, latencies and residency percentages are MEASURED (live F_NOCACHE pread runs
recorded in `replay_full.out`, `replay_control.out`, `diagnose.out`, `build_files.out`,
`check_mapping_*.out`). Token/s multipliers and cycle times are DERIVED from those plus
`FACTS.md:151-171`. 742 MB / 175 ms / 25 ms from `evidence/p0/split.txt` (`fast > 6 GB/s` block) and
`FACTS.md:160-162`. No GUESS figures used.
