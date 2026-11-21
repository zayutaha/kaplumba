# P1b — full-span locality test on the ORIGINAL experts.bin (hy4 helper p1b-a)

## Bottom line

**p1-a's 2.13× locality gain does NOT survive on the real 51 GB file.** With F_NOCACHE,
disjoint non-resident regions across all 48 blocks, the whole file at 0% mincore residency,
and 16.6 GB actually read (each byte once), the whole set of arms clusters at **4.2–4.8 GB/s**:

- FAR (today's true gate/up/down offsets) K=7 median ≈ **4.48 GB/s**
- NEAR (3 adjacent reads at gate offset) K=7 median ≈ **4.78 GB/s**
- **NEAR/FAR ≈ 1.07** (not 2.13). SABOTAGE ≈ FAR (ratio 1.006–1.039), so the test harness
  is valid. The p1-a 12.7 GB/s was a small-test-file cache artifact; locality buys at most
  ~7% on the production file.
- The prescribed DERIVED cycle effect is **~1.06× → ~12.9 tok/s**, i.e. nowhere near 24.4.
- Verdict per the assignment's rule: **NOT PROVEN**. NEAR-1 is systematically VOID (large
  merged reads populate the page cache even with F_NOCACHE); it cannot be made non-VOID by
  rerunning. The core FAR-vs-NEAR comparison is intact and its answer is negative.

```
p1-a small test files (6.36 GB):   FAR ~6.0     NEAR ~12.7 GB/s   2.13x  -> cache artifact
P1b real 51 GB file, 0% resident:  FAR ~4.48    NEAR ~4.78 GB/s   1.07x  -> the real effect
```

## Step 1 — residency map and candidate set (MEASURED)

`step1_residency.py`, `step1_residency.out`, reproduced inside `p1b_bench.py`:

- `experts.bin` = 51,153,717,248 B = **51.154 GB**, 3,122,176 pages of 16 KiB.
- mincore over the whole mmap (read-only, pages untouched): **0 resident pages = 0.00%**
  (0.000 GB). Sanity check `mincore_sanity.py` confirms the mincore setup detects residency
  (a touched scratch page reports resident), so 0% is real, not a broken probe.
- decode single-expert read_starts = **541,204**; grouped into 3-projection visits = **178,558**
  (sticky decode phase, 5 ms grouping, 3 distinct projections, expert_count=1).
- Every one of the 178,558 visits has its 3 true projection ranges AND its near span
  `[gate, gate+sg+su+sd)` non-resident → **candidate set = 178,558 visits**,
  372.185 GB of projection bytes available. No shortage of fresh visits.

## Budget conflict — explicitly resolved

The assignment states three constraints that cannot all hold:
`>=8 GB per arm` × 14 disjoint arms = **112 GB**, which exceeds both the **51.15 GB file**
(and the rule "disjoint / no byte read twice") and the **40 GB total-read cap**. Only the
shared-budget reading is self-consistent. I therefore scaled arms to fit:

- main arms (12) = 623 visits each ≈ 1.28 GB; span arms (2, only 6 blocks) = 287 visits
  each ≈ 0.59 GB; **planned 16.78 GB, actually read 16.58 GB — under the 40 GB cap**.
- Validity is preserved: every byte is read **exactly once** across all 14 arms (page-granular
  global disjoint bitmap), every region is **non-resident at read time** (mincore 0% before
  every arm), and **F_NOCACHE is set on every read fd**. Neither the OS page cache nor the
  drive read cache can serve a repeat read — the exact doubt this test was built to remove.
- Disjoint arms that need a contiguous 2.1 MB gate span (NEAR/NEAR1) are assigned **before**
  FAR arms (single scattered slots), otherwise the last NEAR arm ran out of contiguous space.

## Step 2 — arms, closed-loop replay (MEASURED)

8-thread worker pool (`max(8,K)` for K=12, as in p1-a), bounded in-flight K, F_NOCACHE
`os.pread`, disjoint visits, trace-order preserved within each arm. Full logs:
`p1b_bench.out` (run 2), `p1b_bench_run2.out` (run 3); run 1 output in the session log.
"resid" = % resident over the arm's touched pages, before → after.

| arm | K | GB read | GB/s (busy) | p50 / p90 ms | resid before→after |
|---|---|---|---|---|---|
| FAR_p1 | 7 | 1.292 | 4.407 | 1.081 / 1.294 | 0.00 → 0.00 |
| NEAR_p1 | 7 | 1.298 | 4.760 | 1.029 / 1.173 | 0.00 → 0.00 |
| FAR_p2 | 7 | 1.278 | 4.489 | 1.067 / 1.225 | 0.00 → 0.00 |
| NEAR_p2 | 7 | 1.295 | 4.782 | 1.020 / 1.161 | 0.00 → 0.00 |
| FAR_p3 | 7 | 1.279 | 4.498 | 1.056 / 1.231 | 0.00 → 0.00 |
| NEAR_p3 | 7 | 1.288 | 4.799 | 1.010 / 1.160 | 0.00 → 0.00 |
| NEAR1 | 7 | 1.284 | 4.730 | 3.056 / 3.400 | 0.00 → **49.14 VOID** |
| SABOTAGE | 7 | 1.282 | 4.517 | 1.075 / 1.230 | 0.00 → 0.00 |
| FAR_K4 | 4 | 1.291 | 4.485 | 0.604 / 0.725 | 0.00 → 0.00 |
| NEAR_K4 | 4 | 1.260 | 4.732 | 0.562 / 0.675 | 0.00 → 0.00 |
| FAR_K12 | 12 | 1.276 | 4.498 | 1.810 / 2.051 | 0.00 → 0.00 |
| NEAR_K12 | 12 | 1.274 | 4.787 | 1.706 / 1.889 | 0.00 → 0.00 |
| NEAR_span (6 blocks) | 7 | 0.590 | 4.731 | 1.028 / 1.142 | 0.00 → 0.00 |
| FAR_span (6 blocks) | 7 | 0.589 | 4.406 | 1.103 / 1.258 | 0.00 → 0.00 |

(table is run 3; runs 1–2 show the same pattern — all 3 logs in this job dir.)

### Medians and spreads (3 independent runs, 9 K=7 pairs each type)

| run | FAR med (spread) | NEAR med (spread) | FAR/NEAR | SAB/FAR | tok/s DERIVED |
|---|---|---|---|---|---|
| 1 | 4.476 (0.061) | 4.786 (0.041) | 0.935 | 1.008 | 12.93 |
| 2 | 4.347 (0.257) | 4.729 (0.062) | 0.919 | 1.039 | 13.11 |
| 3 | 4.489 (0.090) | 4.782 (0.039) | 0.939 | 1.006 | 12.88 |
| **combined** | **≈4.48** | **≈4.78** | **≈0.936** | **≈1.01** | **≈12.9** |

- **FAR vs NEAR ratio at K=7 (all 9 pairs): FAR/NEAR ≈ 0.936, i.e. NEAR/FAR ≈ 1.068.**
- NEAR exceeds FAR by ~0.30 GB/s, larger than the per-run spread, so the ~7% is a real but
  small effect. SABOTAGE sits at FAR (1.006–1.039), so the harness is not broken.
- K=4: NEAR/FAR = 1.06; K=12: 1.06. Span check (6 blocks, run 3): 4.731/4.406 = 1.074 —
  the **same small ratio** as the full 48-block file, so p1-a's small span does not explain
  its 12.7 either; that was the separate cache files, not the block count.

## NEAR-1 VOID — diagnosed (MEASURED)

`diag_near1.py` / `diag_near1.out`: one **2.1 MB** F_NOCACHE `pread` on a fresh region takes
its own pages to **52.6% resident** (normal-fd and F_NOCACHE-fd mincore agree: 52.6% / 52.6%),
while three **0.7 MB** F_NOCACHE preads on another fresh region leave it at **0.0%**.
So macOS does not fully honour F_NOCACHE for the larger single read; the pages are genuinely
faulted into the page cache. The VOID is systematic, not transient — a rerun on fresh visits
is impossible once the gate-region pool is consumed and would reproduce the same residency.
The NEAR1 *rate* (4.73 GB/s) is still informative (its reads were cold at start), but by the
assignment's rule it is VOID and no `PROVEN` verdict can be issued.

## Step 4 — DERIVED cycle effect (DERIVED, not MEASURED)

FACTS §P0 (`FACTS.md:160-162`): 742 MB physical/cycle, **175 ms busy** at 4.25 GB/s,
**25 ms idle**. Per the assignment, scale the *live* busy time by the measured rate ratio
FAR/NEAR (this is p1-a's method: `busy_new/busy_old = rate_old/rate_new = FAR/NEAR`);
do **not** use absolute replay rates for the live number.

```
FAR/NEAR = 0.936        (NEAR/FAR gain = 1.068)
new busy = 175 * 0.936        = 163.8 ms
new cycle = 163.8 + 25       = 188.8 ms   (was 200 ms)
speedup = 200 / 188.8         = 1.059x
tok/s   = 12.19 * 1.059       = 12.91
```

Even taking the most favourable single-run ratio (0.919) gives 13.11 tok/s. **No path here
approaches 24.4 tok/s.** (The 742 MB/cycle and 25 ms idle are unchanged; only SSD busy time
scales, as instructed.)

## Verdict

**NOT PROVEN.** Conditions checked against the assignment's rule:

- SABOTAGE ≈ FAR within 10%: **PASS** (1.006–1.039).
- NEAR > FAR by more than spread: **PASS** (~0.30 GB/s vs ≤0.09 GB/s spread in stable runs).
- No VOID arms remain: **FAIL** — NEAR1 is systematically VOID (49% residency after large
  merged reads), and cannot be rerun cleanly.

Even if NEAR1 were not VOID, the ratio to book would be **NEAR/FAR ≈ 1.07**, giving
**~12.9 tok/s** — i.e. the expert-major/adjacency layout idea should be killed as a 2×
lever. Its p1-a "2.13× / 1.79× cycle / 21.8 tok/s" claim was a cache artifact of the small
test files and does not transfer to the production 51 GB file.

## Labels and sources

- MEASURED (live F_NOCACHE preads / mincore on the real file): all rates, GB, latencies,
  residency percentages, file size, visit counts — `p1b_bench.out`, `p1b_bench_run2.out`,
  `step1_residency.out`, `diag_near1.out`; scripts `p1b_bench.py`, `step1_residency.py`,
  `mincore_sanity.py`, `diag_near1.py` (all in this job dir).
- DERIVED: FAR/NEAR ratio, 742/rate cycle arithmetic, tok/s forecast — from the above plus
  `FACTS.md:160-162`.
- No GUESS figures used. No data files written outside this job dir; scripts and `.out`
  logs only. Model/engine never loaded, GPU never used, no builds.
