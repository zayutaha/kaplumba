# L32 / physicist — SSD parallelism model: why ~4.4 GB/s when the ceiling is ~6.7

## Bound derivation (from FACTS numbers only; all ratios DERIVED)

Calibrated model (FACTS.md:131, calibration.txt:3,8,11,53):
`wall_cycle = G + B(1−f)/R`, `tok/s = 1000·τ/wall_cycle`,
G = 32.73 ms/cycle, B = 971.3 MB/cycle, f = 0.301, τ = 2.055, R = 4.84 GB/s.

Physical SSD bytes/cycle = B(1−f) = 971.3 × 0.699 = **678.9 MB/cycle** (DERIVED).

| R (GB/s) | SSD ms/cycle | wall ms/cycle | tok/s | source |
|---|---|---|---|---|
| 4.84 (effective, today) | 140.3 | 173.0 | 11.9 (actual 12.19) | calibration.txt:8,21 |
| 6.69 (rand2m ceiling) | 101.5 | 134.2 | **15.31** | calibration.txt:56, FACTS.md:86,141 |
| ∞ (rate-only asymptote) | 0 | 32.73 | 62.8 | DERIVED |
| **13.2 needed for 24.4** | 51.5 | 84.2 | 24.4 | DERIVED: R = 678.9/(2055/24.4 − 32.73) |

**Hard bound:** the rate lever alone tops out at **15.3 tok/s (+25.7% over 12.19)** — it is 9.1 tok/s short of 24.4. Reaching 24.4 by rate alone needs ~13.2 GB/s, ~2× the 6.69 hardware ceiling; no new hardware is allowed. Even rate + full overlap (h=1, R=6.69) = 20.3 tok/s (FACTS.md:142), still short. So L32 **cannot be the path to 2x**; it can at best be a +25% stackable.

## Why the average is ~4.4 while a bench shows ~6.7 (decomposition)

1. **The two numbers are not the same kind of rate.** "6.7" is a fresh-disk rand2m microbench: 6.47 (8 thr) / 6.70 (16 thr) / 6.69 GB/s, measured with **39 GiB free** (FACTS.md:86; 72 impl:109-113). "4.4" is the *pre-flag* logical/effective rate (70 spec:10, 70 impl:5; sweep ~4.0-4.25, w0-F4-b:5-10). The shipped 12.19 config's logical rate is 5.77 GB/s *including* page-cache-served bytes (FACTS.md:16); physical SSD bytes = 472.6 × 0.699 = 330.4 MB/token → **~4.0-4.3 GB/s over wall** (DERIVED; matches 4.26 in waits, ssd-fill-gaps:47). Do not mix the regimes — calibration.txt:40 makes the same point.

2. **Inside the only windows reads are wanted, the device is already saturated.** Demand `finish()` wait = 33 ms/cycle; device idle there 0.3%; throughput 4.26 GB/s = "at ceiling"; depth ≥4 for 94% of waits (ssd-fill-gaps:18,21-22,47). So thread-level parallelism is not the limiter: 8 shipped readers (splash-chat:31) already saturate, and doubling threads buys only 6.47→6.70 (+3.6%, FACTS.md:86).

3. **The 22% idle is not a rate deficit.** Device idle ~24 ms/cycle is during GPU compute between layers, when no read is wanted and next-layer reads are already done (ssd-fill-gaps:23-25,48). Filling it is the overlap lens (h), not parallelism — and more prefetch only adds waste: PREFETCH_LIMIT 14 = +2.0% (inside spread), AHEAD_READERS=8 = −4.6%, spec-depth cap = +0.3/+0.5% (killed), ssd-fill-gaps:35-36; 72 T7:31-33.

4. **The residual 4.26→6.69 gap is disk state / layout, not concurrency** — 72 impl:112 calls the ceiling "layout/free-space dependent"; ssdsweep measured ~4.8 max with disk 95% full (SESSION:21-22,25).

## Realisable part

For rate/parallelism specifically: **≈0 new tok/s**. Reader-count sweeps are flat (70 impl:6), spec-depth/AHEAD/PREFETCH variants are killed (above), and defrag / fresh contiguous shard is marked DONE-already-shipped (w0-F8e:43) via the packed-expert file (splash-chat:29). The hardware ceiling is a fixed property of this box. The only untested residual is whether the *shipped* packed file currently runs in the fresh (6.69) or fragmented (4.26) layout state — bounded to 15.3 tok/s either way.

---

### IDEA Restore fresh-layout SSD rate for the shipped packed expert file (bounded, not a 2x path)
- lens / stance: L32 / physicist — close the measured 4.26 → 6.69 GB/s layout gap.
- mechanism: No engine change. Establish which state the shipped `SPLASH_EXPERT_PACKED` file is in (`~/.kaplumba/bin/splash-chat:29`) by re-running the 72 T05 rand2m F_NOCACHE ssdbench (8 thr, 2.2 MB QD4) on that exact file; if it reads ~4.2-4.8 rather than ~6.69, rewrite it contiguously on the fresh free-space state (72 T05 had 39 GiB free) and re-measure. Feed the resulting R into the calibrated model (calibration.txt:3).
- exact because: bit-identical file contents — layout/contiguity changes only physical placement, not bytes read; the engine reads by pread offsets. Greedy tokens and the sampling distribution are unchanged. (Defrag was previously byte-identical, w0-F8e:43.)
- memory delta: 0 MB (no structure, cache or buffer changes; all steady-state bytes unchanged).
- gain arithmetic: physical bytes/cycle 678.9 MB (DERIVED); R 4.84→6.69 → SSD time 140.3→101.5 ms/cycle (DERIVED) → 11.9→15.31 tok/s (calibration.txt:21,56). **DERIVED: +3.1 tok/s (+25.7%), hard-capped at 15.3, i.e. 9.1 tok/s short of 24.4.** This is an upper bound, not a forecast — the device is already at ceiling inside waits (ssd-fill-gaps:47).
- dead-list check: closest dead = "defrag / fresh contiguous shard — DONE (already shipped), +22.8% byte-identical" (w0-F8e:43) and "reader count flat" (70 impl:6). Changed condition with numbers: 72 T05 measured 6.69 GB/s with 39 GiB free while ssdsweep/fill-gaps measured 4.26-4.8 GB/s at ~95% full (72 impl:112; SESSION:21-22,25) — the ceiling is layout-dependent, so the earlier defrag result may not apply to the current file/disk state. This must be verified before spending anything on it.
- cheapest offline test: no model, no GPU. (a) rand2m F_NOCACHE ssdbench, 8 thr + 2.2 MB QD4, on the shipped packed file; accept only if median < 6.0 GB/s. (b) Push that R through `model/speed_model.py` and record the tok/s ceiling. (c) Sabotage: set R to 1 GB/s, confirm the predicted tok/s collapses by >50%; revert. If the file already reads ≥6.0, KILL immediately (rate gap already closed; nothing left in this lens).
- confidence: **low** — device already saturated in its active windows, defrag marked shipped, and even a clean positive result tops out at 15.3 < 24.4. Useful only as a sanity check that no free +25% is being left on the table.

## Notes for the coordinator
- I propose **no other ideas in this lens** on purpose: parallelism, reader count, spec-depth, AHEAD/PREFETCH limits and layout have all been swept or killed (FACTS.md:114-122; ssd-fill-gaps:35-36; 72 T5/T7). A physicist reading FACTS must conclude L32's ceiling is 15.3 tok/s, so it belongs in the stack only as a cheap sanity check, never as a 2x driver.
- The one mistake to avoid: quoting the 6.69 rand2m figure as if it were today's achieved decode rate. It is a fresh-disk microbench, 1.6× the current physical rate, and 24.4 would need ~3× today's physical rate.
