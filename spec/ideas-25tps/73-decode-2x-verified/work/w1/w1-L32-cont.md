# L32 / contrarian — attack the frame before booking any SSD-parallelism gain

Read-only. No model, no build, no files except this report. All arithmetic below was run in the
harness JS runtime on FACTS/model numbers only (output shown inline); nothing was measured live.

## Frame attack 0 — there is no single "4.4 vs 6.7" gap

The lens title is built on a stale number. Five different rates are in play, spanning 1.66x:

| rate | what it actually is | source |
|---|---|---|
| 4.4 GB/s | pre-flag 4950M sweep point at 452 MB/token | `w0-F7-b.md:22`, `70/spec.md:10`; `w0-F1-b.md:30` says it is pre-flag |
| 5.77 GB/s | shipped *logical* rate: 650.76 GB / 112.7 s, includes page-cache-served bytes | `FACTS.md:16` |
| 4.84 GB/s | frame `R` = 1/0.20683 ms/MB, a **fitted marginal price from flags-OFF arms (f=0)**, not a device rate | `FACTS.md:20-21`; `model/calibration.txt:8,15-20` |
| ~4.04 GB/s | physical SSD bytes over wall: 650.76 GB ×(1−0.301) / 112.7 s | DERIVED from `FACTS.md:13,16` |
| 6.69 GB/s | fresh-disk rand2m microbench (39 GiB free), 2 MB-class reads | `FACTS.md:86`; `72/tasks.md:23-25` |

Consequence: "fix parallelism to reach 6.7" has no fixed baseline. If the target is the physical
decode rate (4.04), the gap is 1.66x; if it is the logical rate (5.77), the gap is 1.16x; if it is
the frame's R (4.84), it is 1.38x. SSD busy % at 10.7 GB is **NOT MEASURED** (`FACTS.md:148`), so
there is currently no observation that can arbitrate. Any tok/s forecast built on "closing the
gap" is therefore unfalsifiable until that census exists. (L32-arch IDEA 3 already claims the
census; I do not duplicate it.)

## Frame attack 1 — the 24.4 cycle budget is already blown by SSD time at the hardware ceiling

From `FACTS.md:12,15,86,131`: τ=2.055, x=472.6 MB/token, B=971.2 MB/cycle, f=0.301, G=32.73 ms.
Physical bytes/cycle = 971.2×0.699 = **678.9 MB/cycle** (DERIVED). 24.4 tok/s ⇒ 40.98 ms/token ⇒
**84.22 ms/cycle** (DERIVED). JS output:

```
B MB/cycle 971.2  physical SSD MB/cycle 678.9
24.4 => ms/token 40.98  ms/cycle budget 84.22
R=4.84: SSD ms/cycle=140.3 EXCEEDS budget
R=5.77: SSD ms/cycle=117.7 EXCEEDS budget
R=6.69: SSD ms/cycle=101.5 EXCEEDS budget
R=13.2: SSD ms/cycle=51.4  within budget
R needed (R-only): 13.18 GB/s
B max @R6.69 h=1: 806.1 MB/cycle -> x<= 392.2 MB/token
h=1,R=6.69 -> 20.25 tok/s
```

At the **physical ceiling** the SSD term alone (101.5 ms) exceeds the whole 84.22 ms budget,
before any GPU/host work. R-only to 24.4 needs 13.18 GB/s ≈ 1.97x the ceiling — new hardware,
forbidden. This is the FACTS number that makes L32 impossible: `FACTS.md:15` (971 MB/cycle) ×
`FACTS.md:86` (6.69 ceiling).

## Frame attack 2 — the "h" lever is mislabeled and cannot hide the SSD term

`model/frame.py:15`: `wall=(1−h)G + max(hG, io)`. At BASE io=140.3 ms ≫ G=32.73 ms, so h=1 gives
`max(32.73,140.3)=140.3` → 14.65 tok/s (`FACTS.md:138`): it merely stops paying G *on top of* io.
At R=6.69, io=101.5 ms is still 3.1x G → 20.25 tok/s (`FACTS.md:142` recomputed with the byte cut
removed). So FACTS' headline "keep the SSD 100% busy at full rate during the fixed work (h, R)"
(`FACTS.md:146-147`) is backwards: the SSD is already the bottleneck; 33 ms of fixed work cannot
hide a 101–140 ms read term. h is worth at most its G term (+2.5 tok/s, `FACTS.md:138`), not a
multiplier.

---

### IDEA 1 — Book h and R as bounded stackables; forbid a GO case that relies on either as the driver
- lens / stance: L32 / contrarian — booking rule for R6/R7.
- mechanism: In `PLAN-2X.md`, cap L32's credited contribution at **+3.1 tok/s from R=6.69** and
  **+2.5 tok/s from h=1**, never their sum as a 2x enabler; require that any stage claiming R or h
  also show the required x≤392 MB/token cut from another lens. No engine change.
- exact because: planning rule only; nothing reads, routes, computes or samples differently.
- memory delta: 0 MB.
- gain arithmetic: `R=4.84→6.69` on B_phys=678.9 MB/cycle: 32.73+140.3=173.0 → 32.73+101.5=
  134.2 ms/cycle → 1000·2.055/134.2=**15.32 tok/s (+3.13)** (`model/calibration.txt:56`;
  `FACTS.md:139`). h=1 alone: **14.65 (+2.46)** (`FACTS.md:138`). Both: **20.25 (+8.06)**, still
  **4.15 short** of 24.4. All DERIVED.
- dead-list check: D19 KILL (6.69 ceiling < 6.875 gate, `w0-F8d-a.md:23`); reader-count, merge,
  QoS/RDAHEAD all KILL (`w0-F8e-c.md:77,102-104,112-114`; `w0-F4-c.md:18`). Changed condition:
  none — this *uses* those kills to cap the credit; it is not a re-proposal.
- cheapest offline test: `python3 model/frame.py` (already present); sabotage by setting R=∞ and
  confirming the bound disappears, proving the cap is R-driven. No model load.
- confidence: **high** — pure arithmetic on coordinator-adopted constants.

### IDEA 2 — Strike the unbanked −12.4% unused-prefetch byte lever from the 23.1 stacked forecast
- lens / stance: L32 / contrarian — attack `FACTS.md:141-142`.
- mechanism: Coordinator rule: treat "−12.4% bytes (unused prefetch) → 13.2 tok/s" and the triple
  "h=1 + 6.69 −12.4% → 23.1" (`FACTS.md:141-142`) as **unbanked what-ifs**, not evidence. Live A/Bs
  that cut prefetch bytes did not help: spec 38 logistic scorer MB/token 212.8→208.0 (−2.3%) but
  tok/s 16.04→15.53 (−3.2%) (`w0-F8a-a.md:99`); 72 D30 reads −10% / hit +5 pp but tok/s
  9.095 vs 9.055 flat (`FACTS.md:26`, `72/tasks.md:30-33`). Also GUESS: unused prefetch may be
  disproportionately page-cache-served (it re-reads hot experts), in which case cutting it does
  not reduce the physical bytes the frame charges at all — neither the traces nor `FACTS.md:148`
  say. No engine change.
- exact because: rule about what may be counted in a forecast; no code path touched.
- memory delta: 0 MB.
- gain arithmetic: removing the lever changes the stacked ceiling from 23.1 to **20.25 tok/s**
  (JS: `1000·2.055/max(32.7255, 678.9/6.69)=20.25`; `model/frame.py:37-40`), **4.15 short** of
  24.4. The 2.85 tok/s difference (23.1−20.25) is the amount currently resting on a falsified or
  untested byte cut. DERIVED, with the prefetch nulls MEASURED.
- dead-list check: prefetch/prediction family 05,09,11,14,36,38,39,46,D30 all KILL (`FACTS.md:114`,
  `w0-F8a-b.md:63-65`, `w0-F8a-a.md:99`); D30's only caveat is its missing READ_CACHE (`FACTS.md:26`),
  which makes the byte cut *untested* in the shipped config, not proven. Changed condition: none —
  this cites the kills as the reason to strike, not to revive.
- cheapest offline test: run `model/frame.py` twice, with x=472.6 and x=414.0, h=1, R=6.69; record
  20.25 vs 23.06 and mark the 2.8 tok/s delta as GUESS. Sabotage by setting x=414 as hard-coded
  BASE and confirm the forecast now over-predicts the measured 12.19 BASE. No model load.
- confidence: **med-high** — the arithmetic is exact; the claim is about evidential status, and the
  only counter is that D30 ran without READ_CACHE.

## No mechanism idea from this lens (deliberate)
Every parallelism knob is dead: 16/12 readers noise at 10.7 GB (`w0-F8c-b.md:28`), 32→64 plateaus
at 3.35 GB/s (`w0-F8e-c.md:77`), AHEAD=8 −4.6% (`w0-F8e-c.md:114`), early submit −0.5%
(`w0-F8a-a.md:102`). The engine comment that motivates "add threads" is an **M5 Pro** measurement
(`wt-59-t4i/runtime/model/SsdReaders.hpp:52-55`: 460 KiB at 8.1 GB/s/4 thr, 12.5/16 thr) — a
different chip; on this M4 Pro the sweeps are flat. Request size is not limiting either (704 KB
QD4 4.49 vs 2000 KB QD4 4.73 GB/s, `w0-F7-c.md:31`) and PACKED_MERGE was slower at 10.7 GB
(`w0-F4-c.md:18`). I therefore propose **zero new SSD-parallelism mechanisms**; the correct output
of L32 is a cap on what other lenses may credit to it.
