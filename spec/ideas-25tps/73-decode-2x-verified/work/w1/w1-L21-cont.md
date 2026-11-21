# L21 — Router prediction with exact fallback (prefetch only) — stance: contrarian

## Verdict up front
**Zero ideas from this lens reach 24.4 tok/s. Deprioritize it to a ≤+1 tok/s stackable byte-saver at most.**
Every mechanism the lens can field is either (a) already measured flat/negative, or (b) structurally absent
from the calibrated speed model. The two idea records below are the only defensible residuals, and each is
capped well below target.

## Attack on the frame (the part everyone skipped)

**1. The calibrated model gives router prediction exactly ZERO leverage.**
R2's adopted equation is `wall_cycle = G + B·(1−f)/R` with `G = 32.73 ms, R = 4.84 GB/s, f = 0.301`,
overlap `o ≈ 0` (`FACTS.md:128-133`; `model/frame.py:4-7`). The only inputs are bytes/cycle `B`, page-cache
fraction `f`, SSD rate `R`, fixed time `G`, and `τ`. Prediction/prefetch raises *arena hit %* — which is
**not a term**. D30 is the empirical proof: hit +5 pt, reads −10%, yet tok/s 9.095 vs 9.055 (paired −0.11,
spread 0.80) and MB/token 450→452 (`72/tasks.md:30-33`; `work/w0/w0-F4-c.md:14`;
`work/w0/w0-F4-b.md:24-27`). The entire case for this lens therefore rests on the `frame.py` **extension**
(`h` = fixed time hidden under reads, and the unused-prefetch byte term), which is explicitly flagged
"NOT calibrated; overlap was measured as o≈0 today" (`model/frame.py:6-7`). Nobody has validated the one
term that would make this lens matter.

**2. The byte-reduction ceiling is +~1 tok/s, and a live predictor went the wrong way.**
Two independent models agree that deleting *all* 80.78 GB of unused prefetch (12.4% of reads,
`FACTS.md:13`) yields only: 13.21 tok/s (`frame.py` run, `model/frame.py:38`) and 13.04 tok/s
(`work/w0/w0-M1-c.md:103`). That is a hard upper bound (perfect prediction is impossible). A real
predictor did the opposite: cold-score-v1 slowed 9.8→9.4 tok/s and *grew* unused prefetch 1.89→3.73 GB
(24.34% recall / 64.60% precision) (`work/w0/w0-F8e-a.md:5`). Read-ahead-as-byte-reducer raised traffic
+10.1% with 90.4% of prefetched bytes unused even at 96.1% hit (`work/w0/w0-F8e-a.md:6`).

**3. Even maximal credit stops short.** `frame.py` run (`model/frame.py:36-41`, MEASURED by running the
script): h=1 → 14.65; SSD 6.69 → 15.31; h=1+6.69 → 20.25; −12.4% bytes → 13.21;
**h=1+6.69−12.4% → 23.12 < 24.4**. That combination already donates this lens credit for the SSD-rate
and perfect-overlap levers it does not control. The actual winning combo, Belady + h=1 + 6.69 = 37.71,
contains no prediction at all. So prediction is a passenger, never the driver.

**4. The dead stack is terminal.** 05 (agreement 79–88% < 85% gate), 09 (+20% bytes, no tok/s), 11
(precision 70–90%, ABAB null), 14 (hot pins −7.5 pt), 38 (precision .63→.73, tok/s flat), 36/39/46,
and the final 72 D30 live KILL (`FACTS.md:113-122`; `README.md:8-15`;
`work/w0/w0-F8a-c.md:9,13,15,18`; `work/w0/w0-F8b-a.md:29-30`; `work/w0/w0-F8c-a.md:7,10,11,31`).
Spec 67's verdict: "Prediction/prefetch is exhausted" (`67-decode-2x/spec.md:19`).

## The angle everyone missed
- The most-cited 10.7 GB prefetch null (D30) is arguably an **artifact of the test binary**: it ran on
  `wt-72-d30/build-d30/splash` at logical 4.15 GB/s — the flags-OFF regime — lacking READ_CACHE (`f=0`),
  vs shipped 5.77 GB/s (`work/w0/w0-M1-c.md:90-95`). But re-running at the shipped config does *not*
  rescue the lens: READ_CACHE already serves re-reads from the existing page cache, and growing Cached
  Files is forbidden by spec 73 (`spec.md:31-32`). Prefetch changes *when* a byte is read, not *how many
  distinct bytes* are cached, so it cannot raise `f`.
- The only untapped headroom is overlap `h`: prediction could issue next-layer reads during the 33 ms
  fixed-work window. But (i) that is really L20 cross-layer pipelining, not L21; (ii) `h` is uncalibrated;
  (iii) even h=1 + 6.69 − 12.4% = 23.12; and (iv) "idle 22% of cycle is during GPU compute when no read
  is wanted" (`work/w0/w0-F8e-a.md:23`) — much of the GPU window has no read to hide.

---

### IDEA A — Prefetch only as an unused-byte eliminator (accept the +1 tok/s ceiling, no more)
- lens / stance: L21 / contrarian — the only defensible residual role, explicitly NOT a path to target.
- mechanism: Keep the shipped PREFETCH/READ_CACHE path unchanged; add confidence gating to the existing
  predictor so low-confidence route predictions do NOT issue a speculative read (a skipped prefetch for an
  expert that turns out to be demanded simply becomes an ordinary demand read — same bytes, no output
  change). Target only the 80.78 GB / 12.4% unused-prefetch slice (`FACTS.md:13`), not hit-rate.
- exact because: prefetch reads the same expert bytes earlier or not at all; routing, top-k, q and the
  acceptance rule are untouched. D30's prefetch path already passed greedy exactness 4/4
  (`72/tasks.md:31`). Sampling distribution unchanged.
- memory delta: 0 MB (no new buffers; gating only suppresses reads). Total stays ≤10.7 GB.
- gain arithmetic: perfect elimination of the 12.4% unused bytes → 13.0–13.2 tok/s vs 12.19
  (`model/frame.py:38` run = 13.21; `w0-M1-c.md:103` = 13.04), i.e. **≤+1.0 tok/s DERIVED**. Real
  precision 64.6% (`F8e-a:5`) means a fraction of the 12.4%, so realistic ≈ +0.2–0.4 tok/s (GUESS).
  Cannot reach 24.4 by ×20.
- dead-list check: nearest kills 09 (margin-aware-overprefetch, +20% bytes) and 38 (logistic scorer, flat).
  Changed condition claimed: gating *removes* bytes rather than adding them. But F8e-a:5-6 is a direct
  counter-example (predictor grew unused prefetch +1.84 GB, read-ahead +10.1% traffic), so the changed
  condition is not evidenced — this is a re-proposal with only a theoretical distinction.
- cheapest offline test: replay `routes.jsonl` (592 cycles, `FACTS.md:101`) with a confidence threshold
  swept 0.3–0.9; compute (a) fraction of 12.4% unused-prefetch bytes removed and (b) precision/recall of
  the shipped predictor. Script prints bytes-removed/token; KILL if <3% of reads are removed at ≥60%
  precision (the M1-c byte model maps <3% to <+0.25 tok/s, inside spread).
- confidence: low — upper bound proven at +1 tok/s; live predictors have consistently *increased* waste.

### IDEA B — Router-predicted reads to hide fixed GPU/host time (the `h` lever, really L20)
- lens / stance: L21 / contrarian — include only to show that even the lens's most optimistic reading is capped.
- mechanism: use predicted next-layer expert routes to issue SSD reads during the current layer's GPU
  kernels, raising `h` (fraction of `G = 32.73 ms` hidden). Requires command-buffer restructuring beyond
  prefetch (L20's mechanism), so it is not a pure L21 win.
- exact because: read timing only; same bytes, same order of combination, same output.
- memory delta: 0 MB expected (uses existing staging), but deeper lookahead previously added +25 ms/cycle
  GPU (`F8e-a:20`) — a speed, not footprint, risk.
- gain arithmetic: h=0→1 alone = 14.65 tok/s; h=1 + SSD 6.69 = 20.25; adding the lens's own byte term
  (−12.4%) = **23.12 tok/s (`model/frame.py:36-41`, MEASURED run) — still < 24.4**, and that assumes the
  SSD-rate lever (not this lens) lands. Needs MB/token ≤392 at τ 2.055, f 0.301, h=1, R 6.69
  (`frame.py` table), i.e. a 17% byte cut *on top of* perfect overlap and full SSD rate.
- dead-list check: 05/11 shadow/token prefetch and 72 D30 (hit +5 pt, tok/s flat) plus
  "depth>1 slower, +25 ms/cycle GPU" (`F8e-a:20`) and "idle 22% of cycle during GPU compute when no read
  is wanted" (`F8e-a:23`). No changed condition with numbers — re-proposal of a killed family.
- cheapest offline test: from the shipped `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events
  (`FACTS.md:148-149`) build a per-cycle idle-interval histogram; KILL if <10 ms/cycle of GPU time has an
  SSD read pending that could be moved earlier (max h·G headroom <10 ms → <+1 tok/s by the frame model).
- confidence: low — mechanism overlaps L20, `h` uncalibrated, and the ceiling is mathematically < target.
