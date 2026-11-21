# L39 — physicist: thresholds/limits tuned for 15 GB vs 10.7 GB

Read mode: no model loaded, no build, no file written except this report. All numbers cited `path:line`
or produced by a stated offline command.

## 1. Bound — the most this lens can give (DERIVED from FACTS)

L39 knobs touch only two physical quantities:

- **Speculative bytes** — `SPLASH_EXPERT_PREFETCH_LIMIT=10`, `SPLASH_EXPERT_READ_AHEAD=baseline`,
  `SPLASH_LOOKAHEAD_DEEP_LIMIT=8` (cap = 10+8), `SPLASH_EXPERT_EARLY_AHEAD=1`.
- **SSD reader split / overlap** — `SPLASH_SSD_READERS=8`, `SPLASH_AHEAD_READERS=6` (14 threads total),
  `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1`.
  (`~/.kaplumba/bin/splash-chat:28-32`; `ExpertStore.cpp:294,2146,2394-2398,2989,3449-3463`;
  `ExpertLookahead.hpp:77-87`.)

Absolute ceilings from the calibrated frame (FACTS.md:128-149):

| lever | max tok/s | source |
|---|---|---|
| eliminate **all** wasted prefetch (−12.4% bytes) | **13.2** (13.04 in the independent calibration) | FACTS.md:141; `work/w0/w0-M1-c/calibration.txt:47` |
| hide all fixed GPU/host work (`h=1`) | 14.7 | FACTS.md:138 |
| SSD at hardware ceiling 6.69 GB/s | 15.3 | FACTS.md:139 |
| `h=1` + 6.69 | 20.3 | FACTS.md:140 |
| **all three, perfect** (the whole L39 envelope) | **23.1** | FACTS.md:142 |

Byte arithmetic behind row 1 (DERIVED): unused prefetch 80.78 GB / 1377 tokens = **58.7 MB/token**;
472.6 − 58.7 = 413.9 MB/token (FACTS.md:13-14). At the flags-on marginal 0.142 ms/MB
(FACTS.md:24) that is 81.85 − 8.3 = 73.5 ms/token ≈ 13.6 tok/s, consistent with the
calibrated 13.0–13.2.

**Conclusion: even a perfect retune of every L39 threshold tops out at 23.1 tok/s — 1.3 tok/s
(5.3%) short of 24.4 — and that bound already assumes perfect prediction, perfect overlap and
the hardware SSD ceiling, none of which a cap or a thread count can deliver.** Restricted to
what the thresholds actually control (prefetch waste), the ceiling is 13.2 tok/s = **+1.0 tok/s
(+8%) over 12.19**. L39 is structurally incapable of being the 2x path.

## 2. Realisable part — ≈0 tok/s; every knob is either non-binding or measured flat/negative

1. **PREFETCH_LIMIT is not a lever.** Engine clamp is 1..16, default 6, shipped 10
   (`ExpertStore.cpp:260-269,3517`). At 15 GB: `PREFETCH_LIMIT` 10/6/3 → 14.71/14.47/14.68
   tok/s, and 14 → +2.0% with overlapping spread (MEASURED,
   `work/w0/w0-F8e-b.md:23`; `spec/splash-ssd-fill-gaps/implementation_notes.md:36`). Near our
   config (11.46 GB, 2736 slots): `PREFETCH_LIMIT=16` → 12.41 vs 12.09–12.54 baseline = noise
   (MEASURED, `spec/ideas-25tps/69-ten-gb-no-loss/implementation_notes.md:330-338`);
   `bounded:8` did not even change prefetch bytes (23.4/20.8 GB unchanged,
   `work/w0/w0-F8e-a.md:18`). The predictor names only ~3 experts/step, so the limit is not
   binding (`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/spec/splash-lookahead-partial/implementation_notes.md:14`,
   MEASURED @15 GB).
   - Offline check on our exact 10.7 GB trace (MEASURED — streamed `routes.jsonl`, 28,416 decode
     records; `python3` one-liner, no file written): first active row has exactly 10 routed
     experts (median 10, p90 10); the full 8-row speculative tile has median 43 distinct experts
     (p90 56). So a cap of 10 already covers a one-row prediction (top_k = 10, FACTS.md:67),
     and the 8-row union is filtered by ranking before the cap. Raising the cap only adds
     low-probability speculative reads — exactly the 12.4% wasted bytes — while lowering it
     removes useful hits too. No reason the optimum moves with arena size; the cap counts
     *named experts*, not slots.
2. **AHEAD_READERS / reader split is dead, and near its hardware ceiling.** 8 demand + 6 ahead
   = 14 threads (`splash-chat:31`; `ExpertStore.cpp:2989-2996`); rand2m ceiling 6.47 GB/s at 8
   threads vs 6.70 at 16 (FACTS.md:86; `72-sixteen-live-tests/tasks.md:23-25`) → ≤+3.5% rate
   headroom in the ideal. Measured: `AHEAD_READERS=8` → −4.6% (15.04 vs 15.76); 4→2 raised
   demand rate +11% but bytes +20% and tok/s 14.90→14.30
   (`spec/splash-ssd-fill-gaps/implementation_notes.md:36`;
   `work/w0/w0-F7-b.md:27`; `work/w0/w0-F8e-b.md:22`). More readers feed a pool that is already
   **59% prefetch bytes** (383.50/650.76 GB, FACTS.md:13), 21% of which is wasted — more
   speculative bandwidth is the wrong direction at 10.7 GB, not a new opportunity.
3. **Read-ahead depth / EARLY_AHEAD / DEFER_AHEAD_WAIT are already the overlap mechanism and
   already on.** `SPLASH_SSD_SPEC_DEPTH` 3/4 → +0.3/+0.5% (inside noise); the device is idle
   22% of the cycle *during GPU compute, when no read is wanted* — "further prefetch only adds
   waste" (`spec/splash-ssd-fill-gaps/implementation_notes.md:35,48-49`). EARLY_AHEAD and
   DEFER_AHEAD_WAIT are compiled in (`splash-chat:30,32`; `ExpertStore.cpp:1994-2031,3452-3463`):
   their theoretical ceiling is the `h=1` row (14.7 tok/s), already largely realised.
4. **`SPLASH_PREFILL_SLOT_MARGIN=8` is prefill-only** — it bounds rows per prefill command
   (`RuntimeArenas.hpp:99-120`; `splash-chat:42`). It cannot change decode bytes, τ or cycle
   time; it is not a decode lever.

**Changed condition since the kills:** arena 4464→2362 slots (93→49/layer), hit ≈70%→52%,
unused prefetch now 80.78 GB = 12.4% of all reads (FACTS.md:13,17,91-98). This makes wasted
prefetch *more* visible, but the sweeps at 11.46 GB (closer to 10.7 than 15 GB) are already flat,
and the binding constraint is predictor accuracy, not a cap: 43% of demand loads are
correct-but-late and only fewer demand bytes or a faster layout help
(`spec/splash-ssd-fill-gaps/implementation_notes.md:49`). No threshold's optimum is shown to
have moved. Re-proposals fail the spec's changed-condition-with-numbers test.

## 3. Idea records: **0**

Reason: §1 proves the whole lens is bounded at 23.1 tok/s even with perfect thresholds (5.3%
short of target), the realistically controllable part is ≤13.2 tok/s, and §2 shows the
realisable part is ≈0 with all measured deltas inside spread or negative. Promoting any of
PREFETCH_LIMIT/AHEAD_READERS/depth/margin retunes would re-propose an item on the dead list
(FACTS.md:113-122; `work/w0/w0-F8a-a.md:36`; `work/w0/w0-F8e-c.md:114-115`) without a changed
condition that predicts a gain.

**Cheapest test that could change this (informational, not an idea):** run the shipped
`SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`ExpertStore.cpp:100,3000-3006`) at 10.7 GB
to measure SSD busy% during demand waits — explicitly NOT MEASURED today (FACTS.md:148-149).
If busy% is far below 100 *and* the wasted-prefetch share is >12.4% at 10.7 GB, revisit a
cap/reader retune; but §1 caps any such win at +1.0 tok/s, so it still cannot be the 2x path.
