verdict: KILL

killing fact (if KILL): Prefetch moves bytes in TIME, it does not remove them — the calibrated model charges B(1−f)/R whether a byte arrives early or late, so I20's sole positive lever is overlap h, capped at +2.46 tok/s even with a PERFECT oracle (14.65 vs 12.19; only 20% of the +12.21 needed), and the idea's claimed 15.5→28.5 is just the frame at x=335.8 with h=1 AND R=6.69 bolted on (both other ideas' levers, h uncalibrated) — work/w1/w1-L21-phys.md:7,19, FACTS.md:131-136. Decisively, the OFFLINE-measured useful precision of this exact class of temporal predictor is p=0.387 < 0.5 break-even, i.e. net −1.2 tok/s (11.88→10.70), with 48.3% of predicted experts already resident — work/w1/w1-L21-phys.md:14-15. The idea's own KILL GATE ("<10% of accepted-row experts missing next cycle → gain ≈ 0") is unmeasured (work/w1/w1-L21-inte.md:24-27), and at 2362 slots / 52% hit a just-read row's experts are likely still resident. The one byte cut I20 borrows (−29%, 259→184 MB/tok) is ALREADY ON at 10.7 GB (LOOKAHEAD_PARTIAL+REUSE_DOWN, FACTS.md:10) and produced only +0.6% inside spread — a D30-style null — so it is double-counted and does not survive (work/w1/w1-L21-inte.md:4, FACTS.md:25).

recomputed gain (physics angle): — DERIVED, steps shown (FACTS.md:131-132 model wall=G+B(1−f)/R, G=32.73 ms, R=4.84 MB/ms, f=0.301, τ=2.055; tok/s=τ/wall):
  BASE x=472.6 → B=971 MB/cyc → SSD=971·0.699/4.84=140.3 ms → wall=173.0 ms → 11.88 tok/s.
  Grant the GUESS byte cut x=335.8 (−29%) at TODAY's h=0,R=4.84: B=690 MB/cyc → SSD=99.7 ms → wall=132.4 ms → 15.52 tok/s (+3.6; already a GUESS transfer from @15 GB and already ON here — not new).
  "0 added GPU ms" removes fixed G only: bounded by h=+2.46 tok/s max; at measured p=0.387 the net is +19.1 ms/cyc → 192.1 ms → 10.70 tok/s (net −1.18). Break-even p≥0.5.
  28.5 requires x=335.8, h=1, R=6.69 simultaneously (SSD=690·0.699/6.69=72.1 ms → 28.5): the +12.98 tok/s above 15.52 comes ENTIRELY from I05's h and I01/I03's R, not from I20. No bytes/token or ms/token survives as an I20-attributable gain beyond a null-to-negative prefetch effect.

what would prove it offline (if SURVIVES/UNSURE): n/a (KILL). Only a measured cross-cycle eviction gap >10% AND useful precision >0.5 on saved data would reopen it: replay routes.jsonl cycle-by-cycle, take each accepted row's 48-layer expert sets, simulate LRFU@2362, count experts that are next-cycle MISSES; compute p=(prefetched∩next-misses)/prefetched. Sabotage = shuffle row→cycle alignment; p must collapse toward 0.08.

notes:
- Closest dead-list kills already stand: "Previous-cycle same-layer history predictor — zero cold candidate bytes / zero matched miss bytes, top-k 1..10" (w0-F8e-c.md:70 / FACTS.md:115) and "DFlash shortlist widen — moves bytes earlier, does not remove them" (w0-F8e-c.md:69).
- 100% recall on accepted rows is the wrong metric: what pays is useful precision (demanded AND would-be-SSD-miss), which the offline sim measured at 0.387, below break-even.
- I20's "exact routes" only changes WHICH rows are predicted; it cannot change the time-shift-not-removal physics, the h ceiling, or the SSD rate.
- Interacts with shipped LRFU/read-ahead/page-cache L2: at 50.2% speculative reads and 87.3% SSD busy (FACTS §P0) the cut targets real bytes, but D30 shows extra cache hits here do not convert to tok/s.
- P0 ledger: even −29% physical bytes (742→527 MB/cyc) at R=4.25 busy gives ~149 ms/cyc ≈ 13.8 tok/s; the road to 24.4 needs h=1+R=6.69, i.e. other ideas, with bytes only a ~10% residual lever.
