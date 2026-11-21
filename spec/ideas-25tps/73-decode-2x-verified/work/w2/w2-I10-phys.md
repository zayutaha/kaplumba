verdict: KILL

killing fact (if KILL): The ~6 ms I10 claims to hide is a GUESS (draft 5.5–7.0 ms is unlabeled/estimated, not split out of the 41 ms GPU bucket) — FACTS.md:48, work/w0/w0-F2-b.md:48. The only MEASURED exposed drafter cost is a 2.2 ms/cycle CPU tail (1.5%) that is ALREADY hidden: "drafting runs inside GPU window; no hidden bucket" — spec/ideas-25tps/README.md:12,16,20 and work/w0/w0-F8e-b.md:76. So GC2-09/GD-04 placement changes reclaim 0 incremental ms/cycle; the remaining hides require speculative next-cycle reads that the memory gate blocks (below).

recomputed gain (physics angle): Frame model G=32.7255, R=4.84, f=0.301, tau=2.055, x=472.6 (FACTS.md:131-133; model/frame.py:9): B=971.2 MB/cyc, io=B(1-f)/R=140.26 ms, wall=G+io=172.99 ms, model=11.88 tok/s; scale actual/model=12.19/11.88=1.0261 (DERIVED). I10 touches only G (bytes, f, R, tau unchanged). Hide d ms => wall 172.99-d, scaled tok/s:
  d=2.2 (measured, already hidden) => 12.38 (+0.19, inside spread);
  d=2.5/2.75/3.5 (rows/trunc)  => 12.37/12.39/12.44 (+0.18..+0.25);
  d=6 (claim) => G 32.73->26.73, wall 166.99 => 12.63 (+0.44);
  d=7 (max GUESS) => 12.70 (+0.51).
All DERIVED. Every figure is inside the measured +/-0.2–1.0 tok/s spread (FACTS.md:12; P0 untraced 11.22 vs t9 12.19). Need wall 84.2 ms for 24.4 -> cut 88.8 ms/cycle; 6 ms = 6.8% of the cut. Even hiding ALL fixed work (h=1) = 14.65 tok/s model / 15.0 scaled, << 24.4 (FACTS.md:138). No bytes/token change (x stays 472.6), so the dominant 140 ms SSD term is untouched.

what would prove it offline (if SURVIVES/UNSURE): n/a (KILL). Revival needs a per-block GPU timestamp trace at 10.7 GB showing >6 ms of draft GPU time truly exposed (not already inside the GPU window); plus, for the overlap branch, a next-cycle speculative-read design whose rollback ring fits the 10.70 GB budget and whose rejected reads do not add net bytes.

notes:
- P0 physics of the seam: idle is 25.3 ms/cycle, of which 10.7 ms is at the cycle seam AFTER block 47's route (draft, sample, accept) and <=0.9 ms per block elsewhere (FACTS.md:161). At the seam there are no outstanding current-cycle reads; next-cycle reads depend on accepted tokens that do not exist until after the draft. So GC2-09 (hostDeferred placement alone) cannot overlap draft with reads — it is a pure reshuffle. Overlap requires GC2-10 speculative next-cycle reads + rollback.
- GC2-10 rollback ring is 10–20 MB (w1b-GC2.md:14) but steady footprint is 10.70 GB = the entire budget (FACTS.md:17) with no headroom; carving needs drafter int8 codebook (-125 MB, sampled exactness unproven) or state staging (-119 MB, feature loss) (FACTS.md:56,61-62). Both are blocked, and GC2-10's exactness guard is killed in w2-I10-exac.md.
- Interaction with shipped features: seam speculation raises the already-large speculative share (P0 50.2% of reads) and unused prefetch (12.4%, FACTS.md:13), working against I15's byte cut; and it competes with LRFU/read-ahead for the same arena. Adding bytes moves the 140 ms SSD term the wrong way.
- Truncation's tau cost is measured negative: theta sweep tau 2.4841->2.3486 (-5.5%) — spec 21 drafter-sampler-alignment/report.md:31-40 (citing w2-I10-hist.md:5). That erases the <=+0.25 tok/s geometry save; 8->4 rows also shifts q via full-row draft attention (w2-I10-exac.md:11).
- Independent of exact/history kills, the physics is decisive: I10 changes no byte, no f, no R and at most ~4% of one 173 ms cycle; the 2x gap is 88.8 ms/cycle. It cannot be the stack driver and is inside noise standalone. Do not book it in R6.
