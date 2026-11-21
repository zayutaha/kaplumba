verdict: KILL

killing fact (if KILL): h=1 needs to hide G=32.73 ms/cycle of fixed work behind reads, but P0 MEASURED there are only 25.3 ms/cycle of non-SSD time, of which 10.7 ms is the unhideable seam (draft/sample/accept after block 47, no expert reads pending) leaving ≤14.6 ms inter-block — so h≤14.6/32.73=0.45, not 1. At measured R=4.25 GB/s (not the assumed 6.69) the stack collapses. — FACTS.md:151-162 (idle/seam/busy/rate), model/frame.py:9-16 (formula), FACTS.md:136 (h "NOT calibrated")

recomputed gain (physics angle): DERIVED via frame.py tps=1000·τ/[(1-h)G+max(hG, B(1-f)/R)], G=32.7255, τ=2.055, f=0.301, x=472.6 MB/tok, B=971 MB/cycle.
  Arithmetic of the claim is correct but conditional: h=1,R4.84→14.65; h=0,R6.69→15.31; both→20.25; +−12.4% bytes (x=414)→23.12 tok/s — reproduces IDEAS.md:13. Even at face value 23.12 < 24.4 (−1.28, idea itself says "1.3 short", GE-03 w1b-GE.md:10).
  Apply PHYSICAL bounds instead of the two unproven premises:
   - h_max=0.45 (P0 inter-block idle 14.6 ms / G 32.73; seam 10.7 ms unhideable, 25.3<32.73 already contradicts o=0): h=0.45,R6.69→17.20 tok/s; h=0.45,R4.84→12.98.
   - R=6.69 is a rand2m QD4 microbench ceiling at lower fill (72 T05); P0 MEASURED 4.25 GB/s while busy at conc 6.6 on a 91%-full disk. Even with h=1 and −12.4% bytes at R=4.25 → 14.69 tok/s.
   - On the MEASURED physical ledger (742 MB/cycle, 87.3% busy, 4.25 GB/s → 174.6 ms busy), h=1 means wall=busy=174.6 ms → 11.77 tok/s, only +0.55 over BASE 11.22 — the 14.7/20.3/23.1 figures are artifacts of the fitted model's effective R=4.84 + page-cache-excluded io, not of measured physical bytes.
  Bounded realistic band: 12–17 tok/s (h≤0.45, R 4.25–6.69); ≤19.2 with a −12.4% byte cut. All ≥5 tok/s short of 24.4.

what would prove it offline (if SURVIVES/UNSURE): n/a (KILL). The gate that would revive it: replay shipped SPLASH_EXPERT_SLOT_TRACE read_start/finish (ExpertStore.cpp:100) at 10.7 GB to measure realised h>0 and SSD busy%; show cross-layer router dependency permits ≥25 ms of fixed work inside the read window; rebench rand2m at 91% fill to show R>6 GB/s. None is on disk (FACTS.md:148-149).

notes:
- h is explicitly uncalibrated in the accredited model (FACTS.md:136); frame.py calls the extension "NOT calibrated". WC1's own GC2-11 rule (w1b-GC2.md:17): "set h=0 in every R6 stack row until offline trace measures h>0; delete h=1 rows." GE-09 (w1b-GE.md:16): "strike ... the h=1+R6.69−12.4% → 23.1 row."
- Mechanism to raise h is itself killed: GC2-02 (w1b-GC2.md:10) traced prefetch precision p=0.387 < break-even 0.50 → net −1.2 tok/s; shipped SPLASH_EXPERT_EXECUTION=overlap already ON (11.330 vs 11.331 tok/s, w1b-GD.md:34).
- Seam dependency is real: next cycle's routes depend on the token sampled at the seam, so its 10.7 ms cannot be filled with same-cycle reads; only rollback-safe drafting (I10, +10-20 MB with no headroom) could touch it.
- −12.4% unused-prefetch is unbanked: D30 MEASURED hit +5 pt / tok/s flat, and realized cut <12.4% because bytes and read-ahead hits are coupled (GE-09, GF1-05).
- No arithmetic error in the claim; the kill is that both enabling premises (h=1, R6.69) are physically unproven/bounded and the honest ceiling is still short of 24.4.
