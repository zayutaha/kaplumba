verdict: KILL

killing fact (if KILL): At h=1 — the only regime where 24.4 tok/s is reachable — wall = max(G, IO) = IO = 140.26 ms/cycle, so the I11 bundle's entire ≤9.28 ms/cycle of G-trimming changes tok/s by exactly 0 (frame.py:7; computed 14.651 at both cut and no-cut). I11 also leaves x = 472.6 MB/tok unchanged; at h=0 the byte budget for 24.4 is x ≤ 173.5 MB/tok (frame.py:29-35), below even the Belady floor 253.8 — so there is no configuration where I11's compute cut and 2x coexist. — model/frame.py:7,9,29-35; FACTS.md:33-38,131-145

recomputed gain (physics angle): DERIVED (model/frame.py constants G=32.7255 ms, R=4.84, f=0.301, τ=2.055, x=472.6 → B=971.2 MB/cyc, IO=B·(1−f)/R=140.26 ms, BASE 11.88 model / 12.19 measured). All five I11 sub-claims are G-cuts, not byte cuts, so Δtok/s = 1000τ/(wall−Δ) − 1000τ/wall with wall=173.0 ms:
- row skip 2.66 ms (GB1-07/GD-09): 11.88→12.065 model, 12.19→12.38 measured (+0.19)
- lm_head fuse 2.65 ms (GD-10): 11.88→12.064, ~12.38 measured (+0.19)
- grid-stride 2.05 ms (GD-12): 11.88→12.022, ~12.34 measured (+0.14)
- CPU shared expert 1.50 ms (GF1-10): 11.88→11.983, ~12.30 measured (+0.10)
- draft reorder 0.42 ms (GD-14): 11.88→11.908, ~12.22 measured (+0.03)
- BUNDLE, all five, max: 9.28 ms = 5.4% of wall → 11.88→12.55 model, 12.19→~12.88 measured at h=0; at h=1 or h=1,R=6.69: +0.00 tok/s (G fully hidden under IO). It does not change bytes/token (Δx=0), so it cannot move the 81%-of-wall SSD term (140.26 ms) that gates 2x.

what would prove it offline (if SURVIVES/UNSURE): N/A (KILL). If revived: replay SPLASH_GPU_OP_TIMES per-kernel ms on a saved 10.7 GB cycle log, subtract only DRAM-cold measured ms, and feed the ΔG into model/frame.py with h from SPLASH_EXPERT_SLOT_TRACE; require measured ΔG ≥ 4 ms/cycle and a non-zero gain at the h value the trace shows.

notes:
1. P0 MEASURED: SSD busy 87.3% of wall at 4.25 GB/s, idle 25.3 ms/cycle (10.7 at seam) — compute trims hit the 33 ms G, not the 140 ms IO (FACTS.md:160-161).
2. Row skip (GB1-07/GD-09) is compute-only: rejected-row expert reads are deliberately kept for cache warming, so x is unchanged; its 2.66 ms is a @15 GB dense-budget derivative, and its wall share shrinks as the 10.7 GB cycle grows (FACTS.md:43,48; w1b-GD.md:17).
3. Grid-stride/reorder sub-claims are in the killed dispatch-fusion family: isolated q80 already 182–240 GB/s and dispatch fusion is 0.041 ms/cycle, vs GD-12's GUESS 2.05 ms (50×) and GD-14's GUESS 0.42 ms — no changed condition with numbers (README.md:22; FACTS.md:119).
4. lm_head fuse's 2.65 ms assumes a cold 0.53 GB HBM read; the weights are resident (FACTS.md:55), so a second pass likely hits L2, and the analogous pf2 2-payload variant already measured 0% (w1b-GD.md:18,20).
5. Shared-expert sub-claim is inside the ±0.2–1.0 tok/s spread and needs bitwise re-proof; CPU fixed-work attempts (P16) were built and rejected for a race/hazard, not rounding (w1b-GF1.md:23; IDEAS.md:121).
6. Interaction map: at h=0 these cut wall slightly (0.03–0.19 tok/s each); at h=1 they are free but worthless. They are anti-correlated with the h lever that is essential to 24.4 — booking them into a 2x stack would be double-counting already-hidden work.
