verdict: KILL

killing fact (if KILL): The whole I19 bundle acts only on arena hit-rate → bytes/token, which is capped at ≤1 hit-point ≈ +0.2 tok/s and whose own byte-constrained LRU replay found 0 gain / byte-greedy −6.8% — w1-L06-phys.md:3-5,26-43 (mirrored w1b-GA2.md:7). 24.4 tok/s needs ≤174 MB/token (÷2.72) — FACTS.md:144. Even the single most optimistic member (GA2-02 arch 472.6→378 MB/tok) is a GUESS its own three other sources contradict at ≤+0.24 tok/s — w1b-GA2.md:7.

recomputed gain (physics angle): — all DERIVED, steps shown
- Frame (calibrated): wall = G + x·τ·(1−f)/R, G=32.7255 ms, R=4.84 GB/s, f=0.301, τ=2.055 (FACTS.md:131-133). BASE x=472.6 MB/tok → wall 172.99 ms → 11.88 tok/s (model; measured 12.19, FACTS.md:12).
- 1 hit point = 409 routed/tok × 0.01 × 2.405 MB/read = 9.84 MB/tok (FACTS.md:14,70) → wall −2.92 ms → +0.204 tok/s.
- Per member (best honest case): GA1-04 (+56-59 slots ≈0.75 pt) → 12.03 (+0.15); GF3-04 per-layer best +2.2% ≈1.14 pt → 12.11 (+0.23; its own phys caps 12.46, Belady ceiling 19.0 — w1-L44-phys.md:30-38); GA2-02 ≤1 pt → 12.08 (+0.20, but offline 0/−6.8%); GF1-07 +2.2 pt (needs 4.4× best measured policy gain) → 12.34 (+0.46, first-64 slice only +0.10); GA2-03 +0.5 pt → 11.98 (+0.10); GA2-04 +0.45 pt → 11.97 (+0.09).
- Sum of ALL six at their optimistic maxima = 6.04 hit pts = 59 MB/tok → 413 MB/tok → 13.23 tok/s, and this ignores that they compete for the SAME 2362-slot shared pool (overlapping, not additive).
- GA2-02 arch 472.6→378 MB/tok → 14.18 tok/s at h=0 (not 14.6), still 218% of the 174 MB/tok needed and 40% short of 24.4; flagged GUESS and directly contradicted (w1b-GA2.md:7, w1-L06-phys.md:3-5).
- The only figure crossing 24.4 (GA1-04 "+0.53 at h=1,R=6.69") borrows h/R from a separate lever family I19 does not produce; h is explicitly NOT calibrated (FACTS.md:136) and R headroom ≤+12% (FACTS.md:183-185). At h=0 I19's honest best ≈12.3 tok/s.
- 24.4 tok/s requires 173.5 MB/tok (frame) / ≤174 (FACTS.md:144) = ÷2.72 from today; I19's real best ≈462 MB/tok. Physics kills it by ~2.7×.

what would prove it offline (if SURVIVES/UNSURE): — (KILL; no offline result can close a ×2.6 bytes gap on a pool whose entire oracle/Belady ceiling is 19.0 tok/s, 5.4 short of target — w1-L44-phys.md:30-31)

notes:
- I19 re-proposes killed replacement/slot-allocation families (FACTS.md:115); GF1-07 needs +2.2 hit pts = 4.4× the best measured real policy gain (Hawkeye +0.5 pt).
- D30 null (+5 pt console hit, tok/s flat, FACTS.md:25) is direct evidence hit-rate gains here do not become tok/s when physical bytes do not fall.
- Memory interaction: harvesting 119 MB staging (GA1-04) collides with >4-row adaptive verify (kSampledMaxRows=4, FACTS.md:75) and is on the GA1-08 freeze list (w1b-GA1.md:18); variant (b) dropping the SSD state tier is feature loss, exactness UNPROVEN.
- Arena/slot changes do not move f (page-cache L2), so they cannot use that lever; unused-prefetch 12.4% (FACTS.md:13) is a separate family.
- All independent physics stances returned 0 survivable ideas: w1-L06-phys.md:3, w1-L44-phys.md:5, w1-L19-phys.md:5.
