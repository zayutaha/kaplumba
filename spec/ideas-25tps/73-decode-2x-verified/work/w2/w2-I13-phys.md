verdict: KILL

killing fact (if KILL): The headline 25.74 tok/s exists ONLY at h=1 AND R=6.69 — both outside I13's mechanism and both physically impossible/unreachable. h=1 needs reads in flight during the whole 32.73 ms fixed window, but P0 MEASURED 25.3 ms/cycle idle of which 10.7 ms is the cycle seam (draft/sample/accept, no read in flight BY CONSTRUCTION) → h ≤ 25.3/32.73 = 0.77 absolute, ≤14.6/32.73 = 0.45 realistic — FACTS.md:161-162, model/frame.py:7. R=6.69 is unreachable: shipped file measures 4.25 GB/s busy at 91% full and the real random-read ceiling for this mix is 4.5–4.8 GB/s — FACTS.md:160,177,183-185. Granting even h=0.77 AND R=6.69, f=0.45 gives 23.52 tok/s < 24.4 (DERIVED below); at realistic h=0.45 it is 20.97. I13's own physics-bounded contribution (f-rise alone at real R/h) is only +2.5..+3.2 tok/s, and f=0.45 is a GUESS while P0 MEASURED f=0.268 — FACTS.md:159.

recomputed gain (physics angle): frame.py:12-16, B=x·tau=472.6·2.055=971 MB/cyc; io=B(1−f)/R; wall=(1−h)G+max(hG, io); tok/s=1000·tau/wall; G=32.7255.
- CLAIM h=0,R4.84,f=0.45: io=971·0.55/4.84=110.4 ms, wall=32.73+110.4=143.1 → 14.36 tok/s (+2.48). Arithmetic OK but only ~1/5 of the needed +12.2 tok/s.
- CLAIM h=1,R6.69,f=0.45: io=971·0.55/6.69=79.8 ms, wall=79.8 → 25.74. But at h=1,R6.69 even f=0.301 already gives 20.25 — so the "+5.49" is just f inversely scaling io inside an impossible regime; I13 owns none of the h/R gain (those belong to GF1-01 / I01–I04).
- Grant h=0.77 (P0 upper bound) + R6.69 + f=0.45 → wall=7.53+79.8=87.4 → 23.52 tok/s; h=0.45 → 98.0 ms → 20.97 tok/s. Both < 24.4.
- With shipped R=4.25 and MEASURED f=0.268 baseline: f=0.45 yields 11.09→14.30 (h=0.45) or 11.76→15.43 (h=0.77) tok/s. Standalone f gain +3.2 tok/s max; at today's o≈0 (h=0,R4.84) f=0.45 = +2.48 to 14.36. Never reaches 24.4.

what would prove it offline (if SURVIVES/UNSURE): n/a (KILL). Resurrection needs (a) a mincore census + phase-tagged slot trace showing arena↔page-cache overlap ≥300 MB (D07 gate, never run — SIXTY_SHORTLIST.md:85, w2-I13-hist.md:14) AND f actually rising with Cached Files flat, and (b) a per-layer issue-timing trace proving reads in flight across ≥70% of the 32.73 ms fixed work (h≥0.7); P0 shows reads cannot span the 10.7 ms seam.

notes:
- f=0.45 is a GUESS; P0 MEASURED f=0.268 (FACTS.md:159), model uses 0.301; the +0.15 rise is unproven and the model is optimistic (w2-I13-hist.md:18).
- Zero-sum mechanism: arena eviction order cannot change the page-cache LRU on the F_RDAHEAD fd; evict a cached slot then re-demand after page-cache eviction and you pay an arena miss AND a physical read. GA1-02's own caveat "may just trade arena hits for page-cache hits" (w1b-GA1.md:12); MEASURED D30 hit +5 pt → tok/s flat (FACTS.md:25).
- "Prefetch only page-cache-resident experts" sub-lever cuts prefetch — a KILLED family (FACTS.md:114, 72 D30); "compressed-blob feedback" needs I16's barred recode (w2-I13-exac.md:9).
- f-rise fights the byte-cut: removing the 12.4% unused prefetch also removes page-cache warming that feeds f, so the two cannot be stacked linearly (w2-I14-exac.md:15).
- Cached Files flat is mandatory (spec.md:32, user declined twice); a 3.7–3.9 GB cache already serves MEASURED f=0.268, so the headroom to 0.45 without growth is unshown.
- Interaction: h=1/R6.69 supply the 20.25 base that I13 merely adds f on top of; with h/R physically capped the whole I13 stack tops out ~14–16 tok/s.
