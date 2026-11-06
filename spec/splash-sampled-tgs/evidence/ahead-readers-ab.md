# SPLASH_AHEAD_READERS A/B (cand12, sampled recommended, 1024 tok, 3 interleaved reps)
Common: _BIN=cand12, SEQUENTIAL_SAMPLED=1, DRAFT_MATCH_SAMPLER=1, KEEP_LANE=1; BASE SSD_READERS=8.
ar4 (default): 14.51 / 13.51 / 14.16 tok/s  median 14.16  range 1.00  MB/tok 265/287/271 (med 271)  hit med 0.784
ar2:           13.77 / 14.78 / 14.15 tok/s  median 14.15  range 1.01  MB/tok 281/234/250 (med 250)  hit med 0.788
ar1:           13.68 / 14.08 / 13.99 tok/s  median 13.99  range 0.40  MB/tok 287/217/224 (med 224)  hit med 0.793
Extra run ar4-4 (not in medians): 14.61 tok/s, MB/tok 263, hit 0.792 (launched by mistake, batched with ar1-3).
Overlapping builds: none (make/clang absent before and during every run).
Verdict: no clear winner. Medians are within spread (ar4 14.16 vs ar2 14.15 vs ar1 13.99). ar1 cuts MB/tok about 17%
(271 to 224) for about -1.2% tok/s, which is a memory trade, not a clear speed win. Keep default 4 for the sp arms.
