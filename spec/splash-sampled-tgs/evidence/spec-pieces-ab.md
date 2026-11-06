# SPLASH_SPEC_PIECE_BYTES A/B (cand14, AHEAD_READERS default 4, 1024 tok, 3 interleaved reps)
sp0   (default):    14.35 / 14.61 / 14.55 tok/s  median 14.55  MB/tok 268/263/265 (med 265)  hit med 0.789
sp256 (262144):     14.15 / 13.75 / 13.83 tok/s  median 13.83  MB/tok 232/240/237 (med 237)  hit med 0.783
sp128 (131072):     13.49 / 13.21 / 13.55 tok/s  median 13.49  MB/tok 222/226/220 (med 222)  hit med 0.795
Verdict: default (no override) is fastest: sp256 -5%, sp128 -7% tok/s. Smaller pieces cut MB/tok 16-19%.
Not a memory win at the cost of speed, since tok/s drops; no change to the default. Overlapping builds: none.
