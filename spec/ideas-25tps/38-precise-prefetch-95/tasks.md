# tasks
- [x] R1 capture: SPLASH_PRECISE_TRACE (wt-precise 9a43c84, bitmaps+ns follow-ups); runs cap1..cap5 under ~/.kaplumba/scratch/r38 (scores, exact routes, residency, issued plan, classes)
- [x] R2 predictor bake-off (bake.py/bake2.py/thr.py/abl.py/fit.py): engine 0.63/0.70 @159/cyc; softmax threshold alone worse; GBM .67/.76; logistic .73/.695 @131 (engine feasible)
- [~] R3 schedule simulator: sim.py built, FAILED validation vs live (94% vs 86.5%), not used; predictor-level offline-vs-live validated within 7%. Eviction side: sim38.rb/evict2.py/evict3.py.
- [x] R4 implemented SPLASH_PREFETCH_SCORER=lr (+_TH) in wt-precise ExpertStore.cpp (default off)
- [~] R5 live ABAB x3 (abab1/2/3) done; greedy identity + sabotage NOT run (no keep candidate)
- [x] R6 iterated 3 rounds (scorer .35/.25; LRFU half-life 400/1200; scorer .15/.10 + limit 14): all within noise, no keep, no deploy. See implementation_notes.md for the frontier table.
