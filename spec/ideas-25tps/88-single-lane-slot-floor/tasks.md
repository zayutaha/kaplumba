# Spec 88 — tasks
- [x] T1 Flag `SPLASH_EXPERT_FLOOR_LANES` in ExpertStore.cpp floor; flag-off plan identical (print plan both ways).
- [x] T2 (no table: planner split at lower floor, 2240 slots) Fit table [703,235,813,162,310,83,82] to the budget with engine arenaBytes; record final table.
- [x] T3 (identity 4/4; weak sabotage) Build; greedy identity on/off + sabotage that fails.
- [x] T4 ABAB×5: OFF 11.65 vs ON 10.80 (−7.3%) — slower; root cause under investigation
- [ ] T5 Verdict KEEP/KILL in implementation_notes.md with medians/spread.
- [x] T5 re-bench with STREAM_ALL_BLOCKS: ON 12.30 vs OFF 11.80, every ON > every OFF; peak +0.19 GB open.
- [x] T6 KILLED: RESIZE_ORDER raised peak 11.80→11.89; peak +0.2 vs OFF still open
- [x] T7 KILLED: lend-skip lent 6.6 MB not 1.1 GB → peak 12.23 (worse)
- [ ] T8 ON(88+89) at --expert-memory 4750M vs OFF 4950M: fp_peak ≤ OFF, steady < OFF, speed > OFF?
