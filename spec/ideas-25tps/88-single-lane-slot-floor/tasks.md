# Spec 88 — tasks
- [x] T1 Flag `SPLASH_EXPERT_FLOOR_LANES` in ExpertStore.cpp floor; flag-off plan identical (print plan both ways).
- [x] T2 (no table: planner split at lower floor, 2240 slots) Fit table [703,235,813,162,310,83,82] to the budget with engine arenaBytes; record final table.
- [x] T3 (identity 4/4; weak sabotage) Build; greedy identity on/off + sabotage that fails.
- [x] T4 ABAB×5: OFF 11.65 vs ON 10.80 (−7.3%) — slower; root cause under investigation
- [ ] T5 Verdict KEEP/KILL in implementation_notes.md with medians/spread.
- [x] T5 re-bench with STREAM_ALL_BLOCKS: ON 12.30 vs OFF 11.80, every ON > every OFF; peak +0.19 GB open.
- [ ] T6 SPLASH_RESIZE_ORDER=1 to bring fp_peak back ≤ OFF (11.59); measured in out/s89/screen arm RO.
