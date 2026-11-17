# Implementation notes

## Keeper log (Haiku keeper, 2026-11-17)
- T1: freebuff wrote ideas.md (168 lines) in the main repo spec folder. Freebuff ran in a released-then-new Slow session (cwd still showed wt-59-fb; it worked in wt-60-fb by absolute paths).
- Checked: ledger rows 1-7 sum to 123.38 ms; row 3a (MoE 16.7 + dense 15.2 + repack 2.6 = 34.5 ms) does not match row 3 (41.03 ms); unexplained, flagged.
- Idea 1 (+5.0%) is already MEASURED in spec 48 t5g (16.02 vs 15.25 tok/s) and needs the user's OK (drops the SSD state cache). Not a new idea.
- Idea 2 rests on the derived 2.72 GB/s read rate, which conflicts with the session claim of ~4.3 GB/s ceiling.
- T2 (keeper): first fb60 run traced 0 cycles (build-60 binary stale vs. edits, and evidence/t2 missing). Second run after rebuild: gpujob 1794923533525-27435-fb60, 146 cycles, 135 steady. Result in ideas.md "T2 result".
- Freebuff's uncommitted trace code lives in ~/.kaplumba/dev/wt-60-fb (runtime/model/SsdReaders.{cpp,hpp}, ExpertStore.cpp, +190 lines, flag default off). NOT committed to main repo. Worktree is kept for a later amendment.
- T2 reading: idle disk inside the read window is ~5.5 ms/cycle (not 26.4). Idea 2 demoted. Lead: 2.96 GB/s busy service rate at QD<=4 vs 4.53 GB/s at QD4 for 704 KB (ssdsweep). Not yet tested.
