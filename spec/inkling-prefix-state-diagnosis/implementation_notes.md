# Implementation notes

- 2026-11-29: Started after the committed T1 branch-aware cache preference failed the real live acceptance. The original engine was restored and verified ready; this is a read-only diagnosis.
- Live baseline and T1 candidate used the same four saved requests. Each reused 2,944 tokens on the first follow-up, then recorded `lost_state_misses=1` and `=2` on subsequent settings changes. T1 candidate did not improve these counters.
- Current baseline model remains `local/inkling-2-mini`, original build `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, BF16 KV, 8 GiB expert cache, 17 GiB limit, one process; no diagnostic worker may start or use a model.
- Exact evidence paths and source checkout are listed in `plan.md`.
- Initial Luna report was conservative because its Splash worktree lacked the separate main-repository evidence directory. Coordinator verified all four named files exist at the absolute paths in `plan.md`, and recomputed/checked the production build identity: exact source `d40c250ff248938edebdb91fb6124514e32daeaa` → `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, matching the installed package binary. Re-run T1 with these inputs; the initial report is provisional, not accepted evidence.
