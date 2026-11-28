# Implementation notes

- 2026-11-29: Luna's preceding audit found the current complete lifecycle trace has `state_reclaim` but no candidate lease set or preference/fallback branch. T5's synthetic fixture includes an unrelated eligible pressure state; live reachability is unproven. Audit: `spec/inkling-prefix-retention-followup/t1_worker_report.md`.
- Current service remains original build `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, BF16 KV, 8 GiB expert cache, 17 GiB process limit; Studio GET root succeeds. Diagnostic work must not run a second model.
