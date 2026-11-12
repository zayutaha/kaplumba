# tasks
- [x] T1 build prompt set + holdout — 600 sampled from prompts/train.jsonl (seed 20261112, dedup by first message), 540 collect / 60 held-out (prompts_heldout10.jsonl). Code-ish 10/600 (1.7%). Commit: see git log for this spec.
- [x] T2 5-prompt smoke + verify_dump — smoke_verify: ALL SANITY CHECKS PASSED.
- [x] T3 long background run to 200k — stopped at 200,398 decode tokens after 210 prompts (not all 540).
- [x] T4 verify sample, write collect.md, commit — evidence/collect.md.
