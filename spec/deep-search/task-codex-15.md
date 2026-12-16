spec/deep-search T7 part B: tuning (read WORKER-RULES.md, spec.md R6, R8, R11–R16, plan.md "Tuning loop", results.md incl. the task-14 baselines and failure patterns, worker_report.md). Goal: extremely good search at BOTH instant and high: right answers from pages actually read, never looping, never citing unread pages.

1. ≥ 3 iterations of skills/deep-research/SKILL.md and matching skills/web-research/SKILL.md tuning (web-research now serves normal search; wide search is removed, spec R17), plus the optional "continue researching: <missing>" check (≤ 2 per turn). Each iteration is motivated by named failure patterns from transcripts and evaluated at BOTH instant and high on the failing subset + a fixed 10-question regression sample + faults S1–S6. Keep what improves, revert what does not; log each in results.md.
2. Finals, at instant and high, for the best deep and best normal search: full 40-question battery, faults × 2, hard. Judge with quotes (R16); verify.py on all.
3. results.md: final vs baselines per area/scenario/hard and per level; R15 targets each marked hit or miss; skill size in tokens.
4. T8 (R10 tests with sabotage) if not already complete.
5. Stop the gateway and browsers; update tasks.md, implementation_notes.md, worker_report.md.

Never touch the deployed trees or live services (WORKER-RULES.md rule 3). Do not stage or commit. Do NOT end your session at a natural stopping point: end only when every numbered step below is done or genuinely blocked (write the blocker in worker_report.md). The coordinator verifies independently with harness/verify.py (do not edit it or tests/test_verify.py) and by re-testing your changes against real pages.
