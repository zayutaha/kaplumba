# Tasks
- [x] T1 confirm row semantics — done 68b05975 (row 0 = pending, rows 1..7 drafts; `verify_rows` meaning open, see implementation_notes).
- [x] T2 mode A (verify truncation) — tools/sim27.rb `MODE=trunc`; batched with T3-T5 in the commit that adds run_all.sh (one script drives all modes; per-task split would mean rewriting the same file).
- [x] T3 mode B (speculative admission isolation) — `MODE=admit`, ADMIT=none|tail.
- [x] T4 mode C (draft-guided retention) — `MODE=keep`, PREC=1.0 oracle and 0.7 noisy.
- [x] T5 sabotage checks — `tools/sabotage.sh`, `evidence/sabotage.txt`: trunc_off, admit_all, keep_inverted all abort with messages; controls pass.
- [x] T6 tg/s table + verdicts — `evidence/results.tsv`, verdicts in implementation_notes.md.
