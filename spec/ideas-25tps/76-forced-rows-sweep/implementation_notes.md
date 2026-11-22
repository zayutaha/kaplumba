# Implementation notes — spec 76
- 2026-11-22 created; user approved the forced-rows sweep (Fable 7th answer).
- 2026-11-22 T1 done: knobs in evidence/knobs.md. fixedN must go through env SPLASH_VERIFY_ROWS with --verify-rows auto
  (serve_options.py:701 accepts only auto|all; server.py:1691 forwards the flag only when not auto).
- 2026-11-22 T2 arms: S_REF S_K8 S_K2 S_K1 S_K3 G_K8 G_REF S_REF_NOTRACE S_RELAX (runs in evidence/runs/). S_K2 first try
  failed at load (CLI fixed2), kept in evidence/runs/S_K2_FAILED_cli_fixed2/.
- SPLASH_DECODE_TRACE `accepted` is not censored by verify rows in forced runs: use `retained` for tau, and alpha only from K=8 cycles.
- SPLASH_EXPERT_SLOT_TRACE cap (629 MB) truncates after 151-750 cycles: B_phys is an early-cycle mean.
- Scripts: bench/run_arms.sh, bench/finish_arm.sh, bench/analyze.py. Report file evidence/report.md was refused by the sandbox (agent report-file rule).
- Coordinator: worker could not write report.md; coordinator wrote it from worker table + re-read split.txt. Key: ~196 MB/row (2x Fable assumption) → perfect-drafter ceiling ~21.7 model asymptote; drafter work closed.
