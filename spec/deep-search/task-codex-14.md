spec/deep-search T7c/T7d baselines on the new read_page (read WORKER-RULES.md, spec.md R11–R16, results.md, worker_report.md). Code for read_page, PDFs, TLS, effort flag, R15 guard and fault injection is done (task 13); if any of it is missing, finish it first.

1. Through your --test-mode gateway on :18841, ≤ 2 concurrent conversations, for each of {wide, deep-min} × {instant, high}: the 40-question battery, faults S1–S6 × 2 trials, hard × 1. Keep part A runs as "old read_page".
2. Judge every rubric item with a quote from the answer (R16); redo part A's judge files the same way.
3. Run harness/verify.py on every variant@effort; put its output in results.md next to your scores. Tables per area / per scenario / hard, split by instant and high; give-up (R11), loop, got-result, cited-unread rates.
4. Failure-pattern table from transcripts (loops, early give-up, citing unread pages, wrong source, PDF/TLS failures, instant-specific failures), with counts and example ids.
5. Stop the gateway and browsers; update tasks.md, implementation_notes.md, worker_report.md.

Never touch the deployed trees or live services (WORKER-RULES.md rule 3). Do not stage or commit. Do NOT end your session at a natural stopping point: end only when every numbered step below is done or genuinely blocked (write the blocker in worker_report.md). The coordinator verifies independently with harness/verify.py (do not edit it or tests/test_verify.py) and by re-testing your changes against real pages.
