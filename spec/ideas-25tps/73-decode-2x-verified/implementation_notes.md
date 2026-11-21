# 73 implementation notes

- 2026-11-21 spec written after the interview (answers in spec.md "User decisions"). Coordinator = Claude Opus,
  planning and verification only. Helpers = opencode `opencode/hy4-flash-free` (unlimited quota). Implementers =
  Sonnet subagents (W5 only, after GO and user confirmation).
- Baseline: 12.19 tok/s @ 10.7 GB, splash-chat EXPM=4950M shared pool, page-cache flags on
  (69 notes:383-388; `~/.kaplumba/bin/splash-chat:25-48,74`).
- opencode facts (measured 2026-11-21):
  - The `plan` agent refuses writes; read/grep/glob work.
  - 6 concurrent sessions grew the `opencode serve --service` process 540→678 MB, so ~25 MB per session.
  - `sandbox-exec` + `--standalone --auto --agent build` works: writes inside the allowed subpath succeed, others
    fail with "Operation not permitted", and exec of splash-chat/make returns 126.
  - A deny-then-allow subpath inside the denied tree works (the later allow wins).
- Do not touch pid 37385 (`opencode --dangerously-skip-permissions -c`), the user's own interactive session.
- 2026-11-21 W0 done (42 reports, `work/w0/`). Corrections to earlier planning numbers: τ = 2.055 tok/cycle
  (1377/670 cycles), not 1.95; MB/token at the shipped config = 472.6 (452 was the flags-OFF sweep); cycle 168.2
  ms; 971 MB read per cycle; unused prefetch 12.4% of reads; logical read rate 5.77 GB/s (page cache included).
- Calibration gap: the flags-OFF fit (14.76 + 0.2068·MB) under-predicts BASE by 27%; the page-cache L2 makes bytes
  cheaper (effective 0.142 ms/MB at BASE). The speed model must model the L2.
- Headline bound: Belady @2362 (74.2%) alone → ≈19.7 tok/s by the BASE-effective relation, so 2x needs more than
  replacement.
- hy4 quota: rolling account-level limit for all opencode free models after ~35 runs; cleared after ~90 min.
  hy4pool now detects "Free usage limit reached", requeues without spending a try, and backs off 180→900 s.
  Concurrency is not the limiter; total usage is. Plan waves at ≤30 jobs per window.
- Memory per helper: `opencode run` client ~150 MB (read) / ~500 MB (math, standalone); service grew to ~1.1 GB
  at 37 sessions; total ~6.4 GB at 37 concurrent.
