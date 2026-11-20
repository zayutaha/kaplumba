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
