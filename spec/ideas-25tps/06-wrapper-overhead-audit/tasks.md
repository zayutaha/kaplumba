# tasks
- [x] T1 three-way timing, same prompt (300 tokens, nothink preset), ABAB x3: engine log / server HTTP client / splash-chat. Done 2026-11-13. Evidence: evidence/bench_http.py, evidence/serve.py, evidence/chat_r1.out
- [x] T2 attribute gap by component (timestamps). Result: wrapper gap is ~0.4 ms/token, inside noise. See implementation_notes.md
- [x] T3 fix: SKIPPED. No component above noise; the largest measurable item (HTTP/SSE/client, +0.4 ms/token) is far below the 1.5 tg/s (~6 ms/token) acceptance bar. No flag or branch created.
- [x] T4 commit notes + evidence; report tg/s before/after: no change to code, so no before/after pair. Measured medians recorded in implementation_notes.md
