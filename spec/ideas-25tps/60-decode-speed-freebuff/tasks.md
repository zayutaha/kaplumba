# Tasks
- [x] T1 Decode ledger + ranked ideas (read-only, no builds). Output ideas.md. Done by freebuff (Slow model, session 2); keeper verified 6 path:line citations, ledger sums to 123.38 ms vs 123.41 wall, Idea 1 numbers match spec 48 t5g table. Commit: see git log for `spec/ideas-25tps/60: T1`.
- [x] T2 One microbenchmark/trace for the top idea via gpujob; add result to ideas.md. STOP. Done: trace (SPLASH_DECODE_SSD_TRACE, default off, in wt-60-fb uncommitted) on 135 steady cycles; disk busy 92% of the read window, so Idea 2 shrinks to ~5.5 ms/cycle. Two runs needed (first build traced 0 cycles, fixed in rebuild). gpujob logs 1794921639241-99536-fb60 (failed trace) and 1794923533525-27435-fb60 (result). Commit: see git log for `spec/ideas-25tps/60: T2`.
- [x] T3 (closed, no fix built) Read-throughput gap: in decode, the SSD delivers 2.96 GB/s at ≤4 reads in flight while ssdsweep shows 4.53 GB/s
  at QD4 for 704 KB reads (35% gap, T2). Find why (read sizes/alignment, F_NOCACHE, reader thread wakeups, per-read
  syscalls, page-cache copies, ordering) from code + one traced run; try at most 2 exact fixes behind a flag (default
  off); measure decode tok/s ABAB x5 (sampled, per project convention) and greedy identity x3. STOP and report.
- [x] T4 (gate 2 FAILED, not applied; see ideas.md T4 result, commit 58cf7d3f) (user approved 2026-11-17) Idea 1 / spec 48 arm C: turn the SSD chat-state cache tier off (--max-cache-disk 0)
  and give the freed qwen-state-staging bytes (~113-119 MB) to expert slots (floor 58 + extra -> ~4296 slots, spec 48
  evidence/tableC58.txt). Trade-off accepted by the user: returning to an older chat after using another one
  re-prefills instead of reloading from SSD; same-chat follow-ups unaffected. Gate: greedy identity x3, sampled decode
  tok/s ABAB x5 (expect ~+5%), footprint not higher, follow-up TTFT not slower. Then wire it into splash-chat's env.

## T3 status (keeper, 2026-11-17)
- Done: diagnosis + one extra traced run (gpujob 1794925019769-40591-fb60, AHEAD_READERS=2) + production-file sweep (gpujob 1794924485364-35659-fb60).
- Finding: the production experts file sweeps at 4.49 GB/s (704 KB QD4), the same as the bare sweep (4.53). The drive is shared with read-ahead; demand's 2.96 GB/s is a share of it. Not recoverable by scheduling.
- Not done: the two fixes (strict demand-first, reserved readers) were not built. Freebuff argued the AHEAD_READERS=2 run is the same experiment in aggregate (tok/s -4%, bytes +20%). No ABAB or greedy identity runs. Keeper decision: no further GPU spend on this gap.
- Idea 1 untouched (needs user OK).
