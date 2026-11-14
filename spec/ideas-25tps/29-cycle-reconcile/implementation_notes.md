# implementation notes

## Handover (for a fresh session)
- Engine worktree: `~/.kaplumba/dev/wt-rc29`, branch `agent/rc29`, commit `2eed4b6`. Its common git dir is `~/.kaplumba/dev/splash-exact/.git` (not the kaplumba repo). Build: `cd ~/.kaplumba/dev/wt-rc29 && make -j8 build/splash` (~26 s incremental, ~2 min clean). Binary: `~/.kaplumba/dev/wt-rc29/build/splash`.
- Harness: `~/.kaplumba/dev/rc29-harness` (outside the repo; it is Python, which the project forbids inside the repo). Driver: `python3 rc29_run.py <label> <port> 1200`. It starts the engine with `splash_rc29.ENGINE_ENV` and the `--binary` from wt-rc29, then streams one fixed prompt with nothink sampling. Trace flags are NOT in ENGINE_ENV; export `SPLASH_TAIL_TRACE=1 SPLASH_BLOCK_TRACE=1 SPLASH_READ_TRACE=1` in the calling shell (start_server inherits os.environ). Use a dedicated port (18931) so an existing server is not reused.
- Per-op attribution: also export `SPLASH_GPU_OP_TIMES=1 SPLASH_GPU_OP_TIMES_FILE=<path>`. Not for tg/s: it adds sampling overhead.
- Analysis: `awk -v from=<line of "Started ·"> -v to=<line of "Done ·"> -f analysis/cmds.awk server.log > cmds.tsv`, then `analysis/stats.sh cmds.tsv`. The window matters: the log also holds warm-up and idle-replay cycles before the request.

## Decisions and divergences from the plan
- The plan said "add stamps for drafter/accept/inter-cycle". Accept is already covered by the finalize marks and CYC. The inter-cycle gap is the existing TAIL gap_ms. The drafter cannot be stamped separately: in unconstrained decode it is the same command as verify (Runtime.cpp ~3990-4052, one `commandGraph`). Only ConstrainedDecodeTicket splits the draft into its own command. So the drafter stays inside the kernel bucket. Not fixed in this spec.
- Added SPIN stamp after the spec's list because the first analysis showed GPU span >> host window, and spin per command was needed to explain it. Spin is not stored in `CommandTiming` output, only in hostSteps->report().
- Two runs of the production config: B and D (both traced). C is untraced for tg/s. E is op-timer attribution only.

## Measurements
- Request window in run B: lines 53547-127013 of the server log (Started to Done). Warm-up cycles before "Started" are excluded.
- 200 prefill commands per request (58-token prompt, span sum 5.3 s). That is the whole 5.4 s TTFT. Each prefill command is a separate Metal command; their gap_ms is cumulative since the last decode finalize, so prefill gaps are not per-command.
- First decode cycle: gap 7.01 s (includes prefill), excluded from per-cycle stats, reported separately.
- Trace overhead: runs B and D average 15.29 tg/s; untraced C 15.48 (client). About 1%. Run-to-run spread on the same binary: 15.18 to 15.48.
- Closure: pickup+work+signal equals SPIN host_wait_ms exactly (80.21 = 80.21 ms per cycle over the run, checked on sums). Engine gap plus command span plus finalize equals the measured cycle wall to 0.03 ms.

## Negative results / dead ends
- First attempt (run A, pilot, older binary without SPIN): run is valid, but its per-command table was built with the same parser. Its request window gave 624 decode cycles, tau 1.92 and client tg/s 15.32 (B: 15.23). Kept in `~/.kaplumba/dev/rc29-harness/runs/pilot-old-binary/`, not committed.
- Client-side clock vs engine clock: Python monotonic_ns (~3e10 ns) and engine steady_clock (~1.35e15 ns) are not on the same base. Client and engine timelines were compared by duration only.
- Spin > host window: 115.6 ms spin vs 80.1 ms host window per cycle. Cannot both be inside the host windows. Open item, see reconcile.md section 4.
- The server's "2.1 tok/cycle" does not match the engine's CYC count (1.88 to 1.95). Not resolved; the server counts cycles differently.

## Invariants
- One Metal command per unconstrained decode cycle: finish() calls finalizeDecode (Runtime.cpp ~3090-3152), which prints the TAIL finalize marks and now CYC.
- Each decode cycle has exactly one submit, one cmd_done and one finalize_end. Prefill commands have submit and cmd_done without finalize_end.
