# Plan
- File: spec/ideas-25tps/bench_common/cxjob.py (python3 stdlib only), tests: spec/ideas-25tps/bench_common/test_cxjob.py (unittest).
- Worker started with subprocess.Popen(start_new_session=True, stdin=DEVNULL, stdout/stderr → worker.log); timeout → os.killpg SIGTERM, 10 s, SIGKILL.
- runner.log parsing: lines `HH:MM:SS <jobid>: start [...]` / `<jobid>: done rc=N`; job id begins with epoch-ms, use that for the window (start ≤ id-ms ≤ end).
- Usage doc at top of cxjob.py and in implementation_notes.md (exact coordinator commands).
- R1-R2 → T1; R3-R4 → T1; R5-R6 → T2; R7 → T2; acceptance → T3 (tests+sabotage), T4 (real smoke).
