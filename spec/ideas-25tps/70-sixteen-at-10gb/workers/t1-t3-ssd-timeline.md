# Assignment T1–T3 — SSD timeline trace, analysis, Phase 1 gate (R1/R2)

Goal: measure whether the SSD is idle during decode at the 10.7 GB config. If it is busy ≥90% of
decode wall, Phase 1 is KILLED (R2) and that verdict is written down.

## Read first
- Spec R1/R2/R3, plan Phase 1 step 1-2: /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/70-sixteen-at-10gb/
- Baseline config (do not change): splash-chat ENGINE_ENV, EXPM=4950M, shared pool, scenario `tg4`.
  Harness: /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/bench/run69.py
  (`python3 run69.py OUTDIR REPS --scen tg4 [--bin PATH] NAME:KEY=VAL;...`).
  Baseline evidence for comparison: .../69-ten-gb-no-loss/evidence/t9/tenGB/BASE_1/result.json (12.19 tok/s).

## T1 — trace (files: runtime/model/ExpertStore.cpp, runtime/model/SsdReaders.{cpp,hpp}, new BoundedTrace.hpp)
Add flag `SPLASH_SSD_TIMELINE=/path/to/file` (default off, no effect when unset). When set, record into a
bounded, lock-protected ring (fixed capacity, e.g. 1e6 events; overwrite oldest, never grow) and dump the
ring to the file at process exit:
- read event: `R <label> <issue_ns> <start_ns> <done_ns> <bytes> <demand|ahead>` where label identifies layer
  and expert (e.g. `L12:E34`). issue_ns = when the read was submitted to the reader pool, start_ns = when a
  reader thread actually began the I/O, done_ns = completion.
- layer event: `L <layer> <router_done_ns> <gpu_submit_ns> <gpu_done_ns> <rows>` (times in the same steady-clock
  nanosecond domain as reads). If a timestamp is unavailable, write 0 and document it; do NOT fabricate one.
- Header line `# SSD_TIMELINE v1`. Dump only the events from decode, not prefill, if that separation is cheap;
  otherwise dump all and tag prefill rows so the analysis can filter.
Thread-safety is mandatory: readers complete on pool threads. Keep flag-off hot-path cost at one predictable
branch (no allocation, no locks).

## T2 — offline analysis (new file bench/ssd_timeline.py)
Parse the trace and compute:
- SSD-busy % = union of [start_ns, done_ns] intervals / decode wall (report wall definition).
- idle gaps > 50 us with attributed cause: waiting for router (next read issue after router_done), waiting for
  GPU compute (GPU busy but no reads in flight), host sync (neither), using the L events.
- queue depth over time (max, median) and bytes total.
- Verify sum(idle) is within 5% of wall − busy; if not, print a warning and exit non-zero.
Test with a synthetic trace of known busy % (e.g. 2 intervals of 100 us in a 400 us wall → 50%) and record it.
Sabotage: delete all `done_ns` values from a copy of the synthetic trace and confirm the analyzer FAILS with a
diagnosable message; record that message in ./out/sabotage.txt and revert the sabotage.

## T3 — gate (no code)
Build your worktree with `make BUILD=build-wt-70-t1 -j<CPUS>`. Run TWO traced decode runs through gpujob at the
10.7 GB config (run69.py with `--bin <your build>/splash`, `SPLASH_SSD_TIMELINE=<out>/trace-N.log` added to the
arm's env), scenario tg4. Analyse both. Write `./out/R2-verdict.md` with: busy %, idle causes, tok/s, and
the verdict KILL Phase 1 (busy ≥90%) or KEEP (busy <90%). Label numbers MEASURED/DERIVED.

## Hard rules
- Bitwise-identical output with flag off (run a greedy ident check if cheap; at minimum verify flag-off code path
  is a single branch and no behaviour change). Unit-test the ring bounds (overflow overwrites oldest, no crash).
- No quantisation change, no memory increase, no Python in engine code, no new/external hardware ideas.
- Do not git add/commit. Stop when T1–T3 are done; report files changed, measured busy %, and the sabotage message.
