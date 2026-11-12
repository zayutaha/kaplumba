# implementation notes (splash-ssd-stall-rootcause)

## Setup (2026-11-12)
- Worktree: ~/.kaplumba/dev/wt-ssd-stall, branch agent/ssd-stall, base c7cb5b0 (= agent/stack HEAD). Build: `make -j8` in that dir (own build/). Binary: build/splash.
- Harness: spec/splash-ssd-stall-rootcause/bench/ssd_run.py imports splash-stack-wins/bench/stack_ab.py and retargets ROOT/BINARY to the worktree. Usage: `python -I bench/ssd_run.py <arm> <reps> <outdir> [KEY=VAL ...]`. The harness takes /private/tmp/claude-501/kaplumba-disk.lock itself (lockf inside serve()). DO NOT wrap it in an outer lockf: the inner lockf deadlocks against the outer one (happened once; killed my own PIDs).
- Summarizer: bench/summarize.py <run_dir> computes deltas from status-before/after.

## Baseline stack run c_1 (sampled prose, 1024 tok, seed 42, arm c = packed + lookahead)
Raw: ~/.kaplumba/scratch/ssd-stall-out/c_1 (status-*.json, out.sse, server.log). Copy: evidence/c1-*.
- 14.16 tok/s, 72.3 s decode, 586 cycles (1.75 tok/cycle), 123 ms per cycle, ITL p50 77 ms, p95 148 ms.
- Bytes: 258.5 MB/token (demand 109 MB, speculative 149 MB). Speculative: 54% unused (82.0 GB wasted of 152.8 GB).
- Routed expert uses 460,872; resident hit 80.7%; demand loads 88,906; correct-but-late predictions 23,630.
- Exposed SSD wait: reader batch elapsed 39.0 s = 54% of decode wall = 66.5 ms of each 123 ms cycle; 1.39 ms per layer (48 layers, 5.6 demand reads per layer, 0.71 MB each).
- Demand task: queue 0.84 ms + service 1.09 ms ≈ 1.93 ms latency; 43% of demand latency is queueing.
- Speculative task: queue 1.45 ms, service 0.75 ms; 225k tasks.
- Reader concurrency (service time / wall) 4.7 of 8 readers (SPLASH_SSD_READERS=8 from BASE_ENV). Effective 3.66 GB/s average.

## Derived timeline (Q1, from counters, not per-read timestamps)
  per cycle 123 ms = ~57 ms GPU/CPU work + ~66 ms waiting for demand experts (48 serial layer waits of ~1.4 ms)
  Each layer: fan out ~5.6 reads of 0.7 MB, wait for the slowest, compute. Latency-chain shaped, not bandwidth-saturated (4.7 of 8 readers busy on average).

## Observations / hypotheses (not yet tested)
- H1 (Q2): demand waits are per-layer latency bound: one 0.7 MB read takes ~1.1 ms service, and a layer waits for its slowest. Predicts that more raw bandwidth alone (defrag) helps little, consistent with defrag 2x raw -> no tok/s gain.
- H2 (Q4/head-of-line): demand queue 0.84 ms is comparable to service. Speculative tasks (225k, queue 1.45 ms) may share the reader queue with demand. Test: speculative off (SPLASH_EXPERT_READ_AHEAD=off) and check whether demand queue time drops. NOT RUN.
- H3 (Q5): reader count. Test SPLASH_SSD_READERS=4 and 16 and see if demand latency changes. NOT RUN.
- Existing raw ceiling (~/.kaplumba/scratch/ssd-r20/results.md) was measured on the FRAGMENTED shard, before the defrag: 0.5-1.0 GB/s at 512 KB-1 MB QD4-8. The engine averages 3.66 GB/s, above that table, so that table does not describe the current file. Re-measure on the current file before using it. The 6.3-6.55 GB/s figure in spec.md is from the defragmented shard; source not re-checked here.

## Blocked
- Further model runs (T4 experiments) were denied by the auto-mode classifier ("Interfere with Workloads"). Not retried. The user needs to decide whether to allow more runs.
- No code change made to the engine; no trace flag added (T2 not started).

## Second pass (2026-11-12, user-approved runs)
- Probes (harness lock only, no outer lockf): readers4, specoff, readers16 — evidence/{readers4,specoff,readers16}-summary.txt and server logs.
- ssdbench on current experts.bin (lockf-serialized): 4.3-4.6 GB/s flat QD4-32, evidence/ssdbench-current.txt.
- Conclusion: aggregate rate and idle gaps dominate, not per-read latency or reader count. Full write-up: evidence/report.md.
- Deadlock gotcha: outer `lockf` around ssd_run.py deadlocks with the harness's inner lockf (same lock file). Never wrap.
- Partial runs from the deadlock were deleted.
