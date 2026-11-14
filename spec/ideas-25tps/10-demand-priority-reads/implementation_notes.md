# implementation notes: 10-demand-priority-reads

Engine commit: `351a843` on branch `agent/dp10` (worktree `~/.kaplumba/dev/wt-dp10`, own `build/`). Base `61474c7` (agent/stack).
Harness: `~/.kaplumba/dev/dp10-harness` (`splash_dp10.py`, `dp10_run.py`, `abab.sh`, `pct.sh`). Evidence: `evidence/summary.txt`, `evidence/pct.sh`.

## Build and run
- `cd ~/.kaplumba/dev/wt-dp10 && make -j8 build/splash` (about 30 s incremental, 2 min cold).
- One run: `~/.kaplumba/splash-runtime/.venv/bin/python ~/.kaplumba/dev/dp10-harness/dp10_run.py <label> 18831 sampled 1400 prompt-long.txt <reply_out> [KEY=VAL ...]`. KEY=VAL overrides ENGINE_ENV for that run only (e.g. `SPLASH_EXPERT_READ_AHEAD=off`).
- Production sampler = the `nothink` preset (temp 0.7, top_p 0.8, top_k 20, presence 1.5). `greedy` = temp 0.
- Latency log: `SPLASH_DEMAND_LATENCY_FILE=<path>` (default off). Lines `wall_ns queue_ns ahead_wait_ns`, one per MoE stage demand batch. The runner prints `MARK <bytes>`; decode samples are everything after that byte offset (load and warm-up samples come before it, roughly 15-18k lines).
- Each load takes about 37 s; a 1400-token reply takes about 100-110 s at this box's current state.

## T1 (done): demand latency with speculation on vs off
Code: `runtime/model/DemandReadLatency.hpp` (new), `runtime/model/ExpertStore.cpp` in `Impl::stage()` around the stage's demand batch: `startScheduled` at ~L1838 (issue time), and the record after `finish` and retry, just before `demand->timing()`. The ahead-wait column times the existing `deferred` loop, which waits for in-flight speculative pieces of routed experts (SPLASH_EXPERT_DEFER_AHEAD_WAIT=1, which is on in production).

Decode-phase results, 1400 sampled tokens, same prompt (`evidence/summary.txt`):

| arm | stages | wall p50 | wall p90 | wall p99 | mean queue/task | mean ahead-wait/stage |
|---|---|---|---|---|---|---|
| speculation on (baseline) | 39267 | 967 us | 3502 us | 10373 us | 184 us | 324 us |
| speculation off (`off`) | 37107 | 1436 us | 4193 us | 9024 us | 343 us | 0 |

Split for speculation on:
- stages with no ahead-wait (20035): p50 490 us, mean 1135 us
- stages that waited on in-flight speculative pieces (19232, 49%): p50 1647 us, mean 2114 us, mean wait 661 us each
- the ahead-wait is about 12.7 s of about 100 s decode, roughly 12%

Reading: speculation makes demand p50 lower (it prefetches), so "speculation hurts demand" is not supported. The head-of-line cost is real and it is the in-flight wait, not queue order.

Tokens/s in these single runs (not the metric for T1): on 13.6, 14.0, 13.7; off 11.8, 12.1, 12.5 (same session, box busy).

## T2 (killed, no behaviour change): priority bypass and cancel-on-pass
Why no candidate was built. Existing code already does what the spec proposes, and what is left cannot be removed under the restrictions:
1. Demand is admitted before speculative work. `SsdReaders::ScheduledPriorityOrder` (`runtime/model/SsdReaders.hpp`) orders Demand before Speculative, then by deadline, then FIFO. A queued speculative piece never delays a demand admission.
2. Cancel-on-route exists. In `stage()` (`ExpertStore.cpp` ~L1760), when demand routes an expert, its queued speculative pieces that have not been admitted are removed with `readers->cancelScheduled`.
3. The remaining wait is on pieces already in flight. The code states they "cannot be interrupted safely" (`ExpertStore.cpp` ~L1758). Their bytes are needed by the step anyway, so reordering priorities cannot shorten them: the drive reads the same bytes either way.
4. A bypass (issue a fresh demand read for a routed expert whose speculative piece is in flight) needs a second staging place for that expert. That is extra resident memory, which the restrictions forbid ("no memory increase").
5. Reader count was already ruled out (spec restrictions: "no reader-count change (dead)").

Inference (not measured): the wait is bandwidth-bound on the in-flight bytes, so only fewer or earlier speculative bytes would shrink it. That is a prefetch-timing question for another spec, not a priority question.

Kill: acceptance "demand p50 -20% and tg/s >= +4%" was not attempted in code because no candidate satisfies the restrictions. Written kill with the histogram above, per the acceptance clause.

## T3 (instrumentation overhead A/B, not a candidate)
- Greedy identity, instrumented binary, log off (gA) vs log on (gB), 1400 tokens: replies byte-identical (6500 bytes each, `cmp` equal). PASS.
- ABAB x3, sampled, 1400 tokens, A = no log, B = log on, same binary:

| pair | A tok/s | B tok/s |
|---|---|---|
| 1 | 14.7 | 14.9 |
| 2 | 14.9 | 14.9 |
| 3 | 15.3 | 14.6 |
| median | 14.9 | 14.9 |
| spread | 14.7-15.3 (0.6) | 14.6-14.9 (0.3) |

Median delta 0.0 tok/s (0%), within spread. The logging does not measurably slow decode.
- Baseline note: this box ran at about 14.9 tok/s, not the 17.7 in the task brief. Thermal state moved from nominal to fair during the session. Treat absolute numbers from this session as lower than the brief's baseline; only the A/B deltas are comparable.

## Lessons / gotchas
- Monitor-based waiting returns quickly, so polling with many short calls wastes turns. For a 2-minute model run, use one long foreground call (`run_in_background: true` plus a single wait) rather than repeated checks.
- `dp10_run.py` prints `MARK` before the chat call. Use it to slice decode samples from the latency log. Do not assume a fixed byte offset.
- The `lockf -t 0` in the harness exits 75 at once when another model process holds the lock. In this session no exit 75 occurred because runs were sequential.
- Cleanup: the worktree `~/.kaplumba/dev/wt-dp10` is removed at the end of the task; branch `agent/dp10` keeps commit `351a843`.
