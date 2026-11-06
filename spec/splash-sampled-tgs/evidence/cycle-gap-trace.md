# Cycle gap trace (sampled decode, one run, read-only)

Run: ~/.kaplumba/scratch/bogus0/tr_1 (cand6 binary, 512 tokens, sampled).
Trace: tr_1/decode_trace.jsonl (SPLASH_DECODE_TRACE, per cycle). Status: tr_1/status-{before,after}.json.
Steady state: cycles 31-284 (n=254). Per-cycle values are means. Run tok/s 14.3 (trace on; not comparable to untraced runs).

## 1. Env vars that give timing
- SPLASH_DECODE_TRACE=<abs path> (model/DecodeTrace.hpp): one JSON line per verify cycle with command_wall_ns, gpu_command_span_ns, host_wait_ns, host_spin_gpu_ns, plus accept counts. No per-step times.
- SPLASH_EXPERT_SERVICE_TIMING=1 (model/ExpertServiceTiming.hpp, forced on by probe3.py): status JSON gets host_steps.{pickup,work,resume}_ms histograms (total, samples, p50/p95/max). Totals only, no timestamps.
- KAPLUMBA_GPU_PROFILE / SPLASH_GPU_PROFILE: no hits in runtime source. SERVICE_TIMING is the only other one.
- No per-step timeline exists. metal/MetalBackend.mm HostSteps::report() computes per-step GPU times internally, then sums them. longest() only appears in failure messages.
- SPLASH_EXPERT_DECODE_HOST_STEP_GPU defaults to awake (ExpertExecution.hpp:19), so the GPU spins through every host step.

## 2. Per-cycle budget (ms/cycle, steady state)
| Component | ms/cycle | Source |
|---|---|---|
| Wall (command_wall) | 121.7 | trace |
| GPU command span | 121.4 | trace |
| GPU compute (span minus spin) | 7.8 (p10-p90 6.7-9.3) | trace |
| Host reads (work) | 72.1 (2.0 p50, 8.2 p95 per step) | status delta, 20611 ms / 286 cycles |
| Handoff, pickup | 1.8 (0.04 ms/step) | status delta |
| Handoff, resume | 3.1 (0.06 ms/step) | status delta |
| Host window (host_wait) | 76.0 | trace |
| Spin GPU time | 113.6 | trace |
| Spin beyond host window | 37.6 (about 0.8 ms/step) | spin minus host_wait |
Steps per cycle: about 47.3 (13536 samples / 286 cycles).

## 3. Timeline per cycle
- (a) GPU compute: 7.8 ms. Draft model time is not separately timed in this trace. Any draft GPU work falls inside this 7.8 ms, if it runs on GPU.
- (b) SSD reads in flight with GPU waiting: 72.1 ms (work) inside the host window.
- (c) Handoff latency: 4.9 ms (pickup 1.8, resume 3.1).
- (d) Nothing happening: none seen as idle GPU. The 37.6 ms excess is GPU spin time that the host timestamps do not cover. The GPU is busy spinning there, so this is not an idle gap. Whether SSD reads are in flight during it is unknown. Those reads are not in the host window.
- (e) Draft: not separately measured.
Check: 7.8 + 72.1 + 4.9 + 37.6 = 122.4, against wall 121.7.

## 4. What the 39 ms is
- The 39 ms is the spin GPU time outside each host step's pickup-to-resume gap. It is about 0.8 ms per host step, so the cost is per handoff, not per byte.
- The sum of pickup, work and resume (77 ms) matches host_wait (76 ms). The host-step timestamps and the trace agree.
- The cause is not identified. Possible sources are spin buffer GPU start/stop latency or spin kernels overlapping the adjacent command buffers. The trace cannot separate these. Per-step GPU timestamps (spin start/end against before-end and after-start) would be needed, which means a diagnostic code change.
- Earlier estimate of ~39 ms unattributed holds. The new run gives 37.6.

## 5. Levers (estimates, not measured)
- Remove the spin excess: up to ~37 ms/cycle (about 30%). Test with SPLASH_EXPERT_DECODE_HOST_STEP_GPU=idle, interleaved A/B against awake. Idle may add GPU wake latency to pickup, so the net is unknown.
- Fewer host steps (batching): saves about 0.8 ms per step removed, up to ~37 ms if steps are merged. Needs the 48 per-layer read dependencies to merge, which may not be possible.
- Overlap reads across layers: the 72 ms of reads is the main cost. Earlier analysis puts SSD at 82% of 4.6 GB/s, so overlap alone gives about 16 tok/s at most. Cutting bytes (wasted ahead reads, 146 MB/cycle) is the bigger lever.
- Handoff pickup and resume (4.9 ms): small. Not worth targeting first.

## Caveats
- Tok/s 14.3 with trace on. The trace writes a JSON line per cycle; overhead not measured.
- Steady state drops 30 warm-up cycles. Wall per cycle varies widely (p10 76, p50 111, p90 174 ms), so the means are sensitive to which cycles are sampled.
- Single run. No spread measurement.
- No engine code was edited. No worktrees or harnesses were created.
