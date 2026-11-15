# 42 ttft-gap — find and remove the 14-19 s stall before the first reply token
Source: ideas-25tps/41 notes (cap4, ~/.kaplumba/scratch/r38/cap4): a 127-token prompt had TTFT 17.8 s including a 14-19 s gap
after cycle 2. Metric: TTFT (secondary: no tg/s or memory regression). Earlier: ideas-25tps/29 saw 5.4 s TTFT for a 58-token
prompt as 200 separate prefill commands.
## Requirements
R1 Reproduce on the production launcher config (~/.kaplumba/bin/splash-chat env) with stock binary: TTFT for 3 prompt sizes
   (~60, ~130, ~500 tokens), 3 runs each, fresh server and warm server (second request). Is the gap there in production, or
   only with spec-38 capture/trace flags on? Record where (prefill vs first decode cycle) with timestamps.
R2 Attribute the gap: SSD reads (bytes, rate), GPU commands, host waits, page faults, lock/spin, warmup/compile (Metal
   pipeline creation), model/cache load, swap. Use existing traces (SPLASH_SSD_TRACE, CYC/SPIN stamps, KAPLUMBA/ SPLASH GPU
   profilers), `vm_stat`/`sysctl vm.swapusage` deltas, and `sample <pid>` during the gap.
R3 Fix the cause behind an env flag (or launcher change); exactness unchanged; memory not up.
R4 Verify: TTFT before/after interleaved (ABAB >=3 per prompt size), tg/s unchanged within spread, greedy identity, footprint.
## Acceptance
Keep if TTFT drops clearly (non-overlapping ranges) without tg/s/memory regression; deploy with backups. If R1 shows the gap is
a capture/trace artifact only, write that up and measure real production TTFT anyway; look for the next-largest TTFT cost.
