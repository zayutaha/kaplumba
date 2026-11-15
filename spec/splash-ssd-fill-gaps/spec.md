# splash-ssd-fill-gaps — use the SSD headroom between 3.66 and ~4.8 GB/s

## Goal
Splash chat decode waits on expert SSD reads ~66 ms of each ~123 ms cycle while the engine
averages only 3.66 GB/s against a measured device ceiling of ~4.8 GB/s on `experts.bin`
(evidence: `spec/splash-ssd-stall-rootcause/evidence/report.md`, `ssdsweep-20261115.txt`).
The root-cause report found the gap is idle time between per-layer read bursts (queue drains),
not per-read latency or reader count. Raise sampled chat tg/s by keeping the disk busy.
Metric targeted: tg/s (sampled, recommended sampling). Secondary: effective GB/s, demand wait/cycle.

## Measured facts (do not re-derive)
- Device ceiling, F_NOCACHE, no model: 0.7 MB reads 4.4-4.5 GB/s at QD>=4; 8 MB 4.8; flat to 32 MB / QD32. QD1 0.7 MB = 2.3 GB/s.
- 6 GB/s is NOT reachable on this SSD (one 6.36 reading was page-cache contaminated). Do not target it.
- Engine: 3.66 GB/s with speculation, 2.27 off; readers 4/8/16 no change; spec bytes 54% unused.
- Demand queue 0.84 ms + service 1.09 ms; 5.6 demand reads/layer of ~0.7 MB.

## Non-goals / restrictions
- No memory increase (staging/arena/caches same size or smaller). Measure phys_footprint.
- Exactness: output token-identical under greedy vs baseline; no change to weights or math.
- No on-disk format rewrite in this spec (layout work is ideas-25tps/08).
- No reader-count tuning (already killed). No speculation-off.
- One model process at a time; use the disk lock harness; own worktree + build dir.

## Requirements
R1 Per-read trace (SPLASH_SSD_TRACE=1, off by default, zero cost when off): submit/start/end
   timestamps, bytes, demand vs speculative, layer. Produce a gap report: device-idle time per cycle,
   in-flight depth histogram.
R2 Using R1, identify where the queue drains (expected: between layer bursts / at verify boundaries).
R3 Implement the fix(es) the trace supports, behind env flags, defaulting off until accepted. Candidates
   in priority order: (a) demand-first priority — demand reads bypass queued speculative reads;
   (b) issue next layer(s)' predicted reads before the current layer's wait so in-flight depth never
   drops below ~4; (c) cap/trim speculative reads that are known-unused if they block demand.
R4 Greedy token-identity test: flag on vs off, identical tokens over >=256 tokens.
R5 ABAB (>=3 pairs, interleaved) 1024 sampled tokens, seed fixed, same prompt set as ssd-stall c_1.

## Acceptance criteria
- Keep a fix only if median tg/s >= +8% vs baseline in ABAB with spread reported, no memory increase,
  R4 passes. Then make it default in the stack binary.
- Otherwise write a kill with numbers (trace + ABAB) in implementation_notes.md.

## Open questions
None blocking. (splash-chat uses --kv-format int8; unchanged here, not introduced by this spec.)
