# T0.6 offline two-tier replay handover

- Branch/worktree: `work/iq3-two-tier-replay` at
  `/private/tmp/kaplumba-two-tier-replay`, starting from Kaplumba HEAD
  `6ad56d2c`.
- Added `tools/iq3_two_tier_replay.rb` and its Minitest suite. Replay policy is
  per-block L1 LRU plus a global exclusive-victim L2 LRU. Each request starts
  with empty caches; for `--phase decode`, all phases of that same request warm
  cache state while only decode accesses are scored. `--request all` runs each
  request independently and reports each result plus summed counters.
- CLI requires explicit `--l1-slots`, `--l2-slots` and `--slot-bytes`; accepts
  `--request ID|all`, `--phase prefill|decode|all`, and an optional paired
  `--coverage`/`--precision` with deterministic `--seed`. Synthetic prediction
  mode samples next-cycle experts from the offline trace and false positives
  from that request/block's observed expert set. Results are labeled
  `synthetic_coverage_precision`; insufficient observed candidates are an
  error. There is no real-predictor input because no stable predictor-event
  schema is recorded in the evidence yet.
- Input uses the existing `IQ3TraceValidate` for JSONL/gzip footer, counts,
  limits and truncation. The replay additionally validates route begin/end
  pairing, request/block/cycle association, route demand counts, expert IDs,
  capacities and phase arguments. L2 hits are modeled as identity promotion;
  bytes are logical estimates, not copied or timed. There is no per-layout
  capacity, GPU/SSD timing, stage/repack traffic, deadline, or lease simulation.
- Tiny exact test covers L1 hit, L2 hit, SSD miss and both-tier eviction;
  separate tests cover zero L2, prefill warmup, request isolation, synthetic
  protection, fixed-seed determinism, malformed/truncated inputs, route-count
  mismatch, insufficient false-positive universe, CLI JSON and invalid options.
- Real-trace cross-check:
  `ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_two_tier_replay.rb spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz --l1-slots 60 --l2-slots 3500 --slot-bytes 2100000 --request 1 --phase decode`
  reproduced the saved isolated 60/3,500 row: 20,438 scored L1 misses,
  13,523 L2 hits, 6,915 SSD misses, 14,521,500,000 estimated SSD bytes.
- Synthetic smoke:
  same command with `--l2-slots 3584 --coverage 0.615 --precision 0.5475 --seed 42`
  ran deterministically and labeled the result synthetic (6,440 SSD misses /
  13,524,000,000 estimated bytes for request 1). This output is not a live T4
  measurement.
- Validation: Ruby syntax checks passed; test suite passed with 11 runs,
  57 assertions, 0 failures/errors. Fail-first: replaced the protected-victim
  search with unconditional LRU eviction. The protection test failed at the
  expected L2 hit (`Expected: 1; Actual: 0`). Restored the protection search;
  the full suite passed again. No model/GPU was used.
