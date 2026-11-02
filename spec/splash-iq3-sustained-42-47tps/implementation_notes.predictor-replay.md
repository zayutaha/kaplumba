# Handover — actual shadow-prediction replay

Worktree: `/private/tmp/kaplumba-predictor-replay`, branch
`work/iq3-predictor-replay`, based on `145d70bb`.

## Implementation

`tools/iq3_two_tier_replay.rb` now accepts `--moe-routes PATH` to evaluate the
real `shadow_prediction` events embedded in an ExpertSlotTrace. Synthetic
`--coverage`/`--precision` remains available and is still labeled
`synthetic_coverage_precision`; it cannot be combined with actual mode.

Source schema checked against Splash `runtime/model/ExpertStore.cpp`:
`shadow_prediction` contains `source_route`, `producer_block`, `demand_block`,
`rows`, `verify_rows`, `row_contexts` (`[request,cycle,lane,position]`),
`candidates` (one expert list per row), and the outer `timestamp_ns`. The target
MoE trace record is `type=routes` from `runtime/ops/MoeTrace.hpp`, with
`number`, `timestamp_ns`, `block`, `phase`, `rows`, `experts`, `top_k`,
`shared_slices`, `verify_rows`, `selected`, and `row_contexts`.

The join is strict:

- `source_route` must resolve to a slot `route_begin` for the same request,
  producer block and cycle; source route row count and timestamp must agree.
- Each prediction must cover one request/cycle scope. Mixed scopes and multiple
  predictions for one request/cycle/target block fail as ambiguous because
  ExpertSlotTrace demand events only carry route-level request/cycle fields.
- Prediction joins to exactly one decode MoE target route by demand block and
  the complete ordered `row_contexts` tuples. `verify_rows` must match and the
  target route timestamp must be later than the prediction timestamp.
- The target slot route must exist, have timestamped demand after the
  prediction, and its unique expert set must equal the active dynamic expert
  set in the MoE route. Shared experts are excluded; inactive verify rows are
  excluded.
- Actual recall/precision are reported per active row/expert pair, not
  byte-weighted. Candidate protection becomes visible only after its recorded
  prediction timestamp.

## Verification

Commands and results:

```text
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_two_tier_replay.rb
Syntax OK
ruby -c spec/splash-iq3-sustained-42-47tps/test/iq3_two_tier_replay_test.rb
Syntax OK
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_two_tier_replay_test.rb
20 runs, 117 assertions, 0 failures, 0 errors, 0 skips
ruby -e 'Dir["spec/splash-iq3-sustained-42-47tps/test/*_test.rb"].sort.each { |path| require File.expand_path(path) }'
51 runs, 332 assertions, 0 failures, 0 errors, 0 skips
```

Fail-first sabotage: changed both target-route index and prediction lookup to
omit the cycle component of row identity. Ran:

```text
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_two_tier_replay_test.rb --name test_actual_join_rejects_missing_target_duplicate_and_wrong_cycle
```

Observed failure (expected):
`IQ3TwoTierReplay::ReplayError expected but nothing was raised.` The cycle
association test therefore detects the sabotaged join. Restored the exact tool
file and reran syntax plus the 19-test replay suite successfully.

## Limits

- No captured real `shadow_prediction` trace was available here; actual mode is
  exercised by synthetic JSONL fixtures using the source-defined event shapes.
- ExpertSlotTrace's begin marker has no PID, while the MoE route trace has one.
  The replay therefore cannot prove the two files came from the same process;
  it requires exact row identities, source-route linkage, route demand equality
  and causal timestamps instead. A future trace-format change should add a
  shared run ID/PID to both headers.
- Row batches spanning requests or cycles are rejected instead of being
  partitioned heuristically. The current cache demand records do not provide
  per-row expert attribution for such batches.
- This is a logical cache replay. It does not measure SSD bandwidth, staging or
  GPU repack, overlap, leases, memory footprint, or live decode throughput.
