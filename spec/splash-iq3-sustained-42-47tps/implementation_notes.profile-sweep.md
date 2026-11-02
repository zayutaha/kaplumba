# T0.3e — exact layout profile sweep

Worktree branch: `work/iq3-profile-sweep`  
Scope: exact layout-aware arena projection joined to the logical two-tier
replay. No model or GPU was used.

## Results

`tools/iq3_layout_bytes.rb` now exposes `IQ3LayoutBytes::Calculator#profile`
for arbitrary non-negative L2 capacities. The capacity distribution remains
the existing provisional largest-remainder allocation weighted by block count.
The computed exact arena sizes match the three recorded profiles:

| L2 slots | Exact arena bytes | Per-layout L2 distribution |
|---:|---:|---|
| 3,400 | 13,187,235,840 | 71, 638, 71, 992, 212, 1,062, 354 |
| 3,500 | 13,396,606,976 | 73, 656, 73, 1,021, 219, 1,094, 364 |
| 3,584 | 13,573,210,112 | 75, 672, 75, 1,045, 224, 1,120, 373 |

`tools/iq3_profile_sweep.rb` joins those arena and footprint projections to the
existing two-tier trace replay for configurable L2 capacities. It reports raw
proxy demand, demand normalized to 128 output tokens, required read rates and
optional projected rates. The replay's demand still uses a **uniform 2.1 MB
per-expert proxy**; it is not layout-sized payload accounting, measured SSD
traffic, or live throughput. Short or synthetic traces are labeled
`exploratory_projection`; same-process shadow-prediction replay is labeled as a
projection and explicitly remains insufficient for live acceptance.

## Commands and checks

```sh
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_layout_bytes_test.rb
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_profile_sweep_test.rb
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_trace_validate_test.rb
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_two_tier_replay_test.rb
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_bytes.rb
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_profile_sweep.rb
```

Focused results: layout sizing 5 runs / 42 assertions; profile sweep 7 runs /
48 assertions; trace validation 12 runs / 114 assertions; existing two-tier
replay 20 runs / 117 assertions. All passed after restoring each sabotage.

Fail-first checks:

- Added 1 byte to computed arena output: the exact profile test failed with
  expected `13187235840`, actual `13187235841`.
- Replaced the exploratory classification with `accepted`: the synthetic-label
  test failed, expected `exploratory_projection`, actual `accepted`.
- Disabled duplicate-capacity validation: the invalid-profile test failed on
  the duplicate list instead of accepting it.

All sabotages were reverted, then the focused tests passed again. The sweep
normalizes demand only when the caller supplies the number of outputs covered
by the trace (`--trace-output-tokens`); this count must be accurate. It does not
turn a short trace into sustained evidence.

No live predictor trace or 128-token evidence replay was run for this task; the
existing trace is retained for later exploratory comparison and is not needed
to validate the sizing API or sweep plumbing.
