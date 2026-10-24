# T7a round-cost diagnostic

Date: 2026-10-24. Hardware: Apple M4 Pro, 20 GPU cores, 273 GB/s unified
memory. Checkpoint: verified `Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4` at
`65c895314393431c09050b2e04e250836b3a6eb4`. Commands and complete output:
[`round_costs-8k.log`](round_costs-8k.log) and
[`round_costs-16k.log`](round_costs-16k.log).

These are pinned resident-chain diagnostics, not the Qwen CLI or sustained
generation. The target verification rows use recorded-route, all-hit expert
banks. The 8k and 16k run each completed the same ignored test, including the
four-row MTP chain, five serial target rows, exact greedy/sampled controller,
rollback replay, and memory guard. They passed in 555.07 s and 563.16 s. Neither
run had tracing enabled or another model process active.

## Measured costs

All times are milliseconds. Target-row median/range uses the five actual,
all-hit serial target rows captured from the same run. `MTP depth 4` is the sum
of four causal draft rows, including each GPU wait and the measured host route,
expert read, bank-plan, and upload stages. Round component sums use the observed
first-row rejection and do not overlap stages.

| Context | Target row median (range) | MTP row 0 | MTP depth 4 | Sampled first-round component sum / tok/s | Greedy first-round component sum / tok/s |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 158.900 (157.815–160.695) | 25.353 | 95.502 | 185.612 / 5.388 | 255.434 / 3.915 |
| 16,384 | 158.478 (157.884–159.057) | 24.501 | 96.680 | 183.796 / 5.441 | 255.564 / 3.913 |

The sampled component sum uses one MTP row, one target row, and the controller:
the fixed-seed proposal was rejected, so one correction token was emitted. The
greedy component sum uses all four generated MTP rows, one target row, and the
controller; the first greedy proposal was rejected, also emitting one token.
These are single first-round observations from the diagnostic prefix, not a
sampled acceptance-rate estimate, natural-prose generation result, or speed
acceptance result. At the observed rejection, deeper target rows are discarded;
the reported target-row median is attribution only. The future 35 tok/s floor
remains open.

The untraced, all-hit target control was 158.495 ms at 8k and 159.964 ms at
16k. Exact sampler settings were temperature 0.7, top-p 0.80, top-k 20,
min-p 0, presence penalty 1.5, repetition penalty 1.0. The target and MTP
weight payloads were 3,275,735,012 B and 713,974,312 B. Request state was
483,529,360 B at 8k and 735,711,888 B at 16k; decode workspace was 3,750,144 B.
The MTP expert bank held 10 selected experts and allocated 12,482,048 B.
The all-hit target expert-bank collection allocated 2,833,058,304 B over 48
layers.

The highest `phys_footprint` sample in each raw log was 9,441,124,368 B at 8k
and 9,707,692,336 B at 16k, both below the active 18 GiB per-process guard.
This is the highest logged sample, not an independently measured continuous
peak. The guard remained active throughout each run.

## Interpretation and limitations

- A serial all-hit target token takes about 159 ms (~6.3 tok/s). The sampled
  first-round component sum is ~184–186 ms for one emitted correction token;
  the greedy four-draft first round is ~255 ms for one emitted correction.
  This implementation misses the 35 tok/s floor by a wide margin.
- The MTP row sum includes command-buffer waits and host route, bounded file
  read, bank planning, and upload. The per-stage breakdown is in the raw logs.
- The test harness intentionally runs cache discovery and exactness checks;
  its total test duration is not generation latency. `harness_wall_ms` fields
  include CPU assertions/copies and are excluded from the component sums.
- These controller outcomes are N=1 fixed-seed observations. No average
  acceptance yield or prose quality claim is inferred.
- The raw `T7a target_expert_banks` line prints `slots=24576`; that label is
  inaccurate because the initial logger used the configured `expert_count()`
  (512 × 48), not physical cache capacity. Source now logs
  `slot_map().capacity()` instead. The raw slot count must be ignored; its
  allocation byte figure and all timing/guard measurements are unaffected.
