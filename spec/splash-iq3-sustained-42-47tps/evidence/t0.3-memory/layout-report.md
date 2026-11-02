# T0.3b — Exact arena sizing and physical-savings inventory

Date: 2026-11-02. This is an offline source/accounting audit; no model or GPU
was used.

## Source and method

The calculator uses Splash source commit
`a26a4184a91ebd3d992ebe801f81039880fc3086`, including `arenaBytes` geometry in
`runtime/model/ExpertStore.cpp:270-302`, quantized plane sizes in
`runtime/metal/abi/QuantFormat.h:80-124,149-195`, and 16 KiB weight alignment
from `runtime/model/WeightLayout.hpp:18-24`. The input records the current
per-layout block counts and status arena sizes, then apportions the requested
L2 slot count across layouts by block count with largest remainder. This is an
explicit provisional distribution; it is not optimized for route frequency.

Command:

```sh
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_bytes.rb \
  > spec/splash-iq3-sustained-42-47tps/evidence/t0.3-memory/layout-report.json
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_layout_bytes_test.rb
```

The calculator reproduces the observed current arena exactly: **8,669,642,752
B**. The exact 60-slot-per-block L1 arena is **6,047,514,624 B**.

## Exact target arena sizes

Layout order is the seven format triples in `layout-inputs.json`, with block
counts `[1, 9, 1, 14, 3, 15, 5]`.

| Profile | L2 slots by layout | Total arena bytes | Arena GB | Delta from current arena |
|---|---|---:|---:|---:|
| 60/3,400 | `[71,638,71,992,212,1062,354]` | 13,187,235,840 | 13.187 | +4,517,593,088 |
| 60/3,500 | `[73,656,73,1021,219,1094,364]` | 13,396,606,976 | 13.397 | +4,726,964,224 |
| 60/3,584 | `[75,672,75,1045,224,1120,373]` | 13,573,210,112 | 13.573 | +4,903,567,360 |

## First-order process projection

Starting from the matched 9,200 MiB run (`phys_footprint` 17,287,516,552 B),
the projection replaces only the measured current arena with the exact target
arena, assumes the full 1,988,165,632 B prefill scratch is released, leaves the
other allocations unchanged, and adds the unverified 200,000,000 B max-context
KV/state estimate. `target_weights_bytes` already includes the expert store and
is not added again.

The current engine startup hard budget is 17,995,923,456 B. Existing evidence
shows a 10,500 MiB startup refused at that budget with a 952,868,632 B deficit.
The phase-aware 18.75 GB decode cap is only proposed; these candidate profiles
have not been implemented or admitted by a new `MemoryPlan`. No startup pass is
inferred from this offline calculator.

| Profile | After assumed prefill release | At estimated max context | Excess over 17.5 GiB OS cap | Excess over proposed 18.75 GB decode cap after release |
|---|---:|---:|---:|---:|
| 60/3,400 | 19,816,944,008 B | 20,016,944,008 B | 1,226,462,088 B | 1,066,944,008 B |
| 60/3,500 | 20,026,315,144 B | 20,226,315,144 B | 1,435,833,224 B | 1,276,315,144 B |
| 60/3,584 | 20,202,918,280 B | 20,402,918,280 B | 1,612,436,360 B | 1,452,918,280 B |

These are projections, not live peaks. They already fail the OS cap after the
assumed prefill release; adding the estimated context growth makes the gap
larger. The projected max-context figures also exceed the live 19,327,352,832 B
guard by 689,591,176 B, 898,962,312 B and 1,075,565,448 B respectively.

## Physical-savings inventory

| Candidate | Bytes | Current ownership/use | Finding |
|---|---:|---|---|
| Pipeline reserve | 268,435,456 | `MemoryPlan` accounting bound | Not a buffer; cannot be freed. |
| Runtime overhead reserve | 536,870,912 | `MemoryPlan` accounting bound | Not a buffer; cannot be freed. |
| Qwen state staging | 118,751,232 | Used for state-file writes | No safe release path established. |
| ExpertStore staging | 880,803,840 | Read/repack staging for expert misses | Live operational storage. Reducing it would change read batching and needs separate throughput and correctness evidence; even freeing all of it would not close the smallest projected max-context gap. |
| Shared prefill scratch | 1,988,165,632 | Persistent buffers and views used for later prompts | Real allocation, but no safe release/restore lifecycle exists. Even assuming all of it is released leaves all three profiles over budget. |

No currently identified, safely releasable allocation closes the projected
1.226–1.612 GB max-context gap. Therefore **none of the 3,400/3,500/3,584
profiles is memory-approved**. Memory-dependent cache implementation must wait
for a smaller/replayed cache profile or a demonstrated physical-allocation
change. This is a negative gate result, not a speed result.

## Tests and fail-first check

```sh
ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_bytes.rb
ruby spec/splash-iq3-sustained-42-47tps/test/iq3_layout_bytes_test.rb
```

The suite passed with **3 runs, 24 assertions**. Fail-first: the expected
3,400-profile arena was deliberately increased by one byte. The test failed
with `Expected: 13187235841 / Actual: 13187235840`; restoring the expected value
returned the suite to green. The test checks current-status reconciliation,
all three exact profiles/distributions and the matched-footprint projections.
