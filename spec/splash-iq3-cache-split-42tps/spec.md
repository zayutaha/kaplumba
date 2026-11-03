# Splash IQ3_S: 40-slot L1 / 4,376-slot layout-aware L2 for 42 tok/s

Status: **draft 1 — implementation authorized by the user ("new spec for this
after that implement it"). 42.0 is the target; 47 is out of scope.**

Parent: [`../splash-iq3-sustained-42-47tps/`](../splash-iq3-sustained-42-47tps/).

Date: 2026-11-03.

## Goal

Reach a **sustained 42.0 tok/s** on the pinned IQ3_S target and DFlash draft on
the 24 GiB M4 Pro using only the internal SSD, by fixing the one thing the
parent spec never optimized: the division of the expert cache between per-block
L1 slots and the global L2.

The exact replay at the **same 13,187,235,840 B arena** that the parent already
priced shows:

| Allocation | L2 slots | Exact demand / 128 outputs |
|---|---:|---:|
| 60 L1 / 3,400 L2 block-weighted (parent) | 3,400 | 15.020 GB |
| 40 L1 / 4,376 L2 demand-weighted | 4,376 | **13.960 GB** |
| 42 tok/s budget at 4.8 GB/s | — | **14.63 GB** |

The split and the per-layout assignment, not more cache, move demand from
2.7% **over** budget to 4.6% **under** it. The arena bytes are unchanged, so
the parent's memory projection (1.026 GB over the 17.5 GiB cap after the
assumed prefill release) is the only remaining memory problem.

That 1.026 GB is closable with allocations the single-user product does not
need: expert staging sized for four lanes, four lanes of state, an almost
unused 280 MB PLE row cache, and 119 MB of state staging. The savings total
about 1.26 GB.

## Non-goals / restrictions

- **No 47 tok/s claim.** 47 needs about 13.07 GB of demand; this profile does
  not provide it. The 42 floor only.
- **No 50 tok/s.** The parent's 50 target stays retired.
- **No quality loss.** Greedy IDs must match the same INT8-KV target-only
  reference; cache and allocation changes are output-neutral.
- **No re-quantization, no KV quantization beyond the parent's INT8 override,
  no router changes, no n-gram shard load.**
- **No multi-user sizing.** Single-user chat only; four-lane buffers are not
  required for acceptance.
- **No burst acceptance.** Native `/status` over ≥1,024 generated tokens,
  rolling 256-token windows, plus a 4,096-token burn in the primary cell.
- **No hidden memory.** The live 18 GiB guard stays active; OS
  `phys_footprint` ≤17.5 GiB; zero swap growth; one model process at a time.
- **No speculative-prefetch waste.** The 4.6% byte margin is not a licence to
  burn bytes; speculative reads are capped or off for the scored profile.

## Requirements

### R1 — Split and allocation

L1 is 40 slots per block (1,920 total). L2 is a global, per-layout pool of
4,376 slots with the demand-weighted per-layout table
`[42, 778, 129, 1,435, 303, 1,225, 464]` for layouts
`[1, 9, 1, 14, 3, 15, 5]` blocks. L1 and L2 are policy tiers over one arena per
layout; an L2 hit must not copy the 2.1 MB payload. The exact arena must equal
13,187,055,616 B ± one 16 KiB alignment unit.

### R2 — Demand

The exact replay of the paired 128-token trace at that allocation must stay at
or below **13.960 GB** per 128 decode outputs (±2% for a re-run), and the
block-weighted control at the same bytes must reproduce **15.020 GB**. A
held-out or longer trace must be replayed before acceptance; the 7.05%
layout-aware gain is in-sample until then.

### R3 — Memory headroom

At max context, after the measured prefill release, the projection must be at
or below **18,790,481,920 B** with the live 18 GiB guard active. The savings
must be physical allocations, not budget reserves:

| Item | Current | Profile | Saving |
|---|---:|---:|---:|
| Expert staging | 880,803,840 | 220,200,960 (1 lane) | 660,602,880 |
| Lane state | 276,496,384 | 69,124,096 (1 lane) | 207,372,288 |
| PLE row cache | 280,241,046 | ≤16,777,216 | ≥263,463,830 |
| State staging | 118,751,232 | lazy/chunked | 118,751,232 |

The +200 MB max-context estimate in the parent is not added again: the matched
17,287,516,552 B run already had 256 KV pages (8,192 tokens) allocated.

### R4 — Exactness

The L1 split, L2 table and memory changes must leave emitted greedy IDs
unchanged. Fail-first tests must show that changing L2 capacity or injecting a
wrong slot map changes no output token, and that the cache still returns the
exact expert bytes.

### R5 — Measurement

The primary clock is native `/status` `decode_output_tokens / decode_wall_ms`,
TTFT excluded. C0 is 128 prompt + ≥1,024 generation; acceptance is the median
of three runs ≥42.0, every run ≥41.5, no rolling 256-token window below 90% of
the run median, plus a 4,096-token burn. Report footprint, swap, I/O, thermal
state and cold/warm.

## Acceptance criteria

1. The exact arena is 13,187,055,616 B and the replay is ≤13.960 GB.
2. A held-out/longer trace reproduces the demand target or the spec reports the
   measured shortfall and does not claim 42.
3. Live C0 median ≥42.0, every run ≥41.5, windows stable; 4,096-token burn
   ≥42.0.
4. Greedy IDs identical to the target-only reference; fail-first cache tests
   pass.
5. Every run: `phys_footprint` ≤17.5 GiB, guard active, zero swap growth, one
   model process.
6. Speculative unused bytes ≤0.6 GB per 128 outputs, or prefetch off.
7. Raw evidence, commands and a clean commit.

## Open questions

- ~~Does the demand-weighted per-layout table generalize to a held-out prompt?~~
  Closed by measurement: the table is immaterial because the decode wall is GPU
  time, not read bytes.
- ~~Does the 1-lane expert staging remain correct when width is 4?~~ Closed:
  A/B at the same charged bytes gives 9.53 t/s at one lane vs 8.98 at four.
- ~~Does 13.960 GB of reads overlap enough compute to reach 42?~~ Closed: yes,
  the reads already overlap almost entirely (57 ms of 13.9 s outside the GPU),
  and the GPU itself is 108 ms/token.

## Measured outcome (2026-11-03): the goal is refuted

A live 128-output screen (`evidence/t6-baseline-20261103/`) measured **9.53
tok/s**, with **decode wall 13,897 ms and GPU 13,874 ms**: 99.6% of the wall is
the GPU. Three identical requests in one process gave 9.53 / 9.54 / 9.47 tok/s
and 30.2 / 29.9 / 28.9 GB of demand reads, so there is no cache warm-up to
exploit. The measured hit rate is 70.0% at 4,385 slots where the offline replay
implied ~89%; that optimism is what made 42 tok/s look reachable.

Consequences for this spec's acceptance criteria:

1. **Requirement 4 (live C0 ≥42.0) is not achievable by this design** and is
   withdrawn. Criterion 3 is formally unmet.
2. The per-layout table can be made valid (512-slot floor for every layout,
   `1298,916,1435,731,945,512,512`, 13.185 GB) but it is neither admissible
   against the 2.874 GB governor headroom nor material: a perfect cache leaves
   the rate at ~9.2 tok/s.
3. The remaining gap to 42 is target-forward time — 108 ms/token versus the
   23.8 ms/token that 42 requires — a kernel/execution problem (verify width,
   draft acceptance, per-block load serialization), not a cache-split problem.

This spec is therefore closed as **measured negative on its own goal**, with
the T1 staging win (one lane, 220.2 MB, +6%) retained and the growth-formula and
force-load fixes kept.
