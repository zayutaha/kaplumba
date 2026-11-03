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

- Does the demand-weighted per-layout table generalize to a held-out prompt?
  The allocation is derived from one 128-token trace; T4 must replay a second
  trace before acceptance.
- Does the 1-lane expert staging remain correct when the engine's configured
  batch width is 4? The profile will run the engine at width 1; the staging
  guard must reject a mismatch rather than under-stage a multi-lane request.
- Does 13.960 GB of reads overlap enough compute to reach 42? The compute
  envelope is 48.44 tok/s; 42 allows 4.8% overhead. The live run decides.
