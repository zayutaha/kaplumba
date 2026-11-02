# Splash IQ3_S: sustained 42 tok/s floor, 47 tok/s target

Status: **draft 5 — measured baseline recorded (7.8 tok/s, 518 MiB/token of
expert reads); the targets are a byte-budget problem, closed by cutting bytes
per output token (outputs/cycle, cache size, prefetch retention, grouping).**
Not implementation-approved until the user signs off and the Stage 0
device/memory gates pass.

Date: 2026-11-02.

Parent: [`../splash-iq3-expert-prefetch-50tps/`](../splash-iq3-expert-prefetch-50tps/).

External reviews: [`reviews/codex-terra.md`](reviews/codex-terra.md) and
[`reviews/agy-gemini-3.8-flash.md`](reviews/agy-gemini-3.8-flash.md).

This specification **supersedes the 50.0 tok/s acceptance target** in the parent
spec's R8. It does **not** relax the parent's correctness, exactness, memory,
one-model-process, evidence or reproducibility rules. The 50 tok/s goal remains
out of scope; no result in this spec may be described as 50 tok/s.

## Goal

On the existing 24 GiB M4 Pro, using only its internal Apple AP0512Z SSD, run the
pinned IQ3_S target and DFlash draft and achieve:

- a **hard floor of 42.0 tok/s** in every tested context and sampling mode,
  measured over **at least 1,024 generated tokens**, plus a 4,096-token
  continuous burn in the primary cells; and
- a **target of 47.0 tok/s** for the primary short/medium-context cells and the
  median of all acceptance cells,

with exact output, INT8 KV, FP32 recurrent state, a live 18 GiB process guard, a
total model-attributable OS `phys_footprint` of at most **17.5 GiB**, zero host
swap growth, and exactly one model process at a time. Results must be
**sustained**, not burst-only: 128-token screens are gates, never acceptance.

**Neither target is established by the current evidence.** The measured device,
memory profile and real predictor must pass their gates. 42 is the intended
release floor; 47 is the conditional target. If 42's gates fail, report it as
blocked with the measured reason rather than claiming a release result.

## Review corrections (2026-11-02)

The Terra (Codex) and Gemini 3.8 Flash reviews found these P0 issues; this
draft incorporates them:

1. The 12.82 GB row was **90% coverage / 80% precision**, not 80/70. The actual
   80/70 replay at 3,584 slots is 12.944 GB; the 3,500-slot 80/70 replay is
   13.862 GB = 46.17 tok/s at 5 GB/s and **does not reach 47**. The 3,500 +
   80/70 route is withdrawn.
2. A 4.85 GB/s gate with the 3,400-slot profile leaves only 0.35% headroom for
   42, and fails 47. The gate is now a profile/rate ladder, and 47 requires
   5.05 GB/s with the real T4, or 4.90 GB/s with a real 80/70 predictor.
3. The engine's startup `hard_budget_bytes` is **17.996 GB**, not 18 GiB. The
   10,500 MiB startup refusal is confirmed; proposed cache profiles must be
   validated against the complete footprint, in separate prefill and decode
   phases, with a proposed 18.75 GB decode-plan cap and the OS cap still active.
4. The 8,192-prompt + 1,024-generation cell would exceed the 8,192-token total
   context limit. C3 is now **7,168 prompt + 1,024 generation = 8,192 total**;
   a separate 8,192-prompt + 1-token run measures max prefill/KV only.
5. The lookahead replay samples actual next-cycle routes and invents false
   positives; it is a **synthetic 61.5/54.75 retention bound**, not a real T4
   replay. The 42/47 tables are projections until T0.6 replays the actual
   predictor records.
6. The grouped repack's physical bytes include amplification, padding and
   speculation. At 1.2× amplification, the useful demand must be ≤11.35 GB for
   47; the current 13.3 GB does not qualify. The group path is conditional and
   is not on the critical path for 42.

## Source pre-audit correction (2026-11-02)

T0.3a found that the prior 0.924 GB “reclaim” sum was misclassified. The 0.268
GB pipeline reserve and 0.537 GB runtime overhead reserve are accounting bounds
for unclassified allocations, not physical buffers that can be freed. The
0.119 GB state staging is a real buffer used by file-backed state writes; no
safe release path is established. The previous claim that the 3,400/3,500
profiles fit inside these reserves is withdrawn. Source references and the
recalculation are in
[`evidence/t0.3-memory/source-preaudit.md`](evidence/t0.3-memory/source-preaudit.md).

## The target band and its projections

The measured current best is 11.0–11.5 tok/s. The measured zero-host-gap
compute envelope is 2.642 s for 128 outputs = **48.44 tok/s**. The gap to that
envelope is host-step/read exposure, not missing GPU work.

The user has directed us to **assume 4.8 GB/s** for planning and skip the
standalone SSD sweep. This is an assumption, not a new measured result; the
historical ~4.1 GB/s expert-extent measurement remains in the evidence. A
128-output decode window at the 4.8 GB/s planning rate has these budgets:

| Target | Decode wall for 128 outputs | Demand budget at 4.8 GB/s |
|---|---:|---:|
| 42.0 tok/s | 3.048 s | 14.63 GB |
| 47.0 tok/s | 2.723 s | 13.07 GB |

The **synthetic** two-tier retention replay on the complete 128-token paired
trace (51 decode cycles, 2.1 MB/expert slot, request-1 decode) gives:

| L1 slots/block | L2 slots | Cache GB | Synthetic bound | Read wall at 4.8 GB/s | Allowed overhead at 4.8 GB/s (42 / 47) | Status |
|---:|---:|---:|---:|---:|---:|---|
| 60 | 3,400 | 13.188 | 14.729 GB (61.5/54.75) | 3.069 s | fails / fails | 42 fails at assumed rate |
| 60 | 3,500 | 13.398 | 14.154 GB (61.5/54.75) | 2.949 s | 3.4% / fails | 42 borderline |
| 60 | 3,500 | 13.398 | 13.862 GB (80/70) | 2.888 s | 5.5% / fails | withdrawn for 47 |
| 60 | 3,584 | 13.574 | 13.325 GB (61.5/54.75) | 2.776 s | 9.8% / fails | 42 speed fallback; 47 fails |
| 60 | 3,584 | 13.574 | 12.944 GB (80/70) | 2.697 s | 13.0% / 1.0% | possible 47 only with real predictor and ≤0.97% overhead |
| 60 | 3,584 | 13.574 | 12.821 GB (90/80) | 2.671 s | 14.1% / 2.0% | synthetic only |
| 60 | 3,584 | 13.574 | 12.789 GB (oracle) | 2.664 s | 14.4% / 2.2% | bound only |

Allowed overhead is `target wall / max(compute envelope, demand / 4.8) - 1`; a
negative value means the demand misses that target before any additional
overhead. Every cache profile in this table currently fails the exact memory
projection, so these rows are throughput projections only.

The **real T4 predictor is 61.5% cold-byte recall / 54.75% precision**; the
replay above randomly samples actual next-cycle routes and invents false
positives. It is an optimistic retention bound, not a live predictor
measurement. The real predictor replay (T0.6) must reproduce or beat the
13.325 GB bound before any 47 claim. The 42 floor also uses the real replay.

At the assumed 4.8 GB/s, 60/3,500 has room for only about 3.34% unhidden
overhead, just below the 3.5% allowance; 60/3,584 has more speed margin but
fails the current memory projection. The 60/3,400 profile misses 42 before
overhead. A live native-status run, not this assumption, decides acceptance.

The **42 profile rate ladder** remains a sensitivity for other measured rates:

| Profile | Synthetic demand | Minimum rate for 42 at 3.5% | Projected max-context excess over OS cap | Use |
|---|---:|---:|---:|---|
| 60/3,500 | 14.154 GB | 4.81 GB/s | +1.437 GB (projection) | near 4.8 assumption; memory gate fails today |
| 60/3,400 | 14.729 GB | 5.00 GB/s | +1.227 GB (projection) | misses 42 at 4.8; memory gate fails today |
| 60/3,584 | 13.325 GB | 4.53 GB/s | +1.613 GB (projection) | 42 speed fallback at 4.8; memory gate fails today |

The **47 profile** is 60/3,584 only:

- **Path A:** real T4 demand ≤13.07 GB at the assumed 4.8 GB/s. Current T4
  demand is 13.325 GB and misses 47 before overhead.
- **Path B:** a real predictor at ≥**80% recall / ≥70% precision** with demand
  ≤12.81 GB at 4.8 GB/s to leave the full 2.0% overhead allowance. The current
  synthetic 80/70 value is 12.944 GB; at 4.8 it leaves only about 0.97%
  overhead room and is not a real predictor result.
- **Path C:** grouped reads with **total physical bytes** ≤13.07 GB at 4.8 GB/s,
  including amplification, padding and speculation. To leave the full 2.0%
  overhead allowance, the group demand must be ≤12.81 GB.

The 3,500-slot routes to 47 are rejected: 13.862 GB at 4.8 GB/s is about
44.3 tok/s before overhead. The former 5.0 GB/s projection (46.17 tok/s) is
retained only as historical sensitivity.

All numbers are projections from one 128-token trace. They must be revalidated
on the real predictor at ≥1,024-token generation and at 1k/4k/8k contexts.

## Measured baseline and the byte budget to close (2026-11-02)

A live IQ3_S run (8K context, served, one model process) measured the starting
point this spec must beat:

| Quantity | This run | Parent handover, 9.2 GiB reproduction |
|---|---:|---:|
| Decode rate | **7.8 tok/s** (`read-ahead=baseline`), 7.1 with it off | 8.08 tok/s |
| Decode demand bytes/token | **518 MiB** | 330 MB/output |
| Prefetch bytes/token | 126 MiB (62% useful) | 4.17 GB / 128 outputs |
| Effective device rate | **4.3–4.4 GB/s** | 2.64 GB/s whole-device |
| Expert cache | 3,319 slots / 6.78 GiB, hit rate **57.5%** | 9.2 GiB, 80.0% hit |

The projection of 110.6 MiB/token above (14.154 GB / 128 outputs) does not hold
on the real model: expert payload is 1.56 MB per read, the target has 24,576
experts (~51 GB), and one output touches roughly 780 experts.

**The gating quantity is expert-source bytes per output token.** Rate is
`device_rate / bytes_per_output`; the engine already reaches ~94% of the bound
its cache size implies, so the gap to 42/47/50 is closed by **reading fewer
bytes per output**, not by shaving overhead. Required reduction at 4.8 GB/s:

| Target | Allowed bytes/output | Reduction from 518 MiB |
|---|---:|---:|
| 42 tok/s | ≤114 MiB | 78% |
| 47 tok/s | ≤102 MiB | 80% |
| 50 tok/s | ≤96 MiB | 81% |

The parent handover records the same arithmetic (330 MB/output needs an 84%
reduction for 50 tok/s). Every candidate below is scored by how much it cuts
bytes per output:

1. **More outputs per cycle (highest leverage, no extra memory).** Reads are
   per distinct expert per cycle, so accepted outputs per cycle divide the
   cost. Measured 2.98 outputs/cycle; raising verified width (currently 8 rows,
   `--verify-rows auto`) toward the cap cuts bytes/output roughly in proportion.
2. **Larger expert cache.** 6.78 GiB holds 3,319 of 24,576 experts at 57.5%
   hit. Each +1 GiB of arena is ~490 slots; the parent measured 80.0% hit at
   9.2 GiB. Headroom must come from real, measured releases (target weights
   11.4 GB, prefill 1.9 GB, decode 0.3 GB, reserves 0.8 GB against a 17.9 GB
   budget), not from budget reserves.
3. **Predictive prefetch with retention.** Prefetch cannot cut bytes for
   experts used once, but a predicted expert that is already resident turns a
   later demand read into a hit; measured `off` 7.10 vs `baseline` 7.77 tok/s
   bounds the pure-latency share at ~9%.
4. **Grouped extents.** Reading multiple experts per 4.2 MB extent raises the
   sustained device rate (historical 4.1 GB/s at 2.1 MB vs 4.8–5.3 GB/s at
   4 MB) without changing bytes.

A 4× reduction is needed for 42 and 5.4× for 50; the combination of (1) and (2)
plus (3)/(4) is the tracked path, and each increment must be shown on the real
predictor at ≥1,024 outputs rather than the 128-token screen.

## Memory arithmetic and the engine budget

There are three different limits, and they must not be conflated:

| Limit | Bytes | GiB | Role |
|---|---:|---:|---|
| OS acceptance cap | 18,790,481,920 B | 17.5 GiB | acceptance `phys_footprint` |
| Live process guard | 19,327,352,832 B | 18.0 GiB | mandatory, may not be disabled |
| Engine startup hard budget | 17,995,923,456 B | 16.76 GiB | current `MemoryPlan` startup self-limit |
| Proposed engine decode cap | 18.75 GB | — | planning limit, still below OS cap |

The matched 9,200 MiB profile measured 17,287,516,552 B
(`phys_footprint`) with an 8,669,642,752 B expert arena and 880,803,840 B
expert staging buffer. Its planned shared prefill allocation is 1,988,165,632
B. `target_weights_bytes` already includes the expert store; do not add arena or
staging a second time to the process total. The 10,500 MiB startup refusal is
primary evidence that the current startup plan is tight, not a substitute for
measuring the proposed cache profiles.

The exact layout calculator reproduces the current 8,669,642,752 B arena and
estimates each target arena using the source plane geometry and 16 KiB
alignment. It provisionally apportions L2 slots by block count with largest
remainder; this distribution is not optimized from route frequency. Detailed
inputs, per-layout allocation and a reproducible report are in
[`evidence/t0.3-memory/layout-report.md`](evidence/t0.3-memory/layout-report.md)
and `layout-report.json`.

| Profile | L2 slots by layout | Exact arena bytes | Delta from current arena | After assumed prefill release | With estimated +0.2 GB max-context KV/state | Excess over OS cap at max context |
|---|---|---:|---:|---:|---:|---:|
| 60/3,400 | `[71,638,71,992,212,1062,354]` | 13,187,235,840 | +4,517,593,088 | 19.817 GB | 20.017 GB | +1.226 GB |
| 60/3,500 | `[73,656,73,1021,219,1094,364]` | 13,396,606,976 | +4,726,964,224 | 20.026 GB | 20.226 GB | +1.436 GB |
| 60/3,584 | `[75,672,75,1045,224,1120,373]` | 13,573,210,112 | +4,903,567,360 | 20.203 GB | 20.403 GB | +1.612 GB |

The footprint projection replaces only the measured current arena, assumes the
entire shared prefill allocation can be released, leaves all other measured
allocations—including expert staging—unchanged, and adds an unverified 0.2 GB
max-context KV/state estimate. It is still a projection, not a live peak.

The prior 0.55/0.75/0.95 GB reclaim targets are withdrawn: the pipeline and
runtime reserves are not physical allocations, and the state staging buffer is
in use. The 1.988 GB prefill scratch is a real allocation but currently persists
for the runtime lifetime; releasing it for decode requires a safe restore and
reinitialization path for later prompts. The source audit is
[`evidence/t0.3-memory/source-preaudit.md`](evidence/t0.3-memory/source-preaudit.md).

The exact arena estimates exceed the 18.75 GB decode cap by 1.067–1.453 GB
after assumed prefill release. With the unverified +0.2 GB max-context estimate,
they exceed the 17.5 GiB OS cap by 1.226–1.612 GB and the live 18 GiB guard by
0.690–1.076 GB. The reserve fields are not physical allocations; state staging
and expert staging are in use; and the prefill scratch has no safe release and
restore lifecycle. No currently identified, safely releasable allocation
closes the gap. **No cache profile is memory-approved.** Memory-dependent cache
implementation must wait for a smaller/replayed profile or a demonstrated
physical-allocation change, followed by a live max-context measurement.

The L2 is inside the model process and is counted. A helper process or RAM disk
is allowed only if its footprint is added to the model-attributable total.

## Internal SSD planning assumption

Only the internal AP0512Z is in scope. The user has directed us to assume
**4.8 GB/s** for planning and cancel the separate extent sweep. This is an
assumption, not a measured expert-extent rate. The historical ~4.1 GB/s result
at ~2.1 MB and 4.80–5.31 GB/s at 4 MB remain recorded, but do not override the
user's current planning assumption. No external storage is allowed.

The 4.8 GB/s assumption is used for profile projections; it does not prove
throughput. Final acceptance still uses native `/status` decode timing and the
memory guard. At 4.8 GB/s, 60/3,500 has room for only about 3.34% unhidden
overhead for 42, 60/3,400 misses 42 before overhead, and the T4 60/3,584
projection misses 47 before overhead. The synthetic 80/70 60/3,584 projection
could reach 47 only if real demand stays near 12.944 GB and measured overhead is
≤0.97%; it is not established.

## Restrictions and non-goals

- **No quality loss.** Greedy output must be ID-identical to the same INT8
  target-only reference; sampled output must follow the parent R3 reference.
  Predictor, L2, group layout and overlap may change *when* bytes are read,
  never *what* is computed.
- **No burst acceptance.** A 128-token run, an SSE interval, `last_gpu_ms`, a
  single fast cycle, a warm prompt-cache repeat or a simulated throughput is
  not acceptance. Acceptance is native `/status` `decode_output_tokens /
  decode_wall_ms` over ≥1,024 tokens, plus a 4,096-token burn in the primary
  cells, with full-run and rolling-window coverage.
- **No new hardware in this spec.** The target is the existing 24 GiB M4 Pro and
  its internal AP0512Z SSD only. No external SSD or volume. A 64 GiB Mac or
  another storage device is a separate decision.
- **No smaller model, no re-quantization, no KV quantization beyond the parent's
  INT8 override, no router changes, no synthetic ground truth, no hardcoded
  timings, no 50 tok/s claim.**
- **No hidden memory.** L1, L2, prefill, KV, state, staging, helper and page
  cache growth are counted or bounded. The engine hard budget may only be
  bypassed by the phase-aware plan, never by deleting the guard.
- **No Python** in product or engine code. Offline analysis is Ruby/C++.
- **Single user only.** No multi-tenant scheduling or batching.
- **One model process at a time**, direct launch, engine lock; exit 75 is busy.
- **No oracle/future-route knowledge in the live path.** Oracle replay is an
  offline bound only. Speculative reads are not free: their physical bytes count.

## Requirements

### R1 — Artifact, device and build identity

Pin the IQ3_S shards, DFlash checkpoint, tokenizer, Splash source commit,
binary and metallib hashes, the internal AP0512Z identity and filesystem, and the
exact launch environment. Reuse the parent's verified IQ3_S split and the
T7.4c sampled-auto guard. Reject any run whose model, draft, KV format, binary
or device identity differs from the pinned set.

### R2 — Sustained native measurement

The only primary clock is the native `/status` request delta:
`decode_output_tokens / decode_wall_ms`, TTFT excluded. Each acceptance cell
generates **≥1,024 tokens**; the primary C0/C1 cells additionally run a
**4,096-token continuous burn**. Use rolling 256-token windows with 50%
overlap, not four disjoint windows; the minimum window rate must be ≥90% of
the run median, and the last window ≥95% of the first. Report the full run,
every window, p50/p95/p99/max inter-token gaps, TTFT, prompt-cache hits, cold
and warm runs, device/thermal readings, physical I/O bytes and swap. Interleave
A/B arms; run three repeats per cell.

The 42 floor is the **median of three runs ≥42.0**, with every run ≥41.5 and no
window below 90% of that run's median. The 47 target is the **median ≥47.0**,
with every run ≥46.0. A median alone is not a hard floor; the per-run minimum
is part of the gate. A single favorable run is not a result.

### R3 — Exactness and output neutrality

Greedy IDs must match the same-INT8 target-only reference on every acceptance
prompt. Sampled output must satisfy the parent R3 distributional gate with the
T7.4c pre-draw maximum-row policy. The predictor, L2, group layout and overlap
scheduler must be output-neutral: fail-first tests must show that disabling the
L2, injecting wrong predictions, or forcing a group miss leaves the emitted IDs
unchanged. Sampled auto width must not regress to the T7.4a counterexample.

### R4 — Memory, swap and one-process discipline

The live 18 GiB `ProcessFootprintGuard` remains enabled and may not be
disabled. Total model-attributable OS `phys_footprint` peak ≤17.5 GiB, measured
with `/usr/bin/time -l` or `footprint`, not RSS and not `getrusage` alone. Zero
host swap growth per acceptance run. The prefill scratch (1.988 GB) is released
after prefill only if a release/restore path is implemented and safe for later
prompts. The engine plan is phase-aware: prefill ≤17.996 GB; proposed decode
≤18.75 GB; the OS cap and live guard stay active. Budget reserves are not
physical bytes and cannot be counted as reclaimed. The matched-profile
projection exceeds the OS cap even after assumed prefill release; identify and
measure real savings of roughly 1.0–1.4 GB before max-context growth (about
1.2–1.6 GB with the current +0.2 GB estimate), or report the affected target as
memory-blocked. Prefill and decode peaks are both
measured. Only one model process at a time.

### R5 — Two-tier cache and retention

L1 is 60 slots per block (2,880 total, 6.048 GB). L2 is a global victim tier of
3,400, 3,500 or 3,584 slots (7.140/7.350/7.526 GB), exclusive with L1. On L1
eviction the expert becomes an L2 resident; on L1 miss, an L2 hit reuses the
resident slot without an SSD read; an L2 miss reads the SSD. L2 replacement is
LRU except for a bounded protected set containing the real predictor's
next-cycle candidates. The protected set is recomputed per cycle; false
positives are capped and cannot evict the current working set.

**L1 and L2 are policy tiers over one global slot arena per layout, not two
copies of the payload.** An L2 hit must not copy 2.1 MB from an L2 buffer into
an L1 buffer: at the measured 13.4k L2 hits per 128 outputs that would cost
~28 GB of unified-memory traffic (plus ~43 GB on insertion) and consume the 2%
overhead budget. The block kernel must address the resident slot directly via a
per-block slot map. An SSD miss still follows the current path: read into shared
staging, then GPU-repack into the destination projection planes; the L2 hit
avoids that staging/repack, not the reverse. The arena is per-layout, not one
13.574 GB Metal allocation; each per-layout buffer must stay below the 14.302 GB
single-buffer limit. The source-geometry calculator replaces the 2.1 MB/slot
proxy with exact bytes for a provisional block-weighted L2 distribution; the
runtime's final per-layout distribution must be reconciled before acceptance.
The predictor is read-only.

The synthetic 61.5/54.75 replay is a bound, not the T4 measurement. The real
predictor records must be replayed (T0.6) before the 42/47 demand is claimed.

### R6 — Host/SSD overlap and causality

Only **speculative** next-cycle reads can be issued during the current cycle;
the next cycle's actual routes are not causally known until its router runs.
Within a cycle, later-layer routes become known as earlier layers complete, so
their demand reads can overlap earlier layers' GPU work. The plan must state
which reads are speculative and which are causal.

Maintain a bounded in-flight byte budget, a deadline per read, demand priority
over speculative reads, and a safe cancellation/eviction path for wrong
predictions. No demand read may wait unconditionally behind speculative work.
Speculative reads consume physical SSD bytes and are counted even when unused.
Measured overhead is `decode_wall / max(compute envelope, physical bytes /
measured rate) - 1`. The budget is ≤3.5% for 42 and ≤2.0% for 47. The current
1.84 s of exposed host-step time is the target; a host-step callback sum is not
exposed wait and must not be subtracted blindly.

### R7 — Read rate and grouped repack

Use a rate only at a measured extent. If the 2.1 MB rate cannot meet the 42/47
ladder, the **grouped repack** is a conditional fallback: a byte-exact sidecar
that places co-routed experts in contiguous ~4.2 MB groups (2 experts × 2.1 MB)
or ~5.04 MB groups (7 projection rows), with a manifest and per-expert payload
hashes. The math and quantized bytes are unchanged; only the on-disk source
order changes. No artificial padding.

The group read is a **source-read** optimization: the destination still needs
the existing staging/GPU repack into projection planes. A 4.2 MB group fills
two expert slots; if only one is used, the amplification is 2.0×. The gate is on
**total physical group bytes**, including amplification, padding, speculation
and retries: ≤14.63 GB for 42 and ≤13.07 GB for 47 at the assumed 4.8 GB/s,
before added overhead. At 1.2× amplification the useful demand must be ≤12.19 GB
for 42 and ≤10.89 GB for 47. To leave the full 2.0% overhead allowance for 47,
physical group demand must be ≤12.81 GB. The current 60/3,584 synthetic demand is 13.3 GB, so the group cache must
reduce the useful demand by ≥15% for 47; otherwise the group path is rejected.
The group is not on the critical path for 42.

### R8 — Context and mode matrix

The total context limit is **8,192 tokens** (prompt + generation). Test:

- C0: 128 prompt, ≥1,024 generation (total 1,152).
- C1: 1,024 prompt, ≥1,024 generation (total 2,048).
- C2: 4,096 prompt, ≥1,024 generation (total 5,120).
- C3: **7,168 prompt**, ≥1,024 generation (total 8,192).
- A separate max-prefill run: 8,192 prompt, 1 generated token, for TTFT, KV and
  memory only; it is not a 42/47 decode cell.

Each in greedy and sampled mode. Use at least three representative prompts,
including the parent R8 short/long workloads. Prefill and TTFT are reported
separately. Capture complete paired traces at 1k/4k/8k, including the **real
predictor records**, routes, slots, tokens and cycles. The configurable trace
limit now allows up to 4 GiB; existing defaults remain unchanged. File sinks
write records as they are produced. T0.5 must set explicit limits for each live
capture and verify its end marker, record counts and truncation flag; the
million-record stress test alone does not prove that a full acceptance capture
fits. Every paired slot/route trace must include the same positive process PID
in its begin marker; the pair validator rejects missing or mismatched PIDs.

### R9 — Acceptance matrix

| Cell | Prompt | Generation | Total | Mode | Floor | Target |
|---|---:|---:|---:|---|---:|---:|
| C0 | 128 | ≥1,024 | 1,152 | greedy | 42.0 | 47.0 |
| C0s | 128 | ≥1,024 | 1,152 | sampled | 42.0 | 47.0 |
| C1 | 1,024 | ≥1,024 | 2,048 | greedy | 42.0 | 47.0 |
| C1s | 1,024 | ≥1,024 | 2,048 | sampled | 42.0 | 47.0 |
| C2 | 4,096 | ≥1,024 | 5,120 | greedy | 42.0 | 47.0* |
| C2s | 4,096 | ≥1,024 | 5,120 | sampled | 42.0 | 47.0* |
| C3 | 7,168 | ≥1,024 | 8,192 | greedy | 42.0 | 47.0* |
| C3s | 7,168 | ≥1,024 | 8,192 | sampled | 42.0 | 47.0* |
| B0 | 128 | 4,096 | 4,224 | greedy | 42.0 | 47.0 |
| B1 | 1,024 | 4,096 | 5,120 | greedy | 42.0 | 47.0 |

`*` 47.0 is required where the measured zero-host-gap compute envelope for that
cell is ≥48.5 tok/s and the device/predictor/memory gates pass; otherwise 42.0
is still hard and the cell reports its measured ceiling. The median of the
eight C-cell medians must be ≥47.0 for the 47 claim. Every C cell must meet 42.0
and every B burn must meet 42.0. No cell may pass only in its first window.

### R10 — Delivery and evidence

Integrate the winning profile into the native chat/WebUI path. Publish exact
commands, identities, raw receipts, status snapshots, footprint/swap samples,
per-window and gap distributions, cold/warm runs, negative results and recovery
steps. Commit each task separately with its `tasks.md` status. Update
`implementation_notes.md` as work proceeds, not at the end.

## Acceptance criteria

1. The 42 profile passes the 4.8 GB/s planning projection and the native
   acceptance rate. At this assumption, 3,500 allows about 3.34% overhead;
   3,400 misses 42 and 3,584 has speed headroom but fails the current memory
   projection. The 42 floor is
   demonstrated in all eight C cells and both B burns.
2. 42: median of three ≥42.0 in every cell, every run ≥41.5, no rolling window
   below 90% of the run median, 4,096-token burns included.
3. 47: median of three ≥47.0 in C0/C0s/C1/C1s and the eight-cell median, every
   run ≥46.0, where the memory/device/predictor gates pass. If 47 is blocked,
   the measured reason is published and 42 still ships.
4. Greedy exactness and sampled distribution exactness pass with fail-first
   tests; predictor/L2/group changes are proven output-neutral.
5. Every acceptance run: total model `phys_footprint` ≤17.5 GiB, live 18 GiB
   guard active, zero swap growth, one model process, phase-aware engine plan
   (prefill ≤17.996 GB, decode ≤18.75 GB).
6. The selected cache profile has exact per-layout arena accounting and a live
   max-context `phys_footprint` peak within 17.5 GiB, zero swap growth, and a
   decode plan within 18.75 GB. Every claimed saving is an identified physical
   allocation that was safely released or reused; budget reserves do not count.
   Current first-order projections exceed the OS cap, so neither 42 nor 47 is
   memory-approved until this gate passes.
7. The real predictor replay meets the synthetic bound or the measured demand
   target; the synthetic replay is never presented as a T4 measurement.
8. Complete raw evidence, reproducible commands and a clean committed build.

## Go/no-go gates

- **G0a (42 planning rate):** use the user-directed 4.8 GB/s assumption; the
  standalone extent sweep is waived. The live 42 acceptance run must still pass.
  A grouped profile's no-extra-overhead demand limit is 14.63 GB.
- **G0b (47 planning rate):** at 4.8 GB/s the current T4 projection misses 47.
  A real 80/70 predictor must keep demand near 12.944 GB and measured overhead
  ≤0.97%; alternatively grouped physical demand must be ≤13.07 GB before added
  overhead (≤12.81 GB to allow the full 2.0% budget). Otherwise 47 is
  rate/predictor-blocked.
- **G1 (42 memory):** exact target arena and all fixed/staging allocations are
  accounted; a live max-context run stays within 17.5 GiB `phys_footprint`,
  zero swap, and the proposed 18.75 GB decode plan. Count only measured physical
  savings. Current projection fails this gate; if no safe savings/profile
  redesign closes the gap, 42 is memory-blocked.
- **G2 (47 memory):** the same measured gates pass for the 3,584 profile, with
  enough physical headroom for run-to-run and context variation. Do not count
  budget reserves as reclaim. Do not use 3,500 as a 47 substitute (it is 46.17
  at 5 GB/s).
- **G3 (real demand):** the real T4/80/70 replay, not the synthetic bound, gives
  ≤14.63 GB for 42 and ≤13.07 GB for 47 at ≥1,024 outputs and
  1k/4k/8k contexts.
- **G4 (overhead):** measured overhead ≤3.5% for 42 and ≤2.0% for 47 against
  `max(compute, physical bytes / rate)`.
- **G5 (sustained):** rolling-window check and 4,096-token burn pass in the
  primary cells; every C cell meets 42.

Any failed gate is a measured negative result. Do not substitute a burst, a
shorter generation, an oracle, a synthetic trace, hidden memory or a different
device.

## Confirmed scope and implementation constraints

1. **Confirmed by user:** use only the internal AP0512Z and assume 4.8 GB/s for
   planning. The separate extent benchmark is waived; live acceptance still
   determines whether the target is reached.
2. A byte-exact stored repack is allowed only as a conditional read-rate
   fallback and only if measured free space on the internal SSD can hold the
   roughly 55 GB sidecar, build workspace, and original model. The last recorded
   internal free-space reading was 40.45 GB, so this path is currently blocked.
3. The L2 lives inside the model process and counts toward 17.5 GiB; a helper
   process would also be counted.
4. 42.0 is required for both greedy and sampled in every context cell; 47.0 is
   the target for short/medium and the C-cell median, with 42.0 still hard for
   long context. 47 is not claimed until its gates pass.
5. The T4 predictor is the 42 baseline; a new ~5 MB group/transition model is
   in scope only as a gated 47 predictor (real ≥80/70) or the conditional group
   read path.
6. The engine `MemoryPlan`/`MemoryGovernor` may be made phase-aware with a
   decode cap of 18.75 GB, provided the live 18 GiB guard and 17.5 GiB OS cap
   remain enforced. This is not permission to disable the guard.
7. New 1k/4k/8k trace captures, real predictor records, ≥1,024-token runs and
   4,096-token burns are required even though they are slower than the 128-token
   screens.

## Open questions

None. The user has directed implementation to continue using only the internal
AP0512Z with a 4.8 GB/s planning assumption, and authorized parallel work. This
does not waive memory, correctness or sustained-throughput acceptance.
