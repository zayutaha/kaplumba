# Splash IQ3_S: sustained 42 tok/s floor, 47 tok/s target

Status: **draft 2 — post-review; 42 is the committed floor, 47 is the conditional
target.** Not implementation-approved until the user signs off and the Stage 0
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

On the existing 24 GiB M4 Pro, with the external 5 GB/s SSD attached, run the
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

**47 is not established by the current evidence.** It is feasible only if the
measured device, the 3,584-slot memory profile, and the real predictor all pass
their gates. If any fails, 42 ships and 47 is reported as blocked with the
measured reason. 42 is the release commitment; 47 is the target.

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
3. The engine's startup `hard_budget_bytes` is **17.996 GB**, not 18 GiB; a
   13.188+ GB arena plus 1.988 GB prefill cannot start under it. The plan must
   validate prefill and decode phases separately; the decode budget is capped at
   18.75 GB, still below the 17.5 GiB OS cap and the 18 GiB guard.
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

## The target band and its projections

The measured current best is 11.0–11.5 tok/s. The measured zero-host-gap
compute envelope is 2.642 s for 128 outputs = **48.44 tok/s**. The gap to that
envelope is host-step/read exposure, not missing GPU work.

At a sustained 5 GB/s, a 128-output decode window has these budgets:

| Target | Decode wall for 128 outputs | Demand budget at 5 GB/s |
|---|---:|---:|
| 42.0 tok/s | 3.048 s | 15.24 GB |
| 47.0 tok/s | 2.723 s | 13.62 GB |

The **synthetic** two-tier retention replay on the complete 128-token paired
trace (51 decode cycles, 2.1 MB/expert slot, request-1 decode) gives:

| L1 slots/block | L2 slots | Cache GB | Synthetic bound | Read wall at 5 GB/s | Allowed overhead at 5 GB/s (42 / 47) | Status |
|---:|---:|---:|---:|---:|---:|---|
| 60 | 3,400 | 13.188 | 14.729 GB (61.5/54.75) | 2.946 s | 3.5% / fails | 42 fallback |
| 60 | 3,500 | 13.398 | 14.154 GB (61.5/54.75) | 2.831 s | 7.7% / fails | **recommended 42** |
| 60 | 3,500 | 13.398 | 13.862 GB (80/70) | 2.772 s | 10.0% / **fails (46.17)** | withdrawn for 47 |
| 60 | 3,584 | 13.574 | 13.325 GB (61.5/54.75) | 2.665 s | 14.4% / 2.2% | **47 path A** |
| 60 | 3,584 | 13.574 | 12.944 GB (80/70) | 2.589 s | 15.4% / 3.1% | **47 path B** |
| 60 | 3,584 | 13.574 | 12.821 GB (90/80) | 2.564 s | 15.4% / 3.1% | synthetic only |
| 60 | 3,584 | 13.574 | 12.789 GB (oracle) | 2.558 s | 15.4% / 3.1% | bound only |

The **real T4 predictor is 61.5% cold-byte recall / 54.75% precision**; the
replay above randomly samples actual next-cycle routes and invents false
positives. It is an optimistic retention bound, not a live predictor
measurement. The real predictor replay (T0.6) must reproduce or beat the
13.325 GB bound before any 47 claim. The 42 floor also uses the real replay.

The **42 profile ladder** (the rates allow the stated 3.5% overhead; all require
the measured rate at 2.1 MB):

| Profile | Synthetic demand | Minimum rate for 42 at 3.5% | Memory reclaim | Use |
|---|---:|---:|---:|---|
| 60/3,500 | 14.154 GB | 4.81 GB/s | 0.75 GB | recommended |
| 60/3,400 | 14.729 GB | 5.00 GB/s | 0.55 GB | lower-memory fallback |
| 60/3,584 | 13.325 GB | 4.53 GB/s | 0.95 GB | low-rate fallback |

The **47 profile** is 60/3,584 only:

- **Path A:** real T4 demand ≤13.62 GB and measured rate ≥**5.05 GB/s** at
  2.1 MB, with ≤2.0% overhead.
- **Path B:** a real predictor at ≥**80% recall / ≥70% precision** with demand
  ≤13.62 GB and measured rate ≥**4.90 GB/s**, with ≤2.0% overhead.
- **Path C:** the grouped 4.2 MB path with **total physical bytes** ≤13.62 GB
  at the measured group rate, including amplification, padding and speculation.

The 3,500-slot routes to 47 are rejected: 13.862 GB at 5.0 GB/s is 46.17 tok/s
before overhead; reaching 47 would need ≥5.25 GB/s, outside this device target.

All numbers are projections from one 128-token trace. They must be revalidated
on the real predictor at ≥1,024-token generation and at 1k/4k/8k contexts.

## Memory arithmetic and the engine budget

There are three different numbers, and they must not be conflated:

| Budget | Bytes | GiB | Role |
|---|---:|---:|---|
| OS acceptance cap | 18.790 GB | 17.5 GiB | acceptance `phys_footprint` |
| Live process guard | 19.327 GB | 18.0 GiB | mandatory, may not be disabled |
| Engine startup hard budget | 17.996 GB | 16.76 GiB | current `MemoryPlan` startup self-limit |

The current 9,200 MiB profile peaks at 17.151–17.447 GB OS `phys_footprint` and
starts under the 17.996 GB engine budget. A 13.188–13.574 GB arena plus the
1.988 GB prefill cannot start under 17.996 GB; the 10,500 MiB startup was already
refused with a 952.8 MB deficit. The engine plan must therefore be **phase-aware**:

- Prefill phase: L1 arena only + prefill scratch, validated ≤17.996 GB.
- Decode phase: prefill scratch released, L2 grown, validated ≤**18.75 GB**
  (below the 17.5 GiB OS cap of 18.790 GB and the 18 GiB guard of 19.327 GB).
- The live 18 GiB `ProcessFootprintGuard` remains enabled throughout.

With the base at 17.151 GB, the high observed base at 17.447 GB, +0.2 GB for
8k KV/state (estimated; measure it), after freeing 1.988 GB prefill:

| Profile | Cache GB | High base + 8k before reclaim | Reclaim target | After reclaim | vs 18.75 / 18.790 |
|---|---:|---:|---:|---:|---:|
| 60/3,400 | 13.188 | 19.200 GB | 0.55 GB | 18.650 GB | 0.100 / 0.140 GB |
| 60/3,500 | 13.398 | 19.410 GB | 0.75 GB | 18.660 GB | 0.090 / 0.130 GB |
| 60/3,584 | 13.574 | 19.587 GB | 0.95 GB | 18.637 GB | 0.113 / 0.153 GB |

The identified reserves are pipeline 0.268 GB + runtime overhead 0.537 GB +
state staging 0.119 GB = **0.924 GB**. The 3,400 and 3,500 targets fit inside
that. The 3,584 target (0.95 GB total) is **103% of the reserves**: it needs
~0.026 GB of allocator slack or other proven savings on top of the 0.924 GB. If
only the reserves are available, the projection is 18.663 GB—0.087 GB below the
decode cap but too thin to claim without a measured peak—so 47 remains
memory-conditional. The table is a 128-token projection; the 8k KV/state and
every reclaimed buffer must be measured, not assumed. Releasing the prefill
scratch is mandatory.

The L2 is inside the model process and is counted. A helper process or RAM disk
is allowed only if its footprint is added to the model-attributable total.

## External SSD gate

The 5 GB/s external SSD is **not attached to this Mac at the time of writing**.
The internal Apple SSD measures 3.35 GB/s at 1 MiB random reads and 4.80–5.31
GB/s at 4 MiB. The model's expert extent is 2.1 MB, so the claim must be
measured on the actual device at the actual extent.

Required before any model run:

- 64 KiB, 256 KiB, 512 KiB, 1 MiB, 2 MiB, 4 MiB and 8 MiB random `pread`s with
  `F_NOCACHE`, queue depths 8/16/32, at least 8 GiB per point.
- A mixed-load point with the GPU busy, not just a standalone benchmark.
- Device identity, interface, firmware, filesystem, free space, APFS status.
- Median and spread; a single favorable reading is not a gate.

Gate:

- **42:** the chosen profile's measured rate must be ≥3,500 → 4.81, 3,400 → 5.00,
  3,584 → 4.53 GB/s, with ≤3.5% measured overhead. The recommended 3,500 profile
  needs ≥4.85 GB/s for margin.
- **47:** 3,584 + real T4 at ≥5.05 GB/s, or 3,584 + real 80/70 at ≥4.90 GB/s,
  with ≤2.0% measured overhead, or the group path with total physical bytes
  ≤13.62 GB at the measured 4.2 MB rate. A 4.85 GB/s device with the 3,400
  profile and T4 does not pass 42; the old gate is withdrawn.
- If neither 42 nor 47 passes, the spec stops with the measured device curve.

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
- **No new hardware in this spec.** The 24 GiB M4 Pro and the external 5 GB/s
  SSD are the target. A 64 GiB Mac or a 6.7 GB/s SSD is a separate decision.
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
binary and metallib hashes, the external SSD identity and mount path, and the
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
after prefill. The engine plan is phase-aware: prefill ≤17.996 GB; decode
≤18.75 GB; the live guard stays at 18 GiB. Safe reclamation: **0.55 GB** for
60/3,400, **0.75 GB** for 60/3,500, **0.95 GB total** for 60/3,584 (0.924 GB
identified reserves + ~0.026 GB additional). If only the reserves are available,
the projection is 18.663 GB, which is under the decode cap but has too little
measured margin; 47 is then not claimed. Prefill and decode peaks are both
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
single-buffer limit. The exact layout-aware slot distribution and bytes replace
the 2.1 MB/slot proxy before acceptance. The predictor is read-only.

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
and retries: ≤15.24 GB for 42 at the measured group rate; ≤13.62 GB for 47. At
1.2× amplification the useful demand must be ≤11.35 GB for 47 and ≤12.70 GB for
42. The current 60/3,584 synthetic demand is 13.3 GB, so the group cache must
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
predictor records**, routes, slots, tokens and cycles. The 512 MiB trace cap
must be raised or streamed; no truncated trace counts.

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

1. The 42 profile passes the measured device ladder: 3,500 ≥4.85 GB/s, or
   3,400 ≥5.00, or 3,584 ≥4.53, with ≤3.5% measured overhead. The 42 floor is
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
6. The 3,500 profile fits with ≥0.75 GB reclaim. The 3,584 profile is accepted
   with 0.95 GB total reclaim (0.924 GB reserves + ~0.026 GB additional), or
   equivalent measured savings that provide the same headroom, and measured
   peaks within both caps. If only 0.924 GB is available, report the measured
   margin; do not claim 47 unless equivalent headroom is demonstrated.
7. The real predictor replay meets the synthetic bound or the measured demand
   target; the synthetic replay is never presented as a T4 measurement.
8. Complete raw evidence, reproducible commands and a clean committed build.

## Go/no-go gates

- **G0a (42 device):** the chosen profile's 2.1 MB rate meets the ladder:
  3,500 ≥4.85, 3,400 ≥5.00, 3,584 ≥4.53 GB/s, with ≤3.5% measured overhead. Fail
  → the group path must meet total physical bytes ≤15.24 GB; if not, 42 stops.
- **G0b (47 device):** 3,584 + real T4 ≥5.05 GB/s, or 3,584 + real 80/70
  ≥4.90 GB/s, with ≤2.0% measured overhead; or group physical bytes ≤13.62 GB.
  Fail → 47 is device/predictor-blocked and is reported, not faked.
- **G1 (42 memory):** 3,500 fits the phase-aware decode plan at 18.75 GB after
  prefill free and ≥0.75 GB reclaim (3,400: ≥0.55; 3,584: ≥0.95). Fail → use
  the next lower profile; if none fits, stop.
- **G2 (47 memory):** 3,584 meets both measured memory caps with 0.95 GB total
  reclaim (0.924 GB identified reserves + ~0.026 GB additional), or equivalent
  measured savings that provide the same headroom. If only the 0.924 GB
  reserves are available, report the measured margin; do not claim 47 without
  equivalent headroom. Do not use 3,500 as a 47 substitute (it is 46.17 at
  5 GB/s).
- **G3 (real demand):** the real T4/80/70 replay, not the synthetic bound, gives
  ≤15.24 GB for the chosen 42 profile and ≤13.62 GB for 47 at ≥1,024 outputs and
  1k/4k/8k contexts.
- **G4 (overhead):** measured overhead ≤3.5% for 42 and ≤2.0% for 47 against
  `max(compute, physical bytes / rate)`.
- **G5 (sustained):** rolling-window check and 4,096-token burn pass in the
  primary cells; every C cell meets 42.

Any failed gate is a measured negative result. Do not substitute a burst, a
shorter generation, an oracle, a synthetic trace, hidden memory or a different
device.

## Assumptions requiring user sign-off

1. The 5 GB/s SSD will be attached as an external APFS volume with ≥60 GB free
   for a grouped sidecar; the original model may stay where it is.
2. A byte-exact stored repack is allowed only as the conditional read-rate
   fallback; the model path may change to the external volume.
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

None that block drafting. The seven assumptions require explicit user
confirmation before implementation; the Stage 0 device and memory gates are the
first executable checks. The 5 GB/s SSD is currently absent, so no 42/47 claim
can be made until it is attached and measured.
