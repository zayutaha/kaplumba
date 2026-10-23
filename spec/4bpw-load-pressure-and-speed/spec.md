# Gxma 4-bit: physical fit and exact decode/prefill improvements

Status: **test-only feasibility work authorized on 2026-10-23**. Product
implementation remains stopped. The earlier implementation goal is paused. This amendment
supersedes the T18 completion verdict and the unstarted T19–T20 continuation.
The user subsequently requested small tests before deciding whether the methods
are worth implementing. That authorizes isolated diagnostic/test code and
serialized forced model probes, not production/default changes. Future product
tasks remain unchecked until implementation is requested again.

Related: [plan](plan.md), [tasks](tasks.md),
[research and historical evidence](implementation_notes.md).

## Goal

Make the installed Gxma 4-bit checkpoint usable through 20,000 total conversation
tokens on the 24 GiB M4 Pro with the user's ordinary desktop applications open:
attempt interactive loading regardless of OS memory estimates, retain actual
hot-weight locks, eliminate new swapping and warning pressure in the measured
desktop workload, and ship repeatable ordinary decode and prefill improvements
while preserving bit-for-bit logits and same-seed output. Research completion
and rejected experiments do not constitute achievement of this product goal.

## Confirmed scope and restrictions

- Checkpoint: ~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020;
  freeze its manifest, payload identities, source, binary and environment.
- 20,000 tokens includes prompt/history, template tokens and generated replies.
  Keep the 32,768 default intact. Explicitly qualify the user's 20k configuration
  using KAPLUMBA_CONTEXT_LIMIT=20000 and separately characterize default-32k
  allocation at a 20k workload. Never silently shorten conversation history.
- Preserve every sampler-input logit bit, generated ID and same-seed response.
  Keep the model, vocabulary, existing FP16 boundaries and compiler math mode.
  No requantization, KV quantization, speculation, approximate attention,
  changed reduction order or tolerance-based acceptance.
- Keep all selected hot layer/head weights actually locked. No deliberate
  unlocking, hot duplicate, raised OS wire limit or application termination.
  A real lock/allocation failure remains visible; forced chat still attempts
  loading with a warning instead of rejecting an OS forecast.
- Keep one model instance, the engine-owned GPU lock, scripts/gpuq serialization,
  bounded online-softmax attention, fixed scratch, and Rust/raw Metal product
  code. No O(L²) scores, context-sized activation scratch or retained pool.
- The D1 amendment ran no new full-model tests. The subsequent PF1–PF4
  feasibility phase may use diagnostic code and small full-model probes.
  It implements no production feature or default change.
  Existing user changes and other specifications remain outside this edit.
- The primary implementation path keeps separate FP16 K/V arrays. A proposed
  lossless shared-projection representation is optional pending the user's
  answer below; its predicted saving is not required or counted as delivered.

## Corrected evidence and credible route

The prior claim that a measured 20k working set exceeded RAM by 293,856,316 B
was wrong. That number subtracts physical RAM from a **32k admission estimate**
which already includes 6,227,702,580 B of policy reserves. It is neither a
measured 20k peak nor a physical impossibility proof. T9 did observe new global
swap-outs and one incomplete lock, so memory acceptance remains unmet.

Likewise, low top-unused memory and memory_pressure -Q's free percentage are
not Activity Monitor pressure colors. On this installed system the pressure
sysctl returned 1 (normal), despite very little top-unused memory. The next
qualification must sample actual pressure state as well as swap counters.
Historical swap byte conversions also require verification against the sampled
page size; retain their raw counter deltas as authoritative.

The following are distinct evidence levels, not promised combined results:

| Mechanism | Evidence now | Expected benefit and boundary |
|---|---|---|
| Explicit 20k capacity ceiling | Existing source clamps full KV to the requested ceiling; T9 used 32k | Calculated 226,619,400 B less steady KV at 20k than T9; no effect on the locked-weight startup floor |
| Share Q with gate and attended with up | Source lifetime analysis; not implemented or tested | Calculated 67,108,864 B less 1024-row scratch; diagnostic taps need independent preservation |
| Exact Direct-A long prefill | T15: exact final logits on five lengths; 8.50–11.04% forward gain | Best prefill lead; still needs production chat, all decode rows, residency and TTFT qualification |
| Existing transform reuse plus exact QKV grouping | F2 local exactness; T14 exact model fixture and +0.99% fusion over reuse-only | Best bounded decode lead; measure three arms against actual shipped defaults; no arbitrary 5% minimum |
| Optional shared-projection KV representation | Source-derived design only | About 608,000,000 B additional saving at an exact 20k ceiling; bit identity and cost are unproved |

The first two mechanisms would reduce T9's 19,147,729,668 B ledger subtotal to
18,854,001,404 B, before unaccounted driver/CPU/OS overhead. That is an
allocation calculation, not a measured peak or a no-swap guarantee. The optional
representation would lower that subtotal further to 18,246,001,404 B if proven.
Neither KV nor large-prefill scratch savings solve startup pressure before
those allocations exist. Startup and long-turn fit must be proved separately.

## Requirements

1. **R1 — Repair the baseline before judging feasibility.** Record actual
   context ceiling, cache capacities, unique backing, lock results, phase
   allocations and OS pressure. Replay explicit 20k and default-32k ceilings
   without confusing a policy reserve with an allocation or deficit. Identify
   load-only, warmup, prefill, growth, decode, reset and unload peaks separately.
2. **R2 — Force interactive loading.** CLI/server chat must attempt loading
   regardless of host forecast or unavailable host counters. Preserve warnings,
   real OS errors, full lock requests, and lock ownership through model life.
   No benchmark-memory threshold becomes a new product load gate.
3. **R3 — Remove unnecessary KV slack.** Qualify the existing explicit-20k
   ceiling first. If default-32k over-allocation needs a product change, bound
   long-context full-cache growth slack without lowering the context limit or
   changing key order, positions, precision or default sliding-history policy.
   Count extra migration time and old/new allocation overlap.
4. **R4 — Reuse dead scratch storage.** Validate Q/gate and attended/up sharing
   only where capacities and lifetimes permit. Reuse the same tracked Metal
   buffer objects, preserve stage taps, and introduce no new per-token fences,
   allocations or changed kernel arithmetic. Measure unique backing once.
5. **R5 — Resolve startup pressure on its own evidence.** Attribute any failed
   mlock and load-only pressure to the owning phase, range, OS wire constraint
   or live resource. Release only demonstrated dead temporaries. Do not invent
   a large duplicate or claim KV savings fixed a load-only problem. Retry a
   lock only after a demonstrated transient cause has been removed.
6. **R6 — Qualify prefill in the actual application.** Compare existing Direct-A
   against the current caller's real route. Preserve short-query/tail fallbacks.
   Measure first-visible TTFT, model pp/s, first/subsequent turns and cold
   prompts through near-20k without prefix reuse. Match memory preparation and
   report excluded setup time. Full-model parity must include later decode.
7. **R7 — Qualify decode against the shipped baseline.** Compare default,
   transform reuse only, and reuse plus existing exact QKV grouping. Distinct
   SUH transforms and missing-V full layers retain correct offsets/fallbacks.
   Measure ordinary greedy and sampled decode with short and long histories.
8. **R8 — Accept reliable gains of any size.** Require an application gain
   beyond A/A variation with a positive paired confidence interval, independent
   repetitions, and no material regression in another required metric. Remove
   the unsupported 5% cutoff. Existing +0.99% is a lead, not a new qualification.
   No absolute token rate is promised before measurement.
9. **R9 — Prove exactness and path reachability.** Use production routes and
   real shapes/offsets/tails; compare raw FP32 and materialized FP16 boundaries,
   every sampler-input logit row, IDs and seeded output. Sabotage the actual
   candidate and selector, require a diagnosable failure, restore and rerun.
   Corrupting a JSON route field proves the reader, not the production route.
10. **R10 — Use valid physical-memory evidence.** Capture raw page size,
    cumulative swap-out deltas, swap occupancy, pressure level, compression,
    wired memory, allocation identities and process observations. Interpret
    accounting overlaps explicitly. No guessed task_info ABI, percentage-to-
    color conversion, or single-counter footprint claim.
11. **R11 — Preserve lifecycle semantics.** Exercise growth/window/chunk
    boundaries, 20k total tokens, reset, repeated turns, EOS, cancellation,
    output errors, allocation/lock failures, rollback and unload/reload. Never
    release resources still referenced by deferred commands.
12. **R12 — Close outcomes, not just experiments.** Keep the spec unmet until
    memory, residency, exact decode gain and exact prefill/TTFT gain are shown.
    A rejected candidate closes its experiment only. If the measured mandatory
    load floor plus the frozen desktop demand cannot fit, report the remaining
    required change; do not relabel infeasibility as product completion.

## Acceptance criteria

- **AC1 — Startup and 20k fit:** in the recorded ordinary-desktop workload,
  cold/warm loads, full 20k growth, subsequent turns, reset and unload/reload
  add no swap-outs or swap-used increase, remain at normal OS pressure, and
  corroborate Activity Monitor's graph. Record background controls and rerun
  contaminated trials. Pre-existing swap need not be zero. No apps are closed
  to pass the primary workload. Quiet-machine results are separate controls.
- **AC2 — Full real locks:** all 16,059,351,040 selected unique hot-page bytes
  for this checkpoint are locked and held through inference. No duplicate hot
  allocation, bulk cold embedding/vision residency, or hidden lock shortfall.
  Failure still warns and attempts the user-requested forced load.
- **AC3 — Demonstrated memory reduction:** actual allocations confirm the 20k
  capacity saving and any retained scratch reduction, while measured phase
  peaks and source-backed accounting explain their effect. Do not require the
  optional compact-KV saving or substitute calculations for OS observations.
- **AC4 — Both speed goals:** at least one retained ordinary decode improvement
  and one retained prefill/first-visible-TTFT improvement pass R6–R9 against
  actual product defaults, including long history and same-seed output.
  A benefit only in a standalone projection or model-forward timer is partial.
- **AC5 — Integrated exactness/lifecycle:** the combined candidate passes R9
  and R11, including caller routing, failure cases, mutation failures and
  per-task commits. Independent candidates passing separately is insufficient.

No OS-memory forecast gates forced interactive loading. Benchmark validity and
acceptance still depend on observed locking, pressure and swap behavior. A
capacity guarantee applies to the recorded desktop envelope, not arbitrary
future applications consuming all remaining RAM.

## Open questions

- Optional extension only: may future implementation use a lossless shared-
  projection KV representation that reconstructs every existing FP16 K/V bit?
  The question was sent to the user on 2026-10-23. Until answered, separate
  FP16 arrays remain the primary scope and no compact-KV implementation is
  authorized by this amendment.

All other user constraints are already confirmed. Whether the proposed savings
suffice and whether the speed leads survive qualification are explicit evidence
obligations, not silently assumed answers.

## Pre-implementation feasibility screen

Before product work, use PF1–PF4 to check real cache/scratch buffer lengths,
exact output from a test-only scratch-sharing prototype, Direct-A short/1k
prefill and visible TTFT, and default/reuse/reuse+fusion ordinary decode.
Use a separate worktree/target for private test access or deliberate mutations;
preserve the main tree's product sources and defaults. Capture actual route
selection, selected-path mutation failures, A/A controls, timings, locks and
OS counters. Do not load a second model or run the full multi-length 20k
acceptance matrix merely to screen a method.

Publish a per-method verdict: proceed to implementation qualification, reject,
or insufficient evidence. Buffer savings and short exactness screens cannot
prove startup/20k no-swap behavior, and small timing screens are not product
promotion. Optional compact-KV production scope remains unapproved.
