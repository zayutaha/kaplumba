# Implementation notes — sustained 42/47 tok/s

Parent spec: [`../splash-iq3-expert-prefetch-50tps/`](../splash-iq3-expert-prefetch-50tps/).
This file is append-only. It is written as work proceeds, not at the end.

## 2026-11-03 — post-prefill decode-budget transition

- Current user goal is 42–47 tok/s; this supersedes the later 50 tok/s note
  below. The current valid native screen remains 11.2817 tok/s.
- Splash checkout `/private/tmp/splash-s2-integrated` was clean at `a8db468`.
  `RuntimeResources::modelContext()` passed only `MemoryGovernor::allocationAdmission`
  into the runtime. The runtime tried growth after prefill release, but the
  governor's decode-phase transition existed only in startup bootstrap; growth
  could therefore be refused against the startup cap.
- Added `expertDecodePhaseTransition(releasedBytes)` to the runtime context.
  The prompt completion path passes the byte count only when
  `releaseSharedPrefillArena` confirms release. RuntimeResources caps the new
  limit at decode cap, configured cap, and startup budget plus measured bytes.
  Missing release or a refused transition retains the current arena. No larger
  cache profile is approved; T2.2's physical footprint/swap gate remains.
- Focused build and checks passed with
  `BUILD=/private/tmp/splash-15-root-build`: `runtime-resources --expert-growth`,
  `runtime-resources --expert-growth-refusal`, `memory-governor`, and
  `runtime-bootstrap`. Fail-first replaced the transition callback with an
  unconditional refusal; growth test failed with `the expert store did not grow
  after the completed prefill`. Restored source and all four checks passed.
  Full `runtime-resources` run still fails before the focused fixtures because
  startup reports insufficient free memory (host telemetry says 0 MiB
  reclaimable); not evidence against the focused transition behavior.
- This change fixes a growth admission blocker; it provides no throughput
  result. Do not run a larger-profile live benchmark until the capacity and
  max-context memory gates are reconciled.
- The exact IQ3_S checkpoint named by the screen is absent from
  `~/.kaplumba/models` and the Hugging Face cache. The local model inventory has
  Gemma 4 repacks and a 1.1 GB Qwen draft only; internal volume has 29 GiB free.
  No checkpoint was downloaded. The integrated Splash binary was rebuilt with
  T1.4g at `/private/tmp/splash-15-root-build/splash`, SHA-256
  `748fa7740550c4c9d175d88c8560c6916440635c4d64103637ae33a9046ce5df`.

## 2026-11-03 — release-aware cache and read-demand screen

- Revalidated the exact Qwen IQ3_S checkpoint is still absent and no model
  process is running. Internal volume has 29 GiB free; no model was downloaded.
- The existing capacity solver with the full 1,988,165,632 B release as an
  explicit scenario projects L2=2,816 at 11,960,631,296 B exact arena, with
  only 142,456 B max-context slack. L2=2,817 exceeds the projected OS cap by
  2,020,232 B. Release amount and +200 MB context growth remain unverified live.
- Historical synthetic one-cycle lookahead at L1/L2 60/2,816 projects 18.228 GB
  demand (80/70) and 17.949 GB (90/80); neither meets 42 at assumed 4.8 GB/s.
  A perfect one-step trace oracle at this capacity still projects 17.638 GB,
  requiring 5.99 GB/s for 42; predictor training alone cannot close the gap.
  At 60/3,584, 80/70 projects 12.944 GB and meets the 42 read-byte budget, but
  exact max-context footprint is 20.403 GB, 1.612 GB over the OS cap. At
  40/3,584, demand worsens to 19.564 GB. Results and exact commands are in
  `evidence/t2.2-memory/post-prefill-capacity-20261103.md`.
- Exact per-layout optimizer at an 11.961 GB arena cap / L1=40 returned 24.157
  GB decode source demand, 8.256 GB (31.83%) below its uniform comparison
  allocation; still above target. This is a paired 128-output replay with no
  predictor, read amplification or physical timing.
- Action: 2,816 slots need a larger effective resident set or a different
  physical-read strategy; the one-step oracle cannot meet 42. The 3,584-slot
  cache needs a separately measured ≥1.612 GB physical saving. Live memory and
  throughput gates remain unrun pending the checkpoint path.
- Hugging Face's official model card lists IQ3_S as 54.8 GB transformer weights
  plus a 28.8 GB n-gram shard (83.6 GB download). With only 29 GiB free, fetch
  is not viable on this internal volume; the user was asked for an existing
  checkpoint path.

## 2026-11-02 — spec drafted; 50 target superseded

- New spec `spec/splash-iq3-sustained-42-47tps/` supersedes the parent R8 50.0
  tok/s acceptance target. The parent's correctness, exactness, memory,
  one-process, trace and evidence rules remain in force. No result here may be
  called 50 tok/s.
- User decision: aim for **42.0 tok/s minimum** and **47.0 tok/s target**,
  sustained across contexts, not bursts. 42 is the release floor; 47 is the
  target where the measured compute envelope permits.
- Current measured baseline remains 11.0–11.5 tok/s. The trace-derived
  zero-host-gap compute envelope is 2.642 s / 128 outputs = 48.44 tok/s.
  Therefore 47 is below the compute ceiling; the binding resources are demand
  bytes at the device rate and exposed host/read time.
- At 5 GB/s, 42 needs ≤15.24 GB per 128 outputs; 47 needs ≤13.62 GB.
- Two-tier replay on the complete 128-token paired trace (`slot-events.jsonl.gz`,
  request 1 decode, 2.1 MB/slot proxy):
  - 60/3,400 LRU: 7,213 misses / 15.15 GB.
  - 60/3,400 + T4 L2 lookahead (61.5/54.75): 7,014 / 14.73 GB.
  - 60/3,500 + T4: 6,740 / 14.15 GB.
  - 60/3,584 + T4: 6,345 / 13.32 GB.
  - 60/3,584 + 80/70: 6,105 / 12.82 GB. **Mislabeled:** 12.82 GB is the
    90/80 row; the actual 80/70 value is 12.944 GB (6,164 misses).
  - 60/3,584 oracle: 6,090 / 12.79 GB.
- Projected at 5 GB/s: 60/3,400 T4 = 2.946 s = 43.5 tok/s; 60/3,584 T4 =
  2.665 s = 48.0; 60/3,584 80/70 = 2.564 s but compute floor 2.642 s = 48.4.
  The 47 target therefore needs the 60/3,584 profile at ≤2.0% overhead. The
  3,500 + improved-predictor route is withdrawn: 13.862 GB = 46.17 tok/s at
  5 GB/s before overhead.
- Memory arithmetic (base 17.151 GB at 9,200 MiB; prefill 1.988 GB freed):
  - 60/3,400 cache 13.188 GB → 18.704 GB = 17.42 GiB (fits by 0.08 GiB).
  - 60/3,500 cache 13.398 GB → 18.914 GB = 17.61 GiB (needs 0.12 GB).
  - 60/3,584 cache 13.574 GB → 19.091 GB = 17.78 GiB (needs 0.30 GB short
    context). **Superseded targets:** 0.55/0.75/0.95 GB at max context; the
    3,584 target is 103% of the 0.924 GB reserves and is conditional.
  With the higher observed base 17.447 GB, add ~0.30 GB to each requirement.
- **Historical draft risk (superseded below):** the 5 GB/s external SSD was
  **not attached**. `diskutil list`
  shows only the internal Apple SSD AP0512Z. Internal random `F_NOCACHE`
  rates: ~3.35 GB/s at 1 MiB, 4.80–5.31 GB/s at 4 MiB. The model's expert
  extent is 2.1 MB, so the 5 GB/s claim must be measured at 2.1 MB, not assumed
  from the 4 MiB number. If 2.1 MB <4.85 GB/s, the 42 path requires the grouped
  4.2 MB repack; if that also fails, 42 is not reachable on this hardware.
- **Design decision:** L1/L2 are policy tiers over one global slot arena, not
  two payload copies. A literal separate L2 would copy 2.1 MB on every
  promotion: 13.4k hits × 2.1 MB ≈ 28 GB per 128 outputs, plus ~43 GB on
  insertion, which would consume the 2% overhead budget. The block kernel must
  address the resident slot through a per-block slot map; a hit is a slot
  claim, not a copy. This is the largest code change in Stage A.

## Dead ends and prior negative results (carry forward)

- T7.3af.2 prefetch admission A/B: enabled 11.648/11.521 (median 11.584);
  disabled 11.540/11.318 (median 11.429); demand 26.38/26.39 GB; prefetch
  5.23 GB; unused 2.52 GB; 75.3% hit both. Null. The flag only disables
  candidate admission, not built-in speculative prefetch/readers.
- Adjacent expert-ID coalescing is rejected: routed experts are too scattered.
  Spatial screen: mean density 0.048; only 8.5% of experts have a neighbour
  within 1 ID; 5-window read amplification 4.098×, 6-window 4.709×, 8-window
  5.818×. A 5 MB group must be learned/co-routed, not ID-adjacent.
- Plain OS page cache is insufficient: 7.25% hits at 4.3 GB over demand misses;
  eviction refresh is the missing mechanism. Page-cache mode was 7.0–7.5%
  slower than `F_NOCACHE=1` on the current profile (T7.3v), so it is a
  diagnostic, not the acceptance path.
- Victim-cache replay with exact ARC evictions: 2.15 GB L2 cuts SSD misses
  22.6%; 4.3 GB 45.6%; 6.45 GB 58.9%. The 60/3,400-3,584 profiles above are the
  follow-up with L2 protection.
- 50 tok/s on the 24 GB box with a 5 GB/s device is not supported by the
  measured traces: best oracle at 60/3,500 was 47.1; 60/3,584 oracle 50.0 only
  before overhead and before the memory cap. This spec deliberately does not
  promise 50.

## Commands used for the projections

```bash
# Synthetic two-tier / lookahead replay (offline only)
TRACE=spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz
L1_PROTECT=0 L2_PROTECT=1 \
  ruby spec/splash-iq3-sustained-42-47tps/tools/lookahead_cache.rb \
    "$TRACE" 1 60 3584 0.615 0.5475 42
```

```bash
# Device check (no model loaded)
diskutil list
system_profiler SPStorageDataType
# internal random extent harness source copy (T0.2 runs it on AP0512Z)
cc -O2 -o /tmp/iq3-extent spec/splash-iq3-sustained-42-47tps/tools/iq3_extent_bandwidth.c
```

## T0.1 — parent evidence and replay tools

- Moved `lookahead_cache.rb`, `spatial_locality.rb`, `two_tier_cache.rb` and
  `victim_cache.rb` from `scratch/` to the new spec's `tools/`; copied the
  extent C harness beside them and verified its hash against the parent copy.
- Moved nine replay result snapshots into `evidence/t0.1-parent/`; the source
  `scratch/` copies matched by SHA-256 before removal. Raw T7.3af2 and extent
  evidence remains in the parent spec folders.
- `ruby -c` passed for all four replay tools and the new test. The focused suite
  passed: **5 runs, 25 assertions, 0 failures**. This included exact replay
  counts/bytes and `cc -fsyntax-only` for the extent harness.
- Fail-first: changed the saved `two-tier-hard50.json` baseline miss count from
  14,692 to 14,693. The focused test failed at `assert_equal`, showing expected
  14,693 vs actual 14,692. Restored the file; SHA-256 is
  `01378ed3707f576aee89664eb4ab8a9eab8685ca97e9450d5b536301214bc79b`; the
  targeted equality test then passed (1 run, 2 assertions).
- The first suite attempt compared against the wrong historical sweep
  (`two-tier-results.json`) and looked for the 3,584 row in
  `lookahead-l2-results.jsonl`, which only contains 3,300/3,500 rows. Updated
  the checks to use `two-tier-hard50.json` and the 3,584 row in
  `lookahead-47-results.jsonl`; the full suite then passed.
- Scoped whitespace check passed for the new spec files, tools, tests and extent
  harness. The raw T7.3af2 receipts contain blank lines at EOF; those originals
  were preserved byte-for-byte rather than reformatted. Only the intended
  evidence/tool/spec paths are staged; pre-existing unrelated untracked files
  remain untouched.
- No model process or GPU was used.

## Open items

- T0.2b's new extent/mixed-load benchmark was waived by the user. Use 4.8 GB/s
  as a planning assumption only; native `/status` acceptance is authoritative.
  Historical ~4.1 GB/s at ~2.1 MB and 4.80–5.31 GB/s at 4 MB remain context.
- Measure the actual per-layout slot bytes; the 2.1 MB/slot figure is a proxy.
- Measure the 8k-context KV/state footprint; the memory table is a 128-token
  projection.
- At the assumed 4.8 GB/s, 3,584 + synthetic 80/70 leaves only ~0.97% allowed
  overhead for 47. A real predictor and native acceptance are still missing.
- The real T4/80/70 predictor records and replay are not captured yet; only the
  synthetic 61.5/54.75 bound exists.
- Phase-aware plan validation and refusal-safe post-prefill growth are
  implemented. The live max-context footprint/swap gate is pending; the current
  17.996 GB startup budget cannot hold a 13.188+ GB arena plus 1.988 GB prefill.

## External review status

- **Completed 2026-11-02.** Codex/Terra (`gpt-6.1-terra`, read-only) and Gemini
  3.8 Flash (`agy`, plan mode) reviewed `spec.md`, `plan.md` and `tasks.md`.
  Neither ran the model or edited the worktree. Full critiques:
  `reviews/codex-terra.md` and `reviews/agy-gemini-3.8-flash.md`. The raw Codex
  stdout (1.1 MB) is not kept; the 9.7 KB final critique is the evidence.

## 2026-11-02 — T1.4d growth refusal fix and functional smoke

- Splash commit `3ae6bd4` fixes the post-prefill growth path. It checks the net
  allocation while the old arena is live, releases only after admission, and
  restores the old capacity when the second admission refuses. `ExpertStore`
  marks replacement buffers live before rebinding/filling so post-commit errors
  propagate instead of attempting an invalid restore.
- Growth also exposed a dangling binding: `readMoeBlock()` returned a local
  `BlockMoeWeights` whose address the store retained. It now fills the final
  layer-owned object by reference. The Qwen3.6, Qwen4Exp and Flint loaders bind
  after the object is stable.
- `MemoryAudit` now accepts zero shared-prefill allocation after release while
  still requiring backend/device high-water measurements. This is the measured
  post-prefill state, not a missing sample.
- Verified build identity: `src-cb31a83dd54cefa5f4f9327350fe69dc28a92d9e3563a32c49408adee9394c18`.
  `verify-build-identity`, `model-execution-plans`, `memory-audit`,
  `runtime-resources --expert-growth`, `runtime-resources --expert-growth-refusal`
  and the full `expert-store` suite passed.
- Fail-first: disabling the growth-admission preflight made the refusal test
  fail with `unable to restore the expert arena: host memory reserve protected`.
  Requiring nonzero shared-prefill bytes made the post-release audit fail with
  `missing_measurement`. Both checks passed after restoring the fixes. The
  earlier runtime growth regression failed before the fix with
  `expert memory is not released`.
- A full `runtime-resources` run is still not green: it fails earlier in the
  existing injected `HostMemory{0,0}` reserve fixture. Do not report that suite
  as passing.
- With matching schema-v7 server code, one short served request after the fix
  reached Ready and returned “Okay”. It reported about 3.44 tok/s for the tiny
  request; this is functional evidence only. Swap rose about 100 MB during the
  run. The server was stopped; no model process remains. No max-context
  footprint, zero-swap, 42 tok/s or 47 tok/s acceptance was established.
- User's latest storage instruction: internal AP0512Z only, assume 4.8 GB/s for
  projections, and do not run a new extent benchmark. T0.2b is waived; this
  assumption is not a measurement.
- T1.4d remains in progress only for live max-context footprint/swap proof;
  that acceptance belongs with T2.2. The refusal-safe runtime path and short
  functional smoke are complete.

## 2026-11-02 — post-review corrections (T0.0)

Both reviews returned "neither 42 nor 47 established" and found the same P0
errors. The corrections below are now in `spec.md`, `plan.md` and `tasks.md`.

1. **Predictor mislabel.** `12.8205 GB` is 90% coverage / 80% precision, not
   80/70. Real 80/70 at 3,584 slots is **12.944 GB** (6,164 misses); 80/70 at
   3,500 is **13.862 GB** = 46.17 tok/s at 5 GB/s before overhead. The
   `3,500 + 80/70` route to 47 is withdrawn; 47 is 3,584 only.
2. **42 ladder.** A single 4.85 GB/s gate with 3,400 leaves 0.35% headroom and
   fails. The 42 profile is 60/3,500 at ≥4.85 GB/s; 3,400 at ≥5.00 and 3,584 at
   ≥4.53 are fallbacks, each with ≤3.5% measured overhead. 3,500 at 4.85 allows
   4.4% overhead; at 5.0 it allows 7.7%.
3. **Memory targets.** 0.55 GB (3,400), 0.75 GB (3,500), 0.95 GB (3,584). The
   identified reserves are 0.924 GB; 3,584's target is 103% of them, so it is
   conditional on ~0.026 GB of proven additional savings and a measured 8k
   peak. The 0.40/0.90 numbers in the draft are obsolete.
4. **Engine budget.** Startup hard budget is **17.996 GB**, not 18 GiB; the
   10,500 MiB startup was refused with a 952.8 MB deficit. The plan is
   phase-aware: prefill ≤17.996 GB; decode ≤**18.75 GB**; OS cap 18.790 GB
   (17.5 GiB); live guard 19.327 GB (18 GiB). The guard is not disabled.
5. **C3 context.** 8,192 prompt + 1,024 generation exceeds the 8,192-token
   limit. C3 is **7,168 prompt + 1,024 generation = 8,192 total**; the
   8,192-prompt + 1-token run is max-prefill/memory only.
6. **Synthetic predictor.** The replay randomly samples actual next-cycle
   routes and invents false positives. It is an optimistic **synthetic
   61.5/54.75 retention bound**, not a T4 measurement. T0.6 must replay the
   real predictor records before 42/47 demand is claimed.
7. **Group physical bytes.** A 4.2 MB group filling two 2.1 MB slots is 2.0×
   amplified if one expert is unused. Gates are total physical bytes ≤15.24 GB
   for 42 and ≤13.62 GB for 47; at 1.2× the useful demand must be ≤12.70 GB /
   11.35 GB. Current 3,584 synthetic demand is 13.3 GB, so the group needs a
   ≥15% useful-demand reduction for 47. It is conditional, not a rescue.
8. **Sustained proof.** Four disjoint 256-token windows can hide stalls.
   Acceptance uses rolling 256-token windows with 50% overlap, full-run
   coverage, gap distributions and 4,096-token burns; 1,024 tokens is a
   minimum, not a sustained proof.

T0.0 checks: both review files exist; stale-claim searches found no old
0.40/0.90 GB targets or incorrect overhead inequalities in the governing
documents; `git diff --cached --check` passes. An inline Ruby arithmetic check
recomputed the 42 rate ladder (4.807/5.002/4.525 GB/s) and allowed overheads
from the 128-token budgets. No project tests or model benchmarks were run; this
task changes specification and evidence files only.

Status: **42 is the committed floor; 47 is the conditional target.** No model
was loaded, no benchmark was run, and no code changed in this review step. The
5 GB/s SSD is absent, so T0.2 remains blocked; the internal SSD rates are not a
substitute. T0.0 was committed as `ec2a2536`; T0.1 was committed as
`6162f60a`. T0.2 is next, pending the external SSD.

## 2026-11-02 — T0.3a source/accounting pre-audit

- Source reviewed read-only at `/private/tmp/splash-s2-integrated`, HEAD
  `a26a4184a91ebd3d992ebe801f81039880fc3086`. No model, GPU, or source changes.
- **Correction:** `pipelineReserveBytes` (268,435,456 B) and
  `runtimeOverheadReserveBytes` (536,870,912 B) are `MemoryPlan` accounting
  bounds (`runtime/engine/MemoryPlan.cpp:458-471`). `MemoryAudit.cpp:59-64,
  137-165` uses them to bound unclassified allocations; they are not buffers
  the process can release. The combined 0.805 GB cannot count as reclaimed.
- State staging (118,751,232 B in the receipt) is a real allocation
  (`QwenState.cpp:261-265`) used to stage state-file writes
  (`QwenState.cpp:191-212`). No safe release path is established.
- Prefill scratch (1,988,165,632 B) is real, but `Qwen4Steps` retains its
  prefill/decode buffers (`Qwen4Steps.cpp:176-185,210-212`), and `PrefillArena`
  retains `base_` and views (`RuntimeArenas.hpp:219-259`). A persistent chat
  runtime needs prefill for later prompts. Release requires restore/recreate,
  view rebuilding, RoPE/counter/zero reinitialization, and corrected runtime
  reporting (`Runtime.cpp:3823-3826`). It is not currently reclaimable.
- Matched 9,200 MiB evidence: `phys_footprint` 17,287,516,552 B;
  `streamed_experts.arena_bytes` 8,669,642,752 B;
  `staging_bytes` 880,803,840 B; `target_weights_bytes` 13,511,181,072 B;
  shared prefill 1,988,165,632 B. Target loading records allocation delta
  around expert-store creation (`QwenTargetLoader.hpp:195-205`), so do not add
  the store arena/staging a second time to target weight bytes.
- Replacing only the measured arena with the 2.1 MB/slot proxy and assuming
  full prefill release gives 19.818/20.028/20.204 GB for 3,400/3,500/3,584,
  before max-context growth. Against the 18.790 GB OS cap, this is already
  +1.027/+1.237/+1.413 GB. Adding the unverified +0.2 GB context estimate
  gives +1.227/+1.437/+1.613 GB. Exact layout sizing and live max-context
  measurement remain required. Calculations and source line references are in
  `evidence/t0.3-memory/source-preaudit.md`.
- The former 0.55/0.75/0.95 GB reclaim targets and “fits inside reserves” claim
  are withdrawn. No cache profile is memory-approved. T0.3a source audit is
  complete; T0.3b exact per-layout sizing and a physical-savings inventory are
  pending. If no real savings/profile fits, 42 and 47 are memory-blocked; do
  not proceed as though the earlier budget arithmetic proved feasibility.
- `git diff --check` and an independent byte arithmetic check are the scoped
  validation for this documentation/source-audit step. No project test or
  model run was made.
- T0.3a evidence/spec commit: `ffb2f419`.

## 2026-11-02 — T0.4 configurable trace maximum

- Implemented in Splash worktree `/private/tmp/splash-iq3-trace-stream`, branch
  `work/iq3-trace-stream`, based on `a26a4184a91ebd3d992ebe801f81039880fc3086`.
  Feature commit `5564343` was cherry-picked into the active
  `/private/tmp/splash-s2-integrated` branch as `0b994a4`.
- Added shared strict byte-limit parsing in `runtime/BoundedTrace.hpp` with a
  configurable maximum of 4 GiB. Decode, MoE route/predictor and expert-slot
  traces use it. Existing defaults remain unchanged; slot-trace writes reserve
  footer space so the end/truncation record can be emitted.
- File-backed `BoundedTrace` stress test streamed 1,000,000 events under a
  32 MiB cap and verified every record, count, clean footer and final size.
  Decode/MoE tests cover maximum, malformed, below-minimum and above-maximum
  settings. The synthetic ExpertStore test checked configured cap headers and
  clean slot-trace completion.
- Fail-first: changed the upper-bound condition to accept every value. The MoE
  test failed with `trace limit accepted a bound above the cap`; restored the
  validation and reran the focused suite successfully.
- Commands and outcomes:
  `make BUILD=/private/tmp/splash-iq3-trace-stream-build /private/tmp/splash-iq3-trace-stream-build/engine-tests/decode-trace /private/tmp/splash-iq3-trace-stream-build/engine-tests/moe-trace`
  followed by both test binaries; then
  `make BUILD=/private/tmp/splash-iq3-trace-stream-build /private/tmp/splash-iq3-trace-stream-build/engine-tests/expert-store`
  and
  `MTL_SHADER_VALIDATION=1 /private/tmp/splash-iq3-trace-stream-build/engine-tests/expert-store /private/tmp/splash-iq3-trace-stream-build/splash.metallib --prediction-trace`.
  All passed. ExpertStore emitted a non-fatal missing host-step metallib
  warning; the synthetic test still passed. No model was loaded.
- Rebuilt and re-ran on the active Splash source branch with a separate build
  directory `/private/tmp/splash-s2-integrated-build`:
  `make BUILD=/private/tmp/splash-s2-integrated-build /private/tmp/splash-s2-integrated-build/engine-tests/decode-trace /private/tmp/splash-s2-integrated-build/engine-tests/moe-trace`
  and both binaries passed; then built and ran
  `MTL_SHADER_VALIDATION=1 /private/tmp/splash-s2-integrated-build/engine-tests/expert-store /private/tmp/splash-s2-integrated-build/splash.metallib --prediction-trace`.
  The synthetic ExpertStore trace test passed. No model was loaded.
- T0.4 proves configurable bounds and file streaming, not that an actual
  1,024-output, max-context capture fits. T0.5b must set explicit limits and
  validate every live trace's completeness markers and reconciliation.

## 2026-11-02 — T0.3b exact sizing and memory gate

- Added `tools/iq3_layout_bytes.rb` and its JSON inputs from Splash source
  commit `a26a4184a91ebd3d992ebe801f81039880fc3086`. The calculator reproduces
  the observed current arena exactly (8,669,642,752 B); exact provisional
  arenas are 13,187,235,840 / 13,396,606,976 / 13,573,210,112 B for L2 3,400 /
  3,500 / 3,584. L2 slots are apportioned across the seven layouts by block
  count with largest remainder; this is a sizing assumption, not a
  trace-optimized distribution.
- With the measured 17,287,516,552 B baseline, replacing only the current arena
  and assuming all 1,988,165,632 B prefill scratch is released gives
  19,816,944,008 / 20,026,315,144 / 20,202,918,280 B. Adding the unverified
  200,000,000 B max-context KV/state estimate gives OS-cap excesses of
  1,226,462,088 / 1,435,833,224 / 1,612,436,360 B. The projected footprints
  also exceed the live guard. Full calculations and the negative memory-gate
  result are in `evidence/t0.3-memory/layout-report.md` and `layout-report.json`.
- Physical-savings audit: pipeline/runtime reserves are accounting bounds,
  state staging and ExpertStore staging are live, and prefill scratch lacks a
  release/restore path for repeated prompts. Even the full ExpertStore staging
  allocation (880,803,840 B) is smaller than the smallest projected max-context
  gap and is required on misses. No safe current saving closes the gap.
- Tests: `ruby -c spec/splash-iq3-sustained-42-47tps/tools/iq3_layout_bytes.rb`
  and `ruby spec/splash-iq3-sustained-42-47tps/test/iq3_layout_bytes_test.rb`
  passed (3 runs, 24 assertions). Fail-first changed the 3,400-profile expected
  arena by +1 byte; the test reported expected `13187235841`, actual
  `13187235840`; restored and reran successfully. No model/GPU.
- Decision: T0.3b is complete as a negative gate. Memory-dependent cache work
  stays blocked until a smaller profile passes replay or an actual owned
  allocation change is demonstrated. The throughput profile estimates remain
  hypotheses only. T0.3b evidence/docs commit: `04c86817`.

## 2026-11-02 — T0.5a trace completeness validator

- Merged the isolated-worktree validator from Splash/Kaplumba task branch
  `work/iq3-trace-validate`; main-repo commit `d189762a`.
- `tools/iq3_trace_validate.rb` streams plain/gzip JSONL and validates the
  existing begin/end, byte-limit, event-count, dropped and truncation fields.
  It checks one trace file at a time; it does not prove cross-file token/cycle
  consistency or future 1,024-output capture size.
- Re-ran tests after merge: both `ruby -c` checks pass; test suite passes with
  7 runs, 70 assertions. Fail-first disabling count equality produced
  `InvalidTrace expected but nothing was raised`; the restored code passes.
- Validated and saved receipts for the committed paired capture in
  `evidence/t0.5a-validator/real-trace-validation.jsonl`: 53 decode cycles,
  53 token events, 23,760 route records and 1,719,897 slot events. No model/GPU.
- The full context/burn capture remains T0.5b, pending device/memory gates.

## 2026-11-02 — T0.7a layout-aware grouping tool

- Merged the isolated-worktree tool from branch `work/iq3-group-cluster`;
  main-repo commit `abb9a85c`. The parser reads the current slot-event schema
  and validates pool membership. Pairing stays within `[block,pool]`; matching
  is deterministic greedy by partner use, joint cycles and expert ID.
- Tests after merge: both `ruby -c` checks pass. The focused command
  `ruby spec/splash-iq3-sustained-42-47tps/test/iq3_group_cluster_test.rb`
  passes 7 runs, 34 assertions. Fail-first removing pool partitioning failed with
  expected `[[0,4],[0,9]]`, actual `[[0,0]]`; restored and passed.
- Screened the existing 128-token paired trace at `--min-partner-use 0.8`:
  2,448 route sets, 2,036 pairs, 115,239,600,000 useful bytes and
  119,834,400,000 estimated uncached source-read bytes (1.0399×). Saved output
  to `evidence/t0.7-group-tool/128-screen.json`.
- This model assumes 2.1 MB expert payloads and does not model L1/L2 hits,
  speculation, retries, SSD behavior, or a grouped sidecar. It is exploratory
  and does not establish the group physical-byte gate. Full T0.5b traces remain
  necessary. No model/GPU.

## 2026-11-02 — T1.4a scope split

- Split the Qwen4Steps prefill-buffer lifetime into its own independently
  verifiable task. The target buffer can be released after a completed prompt
  command and lazily recreated for a later prompt; partial prompt chunks must
  retain it. The task does not claim that all 1,988,165,632 B of shared prefill
  memory is reclaimed; `PrefillArena` needs a separate lifecycle change.
- T0.3b remains a negative memory gate: even assuming all prefill scratch is
  released, 3,400/3,500/3,584 profiles exceed the estimated max-context OS cap
  by 1.2–1.6 GB. This code task does not reopen L2 allocation or acceptance.
- Implementation work will run in an isolated Splash worktree with a dedicated
  build directory. No model run is required; verify the buffer release/recreate
  API with the focused Qwen4Steps engine test.

## 2026-11-02 — T1.4a Qwen4 scratch lifecycle implemented

- Implemented in isolated Splash worktree `/private/tmp/splash-prefill-release`,
  branch `work/iq3-prefill-release`, commit `4d9fb2c`; cherry-picked into
  `/private/tmp/splash-s2-integrated` branch `experiment/s2-integrated` as
  `c561775`.
- `Qwen4Steps` releases its shared target prefill buffer and read-ahead vector
  after the final prefill command completes and every batch lane has either
  completed its prompt or produced a terminal result. Partial prompt batches
  retain the buffer. A later valid prefill access recreates the exact buffer
  and clears the zero tensor. Decode scratch stays allocated throughout.
- `Runtime::actualRuntimeMemory()` already reads
  `QwenTarget::allocatedScratchBytes()`, so the reported prefill bytes fall to
  zero with the allocation; no separate status schema change was needed.
- Focused command:
  `make BUILD=/private/tmp/splash-prefill-scratch-build /private/tmp/splash-prefill-scratch-build/engine-tests/qwen4-kernels`
  followed by
  `/private/tmp/splash-prefill-scratch-build/engine-tests/qwen4-kernels /private/tmp/splash-prefill-scratch-build/splash.metallib`.
  Result: `Qwen4 kernel tests PASS`; lifecycle cases cover idempotence, exact
  size, decode-scratch retention, invalid index, lazy recreation, zeroing, and
  lane completion policy.
- Fail-first: replacing the lane policy with “any nonempty batch” failed with
  `prefill scratch release waits for every lane to complete or terminate FAIL`.
  Making `releasePrefillScratch()` a no-op caused four lifecycle failures,
  including retained allocation bytes and uncleared scratch. Both sabotages
  were reverted; the full focused suite passed. No model loaded.
- Rebuilt the integrated branch with
  `make BUILD=/private/tmp/splash-integrated-prefill-build /private/tmp/splash-integrated-prefill-build/engine-tests/qwen4-kernels`
  and reran the binary against its `splash.metallib`; result:
  `Qwen4 kernel tests PASS`. The build directory is separate from both the
  existing Splash worktree and the isolated implementation build.

## 2026-11-02 — T0.6a and T0.7b isolated replay tools merged

- Two independent agent worktrees produced disjoint new files; commits were
  cherry-picked serially into main as `6be47f09` (two-tier replay) and
  `6767ce60` (grouped-source replay). Neither agent edited the other's files.
- Two-tier replay recheck after merge: Ruby syntax passed for tool/test;
  `ruby spec/splash-iq3-sustained-42-47tps/test/iq3_two_tier_replay_test.rb`
  passed 11 runs / 57 assertions. The 60/3,500 replay reproduces 20,438 L1
  misses, 13,523 L2 hits, 6,915 SSD misses and 14,521,500,000 estimated bytes.
  Fail-first protected-victim sabotage failed on the missing L2 hit in its
  isolated worktree. Synthetic predictor mode is labeled synthetic. At the time
  of this original merge, actual predictor events were not supported; T0.6b
  below adds parsing/join support, while captured real-trace replay remains
  pending.
- Group replay recheck after merge: Ruby syntax passed for tool/test;
  `ruby spec/splash-iq3-sustained-42-47tps/test/iq3_group_replay_test.rb`
  passed 9 runs / 62 assertions. Fail-first charging only requested pair bytes
  failed with expected 200, actual 100. The short-trace screen estimates
  39.7614 GB at 3,400 expert slots and 21.6405 GB at 6,464; both exceed the
  target budgets and are not acceptance results. It omits L1 reservations,
  speculation and retries, so the full-trace T0.7d gate remains pending. No
  model process or GPU was used.

## 2026-11-02 — parallel replay and shared prefill tasks merged

- **T0.6b actual predictor parser/join:** cherry-picked as main Kaplumba commit
  `c3d545ff`. `--moe-routes` joins each `shadow_prediction` to target MoE routes
  by exact request/cycle/lane/position, block and verify rows. It validates
  source route, timestamps and expert-set parity; ambiguous mixed batches
  reject. Targeted replay tests passed 20 runs / 117 assertions; cycle-key
  sabotage failed as intended. After merge, all spec Ruby tests passed 61 runs /
  399 assertions. No captured `shadow_prediction` trace exists yet, so T0.6c
  remains pending and no real T4 result is claimed.
- **T0.7c tiered grouped-source replay:** main Kaplumba commit `57dd0fbe`.
  Models per-block L1 plus global L2; tier changes are metadata-only and source
  misses charge the full unpadded pair. The focused test passed 10 runs / 67
  assertions; fail-first undercharging one-of-two pair reads failed with
  expected 200 bytes, actual 100. Short-trace estimate is 22.575 GB and is
  exploratory only. It uses a single expert-byte proxy and omits device timing,
  speculation, retries and GPU overlap; T0.7d remains the full-trace gate.
- **T1.4b shared `PrefillArena` release/rebuild:** Splash integrated commit
  `2a93ae5`. The arena releases only after the final prefill command and all
  lanes complete or terminate; a later valid prompt rebuilds it. Instrumented
  tracing retains the arena for `lastCapturedRows`. In the merged Splash tree,
  `make BUILD=/private/tmp/splash-integrated-shared-prefill-build
  /private/tmp/splash-integrated-shared-prefill-build/engine-tests/model-execution-plans`
  and the resulting binary passed: `model execution plans: PASS (three paired
  geometries)`. The agent's fail-first checks caught premature release,
  non-final-command release and skipped recreation; normal and instrumentation
  Runtime builds compiled. This does not change `MemoryPlan` or grow L2.
- No model was loaded. The external SSD and full context predictor traces remain
  unavailable; the cache-size and throughput gates remain closed.

## 2026-11-02 — paired-trace process identity gate

- Inspection of the committed paired capture showed that `moe-routes.jsonl.gz`
  begins with `{"type":"begin","version":1,"pid":3913,...}`, while
  `slot-events.jsonl.gz` omits `pid`. The actual predictor replay can validate
  exact row contexts and expert-set parity but cannot prove those files came
  from the same process.
- R8 now requires the slot and route trace begin markers to carry the same
  positive PID. T0.5b1 emits the slot PID in Splash commit `fe1db30`; the
  synthetic `--prediction-trace` test passed, and PID-zero sabotage failed with
  the expected mismatch error. T0.5c pair validation is Kaplumba commit
  `992c14c8`; it requires positive matching PIDs while preserving legacy
  single-file validation. Its focused suite passed 12 runs/114 assertions; the
  mismatch-comparison sabotage failed as expected. The existing old capture is
  still not pair-valid because it predates the slot PID. No live capture or
  model load was performed.

## 2026-11-02 — T0.3c exact capacity API completed

- Splash commit `51bb2c1` adds pure `ExpertStore::planCapacity` and makes the
  constructor consume the same sizing helper. It reports fixed/staging/table
  bytes, per-pool block membership, layouts/formats, slots, exact aligned arena
  bytes and buffer-cap splits.
- This is read-only planning: no cache allocation, L2 behavior, memory-plan
  changes or profile approval. The T0.3b negative memory gate remains in force.
- Integrated commands:
  `make BUILD=/private/tmp/splash-integrated-shared-prefill-build /private/tmp/splash-integrated-shared-prefill-build/engine-tests/expert-store-capacity-plan`
  followed by the resulting binary — PASS; and the same build/run for
  `engine-tests/expert-store ... --isolated-geometry-leases` — PASS. Existing
  warning: the optional `host-step.metallib` is absent. Fail-first at the exact
  Metal buffer cap failed the expected boundary test in the agent worktree;
  restored tests passed. No model/GPU.

## 2026-11-02 — T1.9a native status window auditor

- Kaplumba commit `d2f1444d` adds `tools/iq3_status_window_audit.rb`. It accepts
  only complete `native_status` snapshots for one request, with zero baseline
  and exact 128-token boundaries; it computes rolling 256-token windows at
  50% overlap without interpolation, plus full-run rate and stability ratios.
- Focused suite: 8 runs/60 assertions. Fail-first disabling the two stability
  predicates caused their tests to fail; restored tests passed. No model/GPU.
- This analyzes captured native status; it does not create measurements or
  replace the live `/status` source.
- After merging the paired-trace validator and status auditor, the full spec
  Ruby suite passed **74 runs/503 assertions**. The legacy paired capture is
  intentionally rejected by `--same-process` because its slot begin marker has
  no PID; the new Splash writer is ready for future captures.

## 2026-11-02 — T0.7d1 grouped physical-byte gate tool

- Kaplumba commit `26a1d456` adds `tools/iq3_group_physical_gate.rb` and its
  tests. Input is versioned JSONL with held-out full-context runs, 60-slot
  per-block L1 reservations, layout-sized group payloads, demand/speculative/
  retry read records and a complete footer. It rejects short screens, missing
  contexts, mixed/missing records, truncated streams and payload-size mismatch.
- It normalizes totals per 128 outputs and checks 15.24/13.62 GB physical and
  12.70/11.35 GB useful-demand gates for 42/47. Focused suite: 14 runs/52
  assertions. Short-run, context-limit and layout-payload sabotage each failed
  as expected. No real context traces exist yet; T0.7d2 remains pending.

## 2026-11-02 — T0.3d and T0.7d1 follow-ups

- Splash integrated commit `cdd2018` adds `ExpertStore::arenaAllocatedBytes()`
  and constructed-store parity coverage. Synthetic shared and isolated stores
  compare planner pools/stats to actual Metal arena sizes. Both planner-only
  and metallib-backed runs pass; +1 byte corruption fails with the expected
  arena-size mismatch. The fixture allocates only small buffers and submits no
  GPU commands; no model was loaded.
- T0.7d1 was tightened in Kaplumba commit `717dcfc7`: the gate now accepts only
  L2 sizes 3,400/3,500/3,584 and requires exactly 48 blocks with 60 L1 slots
  each. Focused suite: 17 runs/63 assertions. Disabling either new guard made
  its test fail. T0.7d2 still needs complete held-out context evidence.

## 2026-11-02 — T1.9b native status capture

- Kaplumba commit `17ab294f` adds `tools/iq3_status_capture.rb` and a local HTTP
  fixture test. Splash `/status` exposes lifetime cumulative decode counters
  plus active request IDs. The collector uses `decode_output_tokens` and
  `decode_wall_ms` deltas as the clock; active request ID is attribution only
  because `generated_tokens` may include the prefill first token.
- It writes only exact observed 128-token boundaries, rejects missed
  boundaries and does no interpolation/SSE timing. Focused suite: 16 runs/57
  assertions. Boundary-guard sabotage made the test reject the missing explicit
  skip error (it timed out instead); restored guard passed. No model/GPU.
- After merging the collector and the strict group-gate follow-up, the combined
  spec Ruby suite passed **107 runs/623 assertions**. The only output was the
  existing duplicate `SPEC_DIR` constant warning.

## 2026-11-02 — T1.1a pure global slot metadata pool

- Splash integrated commit `25b5c92` adds `GlobalSlotPool.hpp` and a CPU-only
  state-machine test. Slot ownership, per-block L1 reservations, global LRU,
  protected epochs, generation handles and explicit leases are metadata only;
  no expert payload arena or `ExpertStore` behavior changed.
- Integrated test command:
  `make test-global-slot-pool BUILD=/private/tmp/splash-integrated-shared-prefill-build`
  — PASS. The isolated agent also ran ASan/UBSan. Sabotaging LRU order,
  generation validation, lease exclusion and protected-slot exclusion each
  produced the expected test failure before restoration.
- The component is groundwork for T1.1b, which remains gated by the negative
  exact-memory result. No model/GPU.

### T1.1a review hardening

- A read-only review found that same-layout handles could cross between pools,
  dropped leases could pin slots indefinitely, and impossible reservation
  configurations were accepted. Splash integrated commit `ba1f9f7` adds unique
  pool identities to handles, RAII lease release, and overflow-safe validation
  that total L1 reservations fit the slot count.
- New fail-first sabotages produced the expected failures for foreign handles,
  dropped leases and under-sized pools. Integrated focused and ASan/UBSan tests
  pass. No payload allocation/runtime integration; no model/GPU.

## 2026-11-02 — T1.9c acceptance-matrix receipt auditor

- Kaplumba commit `c0af616c` adds `tools/iq3_acceptance_matrix.rb`. It checks
  all 24 C-cell run receipts, recomputes native rolling windows from captured
  snapshots, and applies the 42 per-run/cell gates plus conditional 47
  per-run/primary/aggregate gates. It also requires exactness, one process,
  footprint, swap, measured device, memory-plan and predictor/group receipts.
- Focused suite: 21 runs/101 assertions. Fail-first checks covered exactness,
  footprint, swap, process count, run/window/cell gates, device rate, predictor
  demand, group bytes and 47 aggregates. The full spec suite did not produce a
  verifiable result in the agent worktree; the coordinator reran it after
  cherry-pick with:
  `ruby -e 'Dir.glob("spec/splash-iq3-sustained-42-47tps/test/*_test.rb").sort.each { |path| require File.expand_path(path) }'`
  — **128 runs/724 assertions, 0 failures/errors/skips**. The only output was
  the known duplicate `SPEC_DIR` warning. Synthetic fixtures are reducer tests,
  not performance evidence. No model/GPU.

## 2026-11-02 — T1.3a protected-candidate selector

- Splash integrated commit `b890c30` adds a CPU-only bounded candidate
  selector. It deduplicates keys, validates finite confidence in range, and
  deterministically retains highest-confidence candidates up to the cap. It
  does not change routing or touch the payload arena.
- `make test-expert-protection-policy
  BUILD=/private/tmp/splash-integrated-shared-prefill-build` and the direct
  ASan/UBSan build/run passed. Fail-first key validation, confidence validation,
  ranking, cap enforcement and duplicate replacement each failed with the
  expected diagnostic before restoration. No model/GPU.

## 2026-11-02 — T1.4c phase-aware MemoryPlan validation

- Splash integrated commit `a5ff59c` adds pure phase validation for the startup
  prefill cap, proposed decode cap, OS `phys_footprint` cap and live process
  guard. It changes no runtime caller, allocation, cache size or guard policy.
- Focused command:
  `make BUILD=/private/tmp/splash-integrated-shared-prefill-build /private/tmp/splash-integrated-shared-prefill-build/engine-tests/engine-memory-plan && /private/tmp/splash-integrated-shared-prefill-build/engine-tests/engine-memory-plan`
  — PASS (`elastic memory plan tests passed`). Sabotaging each cap made its
  matching test reject the plan with a specific diagnostic; restored tests
  passed. No model/GPU.
- This validates proposals only. T1.4d L2 growth remains blocked by the exact
  memory gate, which currently rejects every target profile.

## 2026-11-02 — T1.6a CPU read-admission policy

- Splash integrated commit `62ae076` adds `ExpertReadSchedule.hpp`: bounded
  in-flight-byte admission, demand-before-speculative ordering, deadlines,
  queued cancellation, worker-acknowledged in-flight cancellation and miss
  counters. It performs no I/O and is not wired to `SsdReaders` yet.
- Direct focused C++ build/run and ASan/UBSan build/run both passed in the
  integrated worktree. Six fail-first checks (priority, exact-fit budget,
  exclusive deadline, cancellation acknowledgement, invalid ID and counter
  overflow) failed with diagnostic messages before restoration.
- `dev/native.mk` was left untouched during parallel slot-pool work. Its focused
  target and aggregate registration were added later in T1.6b; runtime
  integration remains in T1.6c. No model/GPU.

## 2026-11-02 — T0.3e exact cache profile sweep

- Integrated Kaplumba commit `d3127347` adds `tools/iq3_profile_sweep.rb` and
  tests, and exposes the layout calculator API from `iq3_layout_bytes.rb`.
- Exact per-layout arena totals match the reference capacity planner:
  3,400 slots = 13,187,235,840 B; 3,500 = 13,396,606,976 B; 3,584 =
  13,573,210,112 B. The CLI compares configurable L2 capacities against
  projected max-context footprint and required read rate.
- Demand remains the 2.1 MB/expert proxy. It is not measured physical SSD
  traffic, and the short synthetic trace does not qualify a profile.
- Ran one exploratory screen at the memory solver's L2=1,869 capacity using the
  old 128-token trace and synthetic 61.5/54.75 predictions; raw output is
  `evidence/t0.3-memory/profile-sweep-l2-1869.json`. It produced 14,294 SSD
  misses and 30.0174 GB proxy demand per 128 outputs, requiring 10.194 GB/s for
  42 and 11.242 GB/s for 47 under the configured overheads. This is nowhere
  near the 5 GB/s target device and is only an exploratory short-trace result.
  The profile-sweep memory fields assume hypothetical full prefill release;
  use `memory-capacity.json` for the conservative zero-release projection.
- Integrated focused commands passed:
  `ruby spec/splash-iq3-sustained-42-47tps/test/iq3_layout_bytes_test.rb`
  (5 runs/42 assertions), `iq3_profile_sweep_test.rb` (7/48),
  `iq3_trace_validate_test.rb` (12/114), and
  `iq3_two_tier_replay_test.rb` (20/117). Three fail-first checks caught
  sabotaged size, label and capacity behavior. No model/GPU.
- The agent's detailed handover is in
  `implementation_notes.profile-sweep.md`. T0.3f reports an arithmetic memory
  bound; real demand/profile qualification remains in T0.6c with captured
  same-process predictor traces. Proxy demand is not physical throughput
  evidence.

## 2026-11-02 — T0.3f exact memory-capacity search

- Integrated Kaplumba commit `bd144b98` adds
  `tools/iq3_memory_capacity.rb`, focused tests and the default report at
  `evidence/t0.3-memory/memory-capacity.json`.
- The default scenario counts **0 B** safe physical reclaim and **0 B** prefill
  release. It uses the measured 9,200 MiB baseline plus the unverified
  +200,000,000 B max-context estimate; the JSON marks this as a projection, not
  a live or approved profile.
- Largest arithmetic fit: L2=1,869, exact arena 9,971,449,856 B, projected
  max-context footprint 18,789,323,656 B—1,158,264 B below the 17.5 GiB OS
  cap. L2=1,870 exceeds that cap by 1,430,408 B. This is an extremely thin
  estimate-dependent fit and does not establish a 42 tok/s cache profile.
- A hypothetical full 1,988,165,632 B prefill release raises the projection
  to L2=2,816, but the runtime has no safe release/restore lifecycle yet; this
  is not counted in the default scenario.
- Focused command `ruby
  spec/splash-iq3-sustained-42-47tps/test/iq3_memory_capacity_test.rb` passed
  (8 runs/67 assertions); three fail-first checks caught boundary, reclaim
  inventory and invalid-input faults. No model/GPU.

## 2026-11-02 — T0.2a extent benchmark harness

- Integrated Kaplumba commit `68f77217` hardens
  `tools/iq3_extent_bandwidth.c`: strict numeric/overflow validation, aligned
  file coverage across the two-file boundary, short-read failure, and a separate
  full-buffer hash verification pass. Timed throughput is labeled as `pread`
  time; verification traffic is reported separately.
- Added a C unit fixture and Ruby CLI test using small temporary files. Focused
  command `ruby
  spec/splash-iq3-sustained-42-47tps/test/iq3_extent_bandwidth_test.rb` passed
  (4 runs/58 assertions); agent ASan/UBSan checks passed. The prior
  `replay_tools_test.rb` source-hash assertion was changed because the hardened
  benchmark intentionally differs from the archived parent source. The parent
  receipt is still required and the new harness compiles with `-Werror`.
- The first combined Ruby suite run found a test-load collision because the new
  file reused the global constants `SPEC_DIR`/`TOOL`; it accidentally compiled
  `iq3_layout_bytes.rb` as C. Follow-up Kaplumba commit `a05ffb95` gives the
  test unique constant names. Full suite then passed: 149 runs/915 assertions.
- No external SSD, model or GPU used. T0.2b remains pending until the actual
  drive is attached and measured.

## 2026-11-02 — T1.7a status schema

- Splash integrated commit `eb7ddff` advances protocol/status schema to v7 and
  adds `expert_cache_status` plus `phase_memory`. Current single-tier arena,
  resident-hit and read-byte values are derived from existing exact
  `ExpertStoreStats`; per-block L1 count is `null` because the current pools are
  not uniform.
- Future L2, scheduler, physical-I/O, group and live phase-memory observations
  are present as zero with validity flags false. Static startup/decode/OS/guard
  budgets are reported separately. This is schema groundwork; it does not wire
  runtime sources or prove memory release.
- Integrated focused checks passed: `runtime-status` C++ test, native protocol
  test, and `python3.11 -m unittest dev.tests.server.test_protocol_python`
  (30 tests). The host `python3` is 3.9 and fails to parse an existing `match`
  statement in `dev/tests/native_peer.py`; Python 3.11+ is required for this
  suite. The agent's fail-first counter-name sabotage produced the expected
  `cache-tier status lost or misassigned a counter` failure before restoration.
- T1.7b remains: wire live cache, read-scheduler, physical-I/O and phase-peak
  values only after their runtime sources exist; keep unavailable fields
  invalid rather than reporting zeros as measurements.

## 2026-11-02 — T1.6b read-scheduler test registration

- Splash integrated commit `a082481` registers
  `expert_read_schedule_test.cpp` as `test-expert-read-schedule` and includes it
  in the normal `test-engine-cpu` aggregate. The focused target passed in a
  fresh build directory; a dry run of the aggregate showed the scheduler test's
  compile command. No runtime behavior or model/GPU use.

## 2026-11-02 — T1.6c scheduler scope

- A read-pipeline review confirmed that `SsdReaders::Batch` currently receives
  only task count and a callback. Exact byte/deadline metadata must be added at
  the shared queue and supplied by `ExpertStore`, `SparseRowStore`,
  `KvBlockCache` and `KvHistoryStream`; an `SsdReaders`-only cap would omit the
  real task sizes and could not claim a global byte bound.
- Split T1.6c into c1 (byte-aware shared scheduler core and CPU tests) and c2
  (wire all read callers, causality and physical-byte accounting). No code
  changed in this clarification. T0.4 trace-cap code is already an ancestor of
  the integrated Splash `eb7ddff` and needs no second cherry-pick. C2 must
  reserve at least the largest single demand-task size because active `pread`s
  cannot be preempted safely.

- Follow-up source mapping found `SsdReaders` is constructed at
  `runtime/engine/RuntimeResources.mm:699`, which must configure the shared
  finite byte budget and demand reserve. `runtime/engine/KvPageTier.hpp` also
  submits page-tier restore batches, so it is part of T1.6c2. Updated plan and
  task scope before implementation; no runtime files changed here.

## 2026-11-02 — T0.3g exact cache allocation search

- Added an offline-only task to optimize the exact L2 byte budget across expert
  layouts and replay source bytes rather than treating every slot as 2.1 MB.
  This may improve the small-cache Pareto point; it cannot claim 42/47 or reopen
  the negative memory gate without real traces and measured footprint.
- Tool and focused tests are integrated in Kaplumba commit `6ba5c332` (source
  commit `0348d8bc`). The 11-run/60-assertion suite passes; fail-first checks
  cover byte minimization, exclusive tiers, prefill cache seeding, L1 bounds and
  comparator budget. Evidence commit `c143e203` (source `8f41c834`) records the
  prefill-seeded paired trace. With the exact aligned arena cap of
  9,971,449,856 B, optimized layout allocation uses 2,000 L2 slots and projects
  27,355,264,000 decode source payload bytes, versus 28,634,598,400 B for the
  1,869-slot block-weighted allocation: 1,279,334,400 B (4.47%) fewer. Cold
  decode is 34.701 GB versus 35.100 GB. This remains one short trace and omits
  page-read amplification, retries, speculation, staging/GPU repack, physical
  SSD traffic and context variation; it does not reopen the negative memory
  gate or claim speed.

## 2026-11-02 — T1.6c1 scheduled SSD reader core

- Source commit `755f3f8114c8d83bd4348d7cf60c9cb1b70614fb` was cherry-picked
  into the integrated Splash branch as `f8bde01`. It adds an opt-in scheduled
  API to `SsdReaders`: task byte sizes, absolute monotonic
  deadlines, demand/speculative priority, one shared in-flight byte cap, a
  protected demand reserve, cancellation and counters. Legacy `start()` callers
  remain outside the scheduled cap until T1.6c2 supplies metadata/configuration;
  this commit alone is not a runtime budget claim.
- Focused regular, ASan/UBSan and TSan suites pass. Fail-first checks observed
  diagnostic failures for shared-cap overrun, reserve use by speculation,
  canceled/late retries, legacy fairness, non-prefix admission and counter
  wrap. ASan caught a deadline reference invalidated by queue mutation; code
  now copies the deadline before waiting. No model/GPU used.

## 2026-11-02 — T1.6c1b caller-assistance follow-up

- Read-only review of the first T1.6c2 caller found `KvHistoryStream` relies on
  legacy `SsdReaders::finish()` to execute queued work on the host caller in
  addition to pool threads. The scheduled `finish()` currently only waits, so
  it loses one worker and fails the existing 9-read cancellation gate. Add a
  scheduler-owned caller-assist path that still consumes the shared byte
  budget and priority/deadline admission. Also distinguish intentionally
  canceled queued reads from failed/unreadable pages in `KvHistoryStream::end()`.

## 2026-11-02 — T1.6c2 request helper foundation

- `SsdReadRequests.hpp` and its CPU test are integrated in Splash commit
  `ede7fa6` (source commit `44d2cda`). The helper creates exact-byte scheduled
  tasks with initial 30 s demand / 100 ms speculative deadlines, saturates
  deadline arithmetic, and checks per-index scheduled completion. Focused
  command `make -f Makefile test-ssd-read-requests
  BUILD=/private/tmp/splash-read-pipeline-c2-build` passes; 3 cases cover
  byte/priority/deadline preservation, empty batches, zero-size/invalid priority
  and deadline overflow. Fail-first demand-timeout sabotage failed with
  `demand deadline differs from the service timeout`. These are tunable
  implementation defaults, not performance claims.
- `KvHistoryStream.cpp` is being migrated in the c2 worktree. Its normal
  INT8/BF16 and lifecycle checks pass; the existing 9-reader-plus-caller gate
  exposed the scheduled `finish()` worker regression. That file remains
  uncommitted until T1.6c1b restores caller assistance. No model/GPU.

## 2026-11-02 — T0.4 trace-cap follow-up

- `BoundedTrace::kDefaultLimit` was raised from 16 MiB to 2 GiB. `fileSink`
  streams each JSON line directly; the cap is a byte ceiling, not a memory
  reservation. The configured 4 GiB maximum and explicit truncation/footer
  remain. Source commit `609a759`, integrated Splash commit `babcb6d`.
- `decode_trace_test` verifies the default file header; `moe_trace_test` writes
  and reads 1,000,000 file-backed records and checks explicit truncation under
  a 1 KiB cap. Fail-first runs caught the old default, early million-record
  truncation, and broken/missing truncation markers.
- Focused command:
  `make BUILD=/private/tmp/splash-trace-cap-build /private/tmp/splash-trace-cap-build/engine-tests/decode-trace /private/tmp/splash-trace-cap-build/engine-tests/moe-trace`,
  followed by both binaries. Both passed. No model/GPU.

## 2026-11-02 — T1.6c1b and ExpertStore caller progress

- Scheduled `SsdReaders::finish()` now assists its caller through the same
  priority, deadline, fairness and byte-budget path as worker threads. Source
  commit `327c661`, integrated Splash commit `8231edb`. The focused scheduler
  suite passed five repeats plus ASan/UBSan and TSan. Cancellation sabotage
  failed diagnostically; an expiry sabotage busy-looped and was interrupted,
  so no expiry fail-first claim is made. No model/GPU.
- ExpertStore stage, read-ahead and fill reads now submit exact per-piece bytes
  through the scheduled API. Runtime pool uses 128 MiB total with a 64 MiB
  demand reserve. Source commit `2a21511`, integrated Splash commit `bb744b3`.
  Full `expert-store` Metal suite, `--demand-halt`, and
  `--stream-execution-modes` pass. Fail-first task suppression failed with
  `an expert demand read expired or was cancelled before completion`; restoring
  scheduled task mapping passed. No model was loaded.
- `readAhead` counts are credited to the phase that schedules the read;
  `prefetched` counts are credited to the consuming phase. Tests now compare
  totals across phases, not phase-local counters. The initial per-phase check
  failed on cross-request block-0 reuse; this was attribution, not a payload
  mismatch.
- T1.6c2 remains pending until KV/state call sites and mixed-reader tests pass.
  The 8k+ tiny-row SparseRowStore test exposed quadratic scheduled-queue
  admission cost; a scheduler indexing optimization is in progress. No model or
  performance acceptance run has occurred.

## 2026-11-02 — T1.6c2 KvHistoryStream caller

- `KvHistoryStream` now submits one scheduled Demand task per indexed K/V page,
  with exact `layerBytes` metadata. Queued cancellations on abandoned commands
  are not reported as unreadable demand, and incomplete cancelled layers do not
  increment completed-read timing. Splash commit `f0e99ea` (source commit
  `324c6a48`).
- Focused `kv-history-stream`, `ssd-readers`, and `test-ssd-read-requests`
  passed. Fail-first checks caught mislabelled priority, incorrect extent size,
  and queued-cancellation timing. No model/GPU. Per-agent details are in
  `implementation_notes.read-pipeline-callers.md` in the Splash checkout.
- T1.6c2 remains pending: `SparseRowStore`, `KvBlockCache`, `KvPageTier`, and
  cross-caller budget/exactness tests are still being finalized.

## 2026-11-02 — integrated caller regression

- After cherry-picking the scheduler indexing fix, rebuilt and ran the combined
  `expert-store` and `kv-history-stream` Metal tests on the canonical integrated
  Splash branch at `/private/tmp/splash-s2-integrated` with build directory
  `/private/tmp/splash-s2-integrated-build`. Both passed, including ExpertStore
  stream execution modes and KV int8/BF16 one/two-buffer, lifecycle,
  cancellation and scheduled-Demand metadata cases.
- Commands:
  `make -f Makefile BUILD=/private/tmp/splash-s2-integrated-build /private/tmp/splash-s2-integrated-build/engine-tests/expert-store /private/tmp/splash-s2-integrated-build/engine-tests/kv-history-stream`,
  then each binary with `/private/tmp/splash-s2-integrated-build/splash.metallib`.
  No model was loaded. T1.6c2 remains pending for the remaining KV callers and
  mixed-reader tests.

## 2026-11-02 — T1.6c1b scheduled queue scaling

- An 8,192-row KV prefetch exposed quadratic admission: every scheduled task
  rescanned expiry state and rebuilt/sorted the full priority order. Replaced
  the vector with ordered priority/deadline indexes and per-task sequence keys.
  Source commit `bcce5b0`, integrated Splash commit `dfd57fc`.
- An 8,192-task drain must finish within 150 ms in a regular build and 3 s
  under TSan. Restoring the queue-wide sort fails with
  `an 8,192-task scheduled batch expired or was left queued while draining`.
  Focused suite passed five repeats, ASan/UBSan (three repeats), and TSan.
- Integrated-branch CPU verification passed:
  `make -f Makefile BUILD=/private/tmp/splash-s2-integrated-build /private/tmp/splash-s2-integrated-build/engine-tests/ssd-readers`,
  then `.../ssd-readers`, and
  `make -f Makefile test-ssd-read-requests BUILD=/private/tmp/splash-s2-integrated-build`.
  Both binaries passed. No model/GPU.

## 2026-11-02 — internal SSD-only scope correction

- User decision: **only the Mac's internal Apple AP0512Z SSD is in scope**. No
  external SSD, external volume, or other storage device may be used. Earlier
  notes about waiting for an external SSD describe the superseded draft
  assumption, not a current dependency.
- The user reports a nominal 5 GB/s rate for AP0512Z. Preserve the existing
  size-specific historical measurements: about **4.1 GB/s at ~2.1 MB expert
  extents**, **4.80–5.31 GB/s at 4 MB**, and about **3.35 GB/s at 1 MiB**. The
  larger-extent rate does not substitute for the expert-size rate. T0.2b now
  measures the internal drive at the relevant extent and with mixed GPU load.
- The last recorded internal free-space reading was **40.45 GB**. The grouped
  sidecar is estimated at **~55 GB**, before build workspace; grouped repack is
  blocked unless a fresh internal-only capacity check proves enough space while
  retaining the original model. Do not route this task to an external drive.
- The historical 4.1 GB/s expert-extent result is below the current 42-path rate
  ladder (4.53–5.00 GB/s). If a fresh mixed-load measurement confirms that rate,
  the per-expert path does not pass the device gate; report that blocker unless
  a feasible internal-only grouped path is demonstrated. No 42/47 math was
  changed by this storage-scope correction.
- User instruction: continue implementation and parallel work. The remaining
  blockers are technical evidence gates (internal extent rate, physical memory
  savings, real predictor traces), not pending approval to proceed. This does
  not authorize a model run until the one-model-process discipline and memory
  guard can be observed safely.

## 2026-11-02 — T1.7b scheduler status partial

- Splash commit `f020053` wires the shared `SsdReaders::scheduledStats()`
  snapshot through `RuntimeResources` and `Bootstrap` into `/status`.
  `in_flight_bytes` and `deadline_misses` now come from the scheduler; validity
  is false when no snapshot exists. `bytesCompleted` is not mislabeled as
  physical disk bytes.
- When readers exist without an `ExpertStore`, status reports scheduler-only
  counters while cache/source/physical fields stay invalid. With neither, the
  status object remains null.
- Focused `runtime-status` passed; `runtime-resources` compiled and linked.
  Fail-first remapping deadline misses to in-flight bytes failed with
  `live scheduler values were not isolated from source/physical byte counters`;
  restored mapping passed. No model/GPU. T1.7b remains pending for actual
  source, L2, physical-I/O and phase-memory observations.

## 2026-11-02 — T1.4e prefill release null-arena crash

- Symptom: `engine-tests/runtime-resources` died with `EXC_BAD_ACCESS (code=1,
  address=0x588)` at `Runtime::Impl::addRopeTables +92`, and a served model
  crashed the same way on its first decode after a completed prompt.
- Cause: `addRopeTables` (shared by prefill and decode) and
  `QwenTargetVerifyBuffers` at `Runtime.cpp:2212` read
  `PrefillTensor::TargetInverseFrequencies` / `DraftInverseFrequencies` out of
  `prefillArena`. T1.4b resets `prefillArena` at the end of the final prompt
  command, so every later decode dereferenced a null arena. Instrumentation
  builds never hit it because the release is guarded by
  `#ifndef SPLASH_RUNTIME_INSTRUMENTATION`.
- Fix (Splash `28a7754`): `Impl` owns `ropeTargetInverseFrequencies` and
  `ropeDraftInverseFrequencies`, allocated and filled once in the constructor
  by `allocateRopeFrequencyTables()` with the same `rotaryInverseFrequencies`
  values; `addRopeTables` and the verify buffers bind those. The arena keeps its
  own copies for the prefill path, so no prefill layout changed.
- Cost: rotaryPairs + draftRotaryPairs floats (a few KiB) that now stay
  resident across the release.
- Verification: unmodified tree failed `runtime-resources` (segfault above);
  fixed tree passes it, and the built `splash` served
  `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` through `server/server.py` and answered a
  real prompt (`2+2 is 4.`) with TTFT 10.5 s, 6.24 tok/s decode, 40/50 drafts
  accepted. Single model process, no other load.

## 2026-11-02 — T1.6c2 closed; cross-caller mix split to T1.6c3

- Source review of every shared `SsdReaders` caller in
  `/private/tmp/splash-s2-integrated` (HEAD `28a7754`): `ExpertStore.cpp:1367,
  1810, 1954`, `SparseRowStore.cpp:446, 546`, `KvBlockCache.cpp:314`,
  `KvPageTier.hpp:315`, `KvHistoryStream.cpp:162` all build exact per-task byte
  counts and deadlines through `makeSsdReadTasks` and submit with
  `startScheduled`. Readerless pools keep `run`/`runBatch` on the caller, which
  the review in T1.6c1b established as a supported mode, not a bypass.
- `RuntimeResources.mm:717` constructs the single pool with the finite budget
  and the largest-demand reserve.
- Rebuilt and ran the focused suites in the integrated tree; all pass:
  `ssd-readers` (PASS), `ssd-read-requests`, `sparse-row-store` (90/170-byte
  rows), `kv-page-tier-host` (bf16 round trip, teardown), plus `kv-block-cache`
  (incl. expiry/refusals), `kv-history-stream` and `expert-store` (Metal) which
  were already green.
- Not claimed: a single test that runs two callers over one pool and proves one
  global cap across them. That is now T1.6c3 with its own sabotage
  requirements. No model/GPU in this step.

## 2026-11-02 — T1.6c3 cross-caller cap test

- Splash `c07cefa` adds `twoCallersShareOneCapAndReserve` to
  `dev/tests/engine/ssd_readers_test.cpp`: a 4 MiB ExpertStore-sized demand batch
  and a 416 KiB KV-page batch share one pool (budget 4 MiB + 416 KiB, reserve
  4 MiB). Asserts the KV caller's demand uses the room the blocked expert piece
  leaves, the expert caller's queued speculation does not take it during a
  400 ms window, the global in-flight cap spans both batches, and
  `bytesAdmitted` equals 2x4 MiB + 2x416 KiB.
- First version of the test PASSED with `reserve = 0` — the reserve assertion
  was a bare "has not run yet" check and therefore vacuous. Replaced it with a
  400 ms must-not-run window; re-running the sabotage now fails with
  "one caller's speculation consumed another caller's reserved bytes", and
  restoring the reserve passes. Recorded because the vacuous version is exactly
  the false-coverage pattern AGENTS.md warns about.
- `ssd_readers_test: PASS` with the restored configuration; `git diff --check`
  clean. No model/GPU.

## 2026-11-02 — T1.2 source audit (interface already present)

- The MoE kernel already reads the global per-layout arena through a per-block
  slot map; there is no fixed per-block payload partition to replace:
  `runtime/ops/MoE.cpp:50-55` (`weights.slots`, `weights.slotTable` of
  `shape.experts * sizeof(uint32_t)`, routed segment validated as
  `slots * output` rows), bound into the passes and the grouping at
  `ops/MoE.cpp:141, 157, 202, 327`; `moe_expert_slab.h` addresses routed expert
  `e` at `tile slots[e] * output_size / QUANT_TILE_ROWS`. `ExpertStore` owns one
  arena per layout and passes each block's `slot[expert]` table.
- Not claimed: T1.2 also asked for a synthetic two-slot-map test with a map
  sabotage. That is not written yet and is now T1.2a. No model/GPU used here.

## 2026-11-02 — T1.2a synthetic slot-map test

- Splash `dev/tests/engine/moe_slot_map_test.mm` runs `moe_expert_load` on a
  hand-built fixture: staging holds two 32-value BF16 payloads (1.0 and 2.0),
  `MoeExpertLoadParams.projections[0]` is BF16 with `rows=1, columns=32,
  row_bytes=64, planes={0,0,128}, slot_bytes={64,0,64}`, projections 1/2 have
  no rows, the grid is `{expertLoadGroups, 2, 3}` and the slot table is the
  variable under test.
- Results: `{1,0}` puts job 0 in slot 1 and job 1 in slot 0; `{0,1}` reproduces
  the direct layout; the swapped map changes the staged bytes. 5/5 `ok`,
  `moe_slot_map_test: PASS`.
- Gotcha found while writing it: the kernel indexes `sources[3*job + projection]`,
  so a two-job fixture must fill all six entries. With only three, job 1 read
  offset 0 and rewrote job 0's payload, which the test caught as a slot-0
  mismatch. Fixed the fixture, not the kernel.
- Build: `clang++ -std=c++20 -O2 -Iruntime -Idev -fobjc-arc
  dev/tests/engine/moe_slot_map_test.mm <build>/engine/libsplash.a -framework
  Foundation -framework Metal -framework IOKit -framework IOSurface -o
  <build>/engine-tests/moe-slot-map`, then run it with `splash.metallib`.
- Not done: registering the binary in a `dev/native.mk` aggregate target. No
  model or GPU model load; the fixture allocates only a few hundred bytes.

## 2026-11-02 — T1.2a registered in the metal suite

- Splash `1199d11` adds `TEST_MOE_SLOT_MAP` to `dev/native.mk`, to the
  `TEST_METAL_TARGETS` build list and to the `test-engine-metal` run list.
  `make -n -B test-engine-metal` lists `moe-slot-map` twice (build + run), and
  the target builds through `make BUILD=... engine-tests/moe-slot-map` and runs
  `moe_slot_map_test: PASS` with the shared metallib.
- T1.2a is therefore complete: fixture, five assertions including the map swap,
  and suite registration. No model load.

## 2026-11-02 — T1.5 resolution (prefill release is real but insufficient)

- `tools/iq3_layout_bytes.rb` already models the decode-phase footprint with the
  shared prefill scratch released. Re-ran it (no code or assumption change):
  3,400 / 3,500 / 3,584 project 19.817 / 20.026 / 20.203 GB at max context,
  i.e. 1,226.5 / 1,435.8 / 1,612.4 MB over the 18.79 GB OS cap and 1,066.9 /
  1,276.3 / 1,452.9 MB over the 18.75 GB decode-plan cap. Excess over the live
  18 GiB guard was 689.6 / 899.0 / 1,075.6 MB.
- T0.3b's inventory entry "shared prefill scratch — no safe release/restore
  lifecycle exists" is now stale: T1.4b implements that lifecycle (release after
  the final prompt command, rebuild before the next). The release is ~1.99 GB,
  but the arena grows ~6.4 GB over today's 6.78 GiB, so the release cannot close
  the gap. Remaining candidates do not either (reserves are accounting bounds;
  state staging 118.8 MB; expert staging 880.8 MB would change read batching).
- Resolution recorded per T1.5's fallback clause: reduce/replay cache capacity
  instead of claiming the release, so 42/47 remain memory-gated at these
  profiles. These are projections, not a live footprint measurement.

## 2026-11-02 — T1.4d input profile fixed at L2 = 1,869

- Ran `tools/iq3_memory_capacity.rb`: the largest capacity that fits both caps in
  projection is **L2 = 1,869 slots**, exact arena 9,971,449,856 B. Projected
  decode footprint 18,589,323,656 B and max-context 18,789,323,656 B —
  160,676,344 B under the decode-plan cap and 1,158,264 B (1.16 MB) under the
  OS cap. The next slot up (1,870) projects decode 18,591,912,328 B with an OS
  slack of -1,430,408 B, i.e. 1.43 MB over, so the margin is one slot wide.
- Consequence for T1.4d: the growth target is now a fixed number instead of
  "a profile that fits". It still may not be allocated until a live
  max-context footprint run confirms the projection, because the margin is
  ~1 MB and the model already runs at `memory_pressure=warning` on this box.
- Not a speed result: the 1,869-slot replay in
  `evidence/t0.3-memory/profile-sweep-l2-1869.json` uses the synthetic
  predictor screen and projects ~30 GB of demand per 128 outputs.


## 2026-11-02 - T1.4d store-side arena growth and its runtime wiring

- Splash `9f6fb17` adds `ExpertStore::grow(memoryBytes, admit)` and
  `capacityBytes()`. `grow` requires `released()` (nothing in flight), plans the
  new capacity with `capacityPlanOf` at the same per-buffer cap the store
  loaded with, allocates the arenas and the staging inside the admission, then
  installs them: per-size regions, load params, load groups, recyclers, owner
  and populated arrays, `places`/`taken`, `arenaTotal`, the counters and the
  pool report. Bound blocks are re-pointed through the extracted
  `Impl::bindBlock` (the body `bind` used to inline), because their
  `QuantizedSegment` views pointed into the released arena.
- `grow` returns false when the budget is not larger, so a caller may ask on
  every phase transition. A refused admission throws
  `metal::MetalAllocationError` and leaves the store `released` at its old
  capacity, which `restore()` takes back; that is the documented fallback.
- Splash `86118ad` wires it: `RuntimeContext` carries `expertDecodeBytes` and
  `expertGrowthAdmission`, `Runtime::Impl::growExpertArena()` runs after
  `releaseSharedPrefillArena` on the command that completes a prompt, and
  `RuntimeResources::decodeExpertBudgetBytes()` computes the target as
  `store->capacityBytes() + breakdown.sharedPrefillBytes +
  (kDecodePhaseBudgetBytes - breakdown.hardBudgetBytes)` (zero for a model
  whose experts do not stream).
- Test evidence: `streamedGrow` passed on the 16/256/512-expert and 256-expert
  mixed shapes (16->32, 256->512, 512->1024, 256->512 slots), grown arena bytes
  and planned slot counts matched `planCapacity`, and chunk/decode outputs were
  bitwise the resident experts'. Sabotage (skip the re-bind) failed with
  "grown store holds 32 slots (32 planned) and 28311552 arena bytes, bound
  block 16 FAIL"; restored suite passed.
- `runtime-resources` passes with the context fields wired and no budget set
  (the no-op path). The phase-plan validation (`validatePhaseMemoryPlan`) is
  still validation-only: the growth target is the formula above, and the
  driver's refusal plus `restore()` is the runtime guard.
- Not yet measured: live `phys_footprint` and swap at max context with the
  grown arena. That is T2.3, and it is what decides whether the 1,869-slot
  profile is admitted in a served run.


## 2026-11-02 - T1.7b partial: L1 slots per block from real pools

- `runtime/engine/Status.cpp`: `cache_tiers.l1_slots_per_block` was hardcoded
  `null`. It is now the store's pool slots divided by the pool blocks it
  reports (integer, `null` only when no pool exists). `runtime-status` passes
  against `dev/tests/engine/status_golden.json`.
- Rejected wiring, with the reason recorded so nobody re-adds it: taking
  `physical_read_bytes` from `SsdReaders::ScheduledStats::bytesCompleted`. The
  pool is shared by the expert store, the sparse-row table, the KV block cache,
  the page tier and the history stream (T1.6c2), so that counter includes
  non-expert traffic; publishing it inside `expert_cache_status` would be a
  valid-looking wrong number, which is exactly what the validity bits exist to
  prevent. Physical bytes need per-caller attribution at the scheduler.
- Still invalid and unowned: `exposed_gap_ns`, causal read bytes, group
  physical bytes, and the phase-memory peaks / actual prefill release and
  reclaim (`observations_valid:false`).

## 2026-11-02 - decode expert budget: the naive formula was wrong; target is still 50

- Tried to tighten `RuntimeResources::decodeExpertBudgetBytes()` to
  `kDecodePhaseBudgetBytes - (minimumRequiredBytes - sharedPrefillBytes)`.
  It is wrong: `minimumRequiredBytes` counts the store's fixed bytes and the
  KV runway, not just what decode keeps, so on a real plan it produced
  `18.75e9 - 1.2e9 = 17.55e9` as the *store* budget. That is a 17.5 GB expert
  arena on a 24 GiB box. Reverted to the committed
  `capacity + sharedPrefillBytes + (kDecodePhaseBudgetBytes - hardBudgetBytes)`
  (Splash `86118ad`), which is conservative and allocates nothing it cannot
  back.
- The correct solver needs the plan's **expert arena bytes**, which
  `EngineMemoryBreakdown` does not carry: `StreamedMemoryPlan::expertBytes`
  lives in `planStreamedMemory` and is dropped before the breakdown. Adding
  `streamed_expert_bytes` to the breakdown is the next step for a decode
  target that equals the capacity solver's answer instead of an increment.
- Host-memory state during this session: `runtime-resources` now refuses to
  bootstrap at its `decode_warmup` stage with
  "not enough free memory to start (0 MiB reclaimable, 2048 MiB protected for
  macOS, system pressure normal)". That check is `requireStartupHeadroom`,
  which reads only host memory (`fileBacked + purgeable`), not the plan or the
  expert budget. The box was at 2,818 MB of 4,096 MB swap used and 13 GB in
  use after the oracle load. The same binary passed this suite earlier in the
  session at `86118ad`, so this is a host-pressure state, not a regression
  from the expert-budget change; it is recorded as a check that could not be
  run now, not as a pass.

## 2026-11-02 - runtime-resources failure is pre-existing, not a T1.4d regression

- `runtime-resources` fails at `decode_warmup` with "not enough free memory to
  start (0 MiB reclaimable, 2048 MiB protected for macOS, system pressure
  normal)". Proven not to be caused by this session's commits: a detached
  worktree at `1199d11` (before `9f6fb17`/`86118ad`/`fc92154`) built with its
  own `BUILD` directory fails with exactly the same message. Worktree and
  build directory removed afterwards.
- The real host probe is healthy at the same moment:
  `queryHostMemory()` returns `available=17,038,344,192` and
  `spare=15,460,974,592`, so the `HostMemory{0,0}` in the message comes from a
  test case's injected provider, not from the box. The failing case is in the
  suite's own host-memory wiring, and it predates this work.
- Consequence: the growth path's engine-level checks are the expert-store and
  runtime-status suites (both green); `runtime-resources` remains red for a
  pre-existing reason and is recorded as such rather than as a pass.

## 2026-11-02 — latest served smoke exposed T1.4d growth ordering bug

- Rebuilt Splash HEAD `fc92154` in `/private/tmp/splash-s2-user-head-build`;
  build identity verified as
  `src-3c638734b402bff0f86e9a023f31cdd912652c0136d5edc294af0e1994861e9e`.
- A direct single-server smoke used only the internal AP0512Z, the configured
  9,200 MiB expert profile, Qwen3.8 IQ3_S + DFlash, INT8 KV and FP32 state. The
  wrapper retried after two host-memory admission failures, then loaded weights
  and failed at maximum prefill with `expert memory is not released`. It did
  not reach Ready or answer a prompt. The wrapper was stopped after that
  failure; no second model process ran.
- Root cause in current Splash `Runtime.cpp::growExpertArena`: it calls
  `ExpertStore::grow()` while the store is live. `grow()` correctly requires a
  released store; the catch then calls `restore()` while it is still live, so
  the logic error escapes and aborts maximum prefill. Runtime must release the
  store before growth; on refused growth it must restore the old capacity.
- The same run observed 143 MiB unused and 3.56 GiB swap used during retries;
  after stopping the server, the system reported 16 GiB unused. Treat that as
  this run's host-pressure observation, not a stable memory measurement.
- `memory-audit` passes. `runtime-resources` still fails in its injected
  `HostMemory{0,0}` reserve fixture before this growth path; that test failure
  does not replace the production smoke failure above.
- Fail-first evidence is the unmodified production smoke on `fc92154`, which
  ended with `maximum_prefill threw: expert memory is not released`. The fix
  needs a synthetic streamed-MoE regression and a fresh short served smoke.
  No 42/47 performance claim is made. Internal SSD planning assumes 4.8 GB/s
  per the user's instruction; no extent benchmark was run.

## 2026-11-02 — max-context request took safe fallback (T1.4d/T2.2)

- On Splash `3ae6bd4`, started one matching server and sent a tokenizer-counted
  8,191-token prompt plus one output token (8,192 total). The API returned
  HTTP 200, text `It`, after 520.948 s. The prompt was repetitive (`'a '` ×
  8,179), so this is a memory stress request, not quality or speed evidence.
- Before the request the engine had 4,128 slots / 8,669,642,752 arena bytes,
  86 slots per block, and L2 disabled. Afterward it remained at exactly that
  capacity: the 1,869-slot candidate was not allocated.
- The memory governor's host headroom fell from 550,289,408 B to 36,061,184 B;
  `denied_reservations` rose from 3 to 7 and `growth_allowed` stayed false.
  The engine budget still showed 1,835,614,208 B charged headroom, so the
  host-spare reserve was the binding refusal. `decodeExpertBudgetBytes()`
  requested 12,389,141,376 B; the offline capacity report's 1,869 candidate
  is 9,971,449,856 B of arena. Those figures use different accounting scopes
  and must be reconciled before another growth attempt.
- The child Splash process had 15,044,300,856 B current footprint before the
  request and 17,121,513,888 B after it; its recorded peak was
  17,971,466,248 B (16.75 GiB). The Python server wrapper had 551,717,072 B
  current / 626,329,784 B peak at the earlier sample. These are separate
  process measurements; their peaks were not captured simultaneously.
- Swap was 3,735.94 MiB at request start and 4,157.44 MiB after (+421.50 MiB).
  The pre-server reading was 3,293.19 MiB, so the full server run added about
  864.25 MiB. The zero-swap gate failed.
- `/status.phase_memory.observations_valid` stayed false; prefill-freed bytes
  and phase peak fields were zero. Although `Runtime.cpp` calls shared prefill
  release before growth, this status cannot prove that release occurred. Do not
  claim a measured phase-memory pass.
- This verifies that the refusal path kept the model serving at load-time
  capacity; it does **not** validate 1,869 slots or pass the memory gate. The
  compact snapshots and raw `footprint` output are in
  `evidence/t2.2-memory/`. T2.2 remains pending until runtime target accounting
  and the live memory/swap gate are resolved. One model process was used and
  stopped; only the internal AP0512Z was in scope.

## 2026-11-02 — T1.4d budget reconciliation review

- A read-only review in a separate Splash worktree found no safe formula-only
  fix. `decodeExpertBudgetBytes()` is based on `EngineMemoryBreakdown` and adds
  1,988,165,632 B of assumed prefill release plus 754,076,544 B for the
  decode/startup delta. The offline max-context projection instead uses a
  measured footprint baseline, assumes zero prefill release, and subtracts an
  unverified 200,000,000 B context delta. These are different accounting
  domains; status fields that could validate prefill release are still invalid.
- The 1,869-slot candidate is 9,971,449,856 B of arena; the arithmetic ceiling
  is 9,972,608,120 B, leaving 1,158,264 B by projection. One more slot exceeds
  the projected OS cap by 1,430,408 B. The proposed arena increase is about
  1.302 GB, while the live request ended at 36,061,184 B host headroom. The
  governor refusal is expected; do not force this allocation.
- Before changing the runtime budget, measure valid prefill-release/phase
  counters, a max-context footprint baseline and context delta, and a
  layout-aware mapping from arena bytes to store capacity. T1.4d is complete
  for safe refusal/fallback behavior; T2.2 remains unpassed. No source edit or
  model run was made by the reviewer.
- A separate read-only allocation audit found no other proven reclaim large
  enough to fund growth. The ~119 MiB Qwen state-write staging buffer is real
  but too small and may be live during offload; the 256 MiB pipeline and
  512 MiB runtime reserves are accounting limits, not allocated buffers. The
  ~1.988 GB prefill scratch is the only large candidate and release is already
  wired, but instrumentation builds retain it and the max-context run did not
  report valid phase measurements. `Status.cpp` deliberately reports OS phase
  observations invalid; T1.7b1 now reports the shared arena's allocation size
  on release without making OS footprint valid. Do not turn Metal allocation
  bytes into a claimed OS-footprint measurement.

## 2026-11-02 — T1.7b1 shared prefill release reporting

- Splash agent commit `3fdf667` was reviewed and cherry-picked onto the
  integrated worktree as `6b397bb`. `/status.phase_memory` now reports
  `shared_prefill_release_reported_bytes`, `shared_prefill_release_reported_valid`,
  and `shared_prefill_release_reports`. The byte count is `PrefillArena::bytes()`
  captured only when the actual release helper succeeds; a no-op reports zero.
  Recreating the arena clears the latest-result value/validity. The report count
  saturates at `uint64_t` max.
- The fields describe runtime allocation ownership only. `prefill_freed_bytes`
  and OS phase peaks remain zero; `observations_valid` stays false. These bytes
  do not prove pages were returned to the OS or that `phys_footprint` fell.
- Build: `make BUILD=/private/tmp/splash-s2-user-head-build
  /private/tmp/splash-s2-user-head-build/engine-tests/model-execution-plans
  /private/tmp/splash-s2-user-head-build/engine-tests/runtime-status`.
  Both direct runs passed: `model-execution-plans` and
  `runtime-status dev/tests/engine/status_golden.json`. Fail-first forced the
  reported release size to zero and failed with
  `completed and terminal lanes did not report the released arena bytes`; the
  restored code passed. No model was loaded.

## 2026-11-02 — Interim 15 tok/s screens and next code path

- Width-8 baseline: directly launched the pinned 9,200M server at port 18783
  with DFlash, INT8 KV, FP32 state, `reasoning_effort=none`, ARC/isolated,
  overlap/staged, bounded:1, prefetch limit 1, eight readers, and `F_NOCACHE=1`.
  Native `/status` measured 804 generated tokens / 72,448.26249 ms = **11.0976
  tok/s**. The request asked for 1,024 but stopped naturally at EOS, so it is
  not a ≥1,024-token acceptance run. Prompt SHA-256 matches the frozen short
  workload (`5ecf095c…`). Receipt/raw SSE:
  `evidence/15tps-screen-20261102/iq3-width8-1024.{receipt.json,raw}`.
- During that request, `sysctl vm.swapusage` fell from 3,933.69 MiB to 3,901.69
  MiB. `footprint 47276` reported a rounded 14 GB process sample after the
  request; `/status.memory_actual.peak_bytes` was 16,944,136,192 B. The latter
  is the runtime Metal allocation counter, not OS `phys_footprint`. The live
  guard remained enabled; governor growth was false.
- Two one-setting screens were worse: `bounded:6` + prefetch limit 6 measured
  **10.4229 tok/s**; `SPLASH_VERIFY_ROWS=all` measured **8.1432 tok/s**. Both
  used the same 128-token short prompt, greedy seed 42, no reasoning, and native
  request-local `/status` counters. Receipts and raw SSE are adjacent in the
  evidence directory. Keep bounded:1/limit1 and auto rows as the control.
- The width-4 physical verify prototype was reverted without a commit. CPU
  `verify-budget` and `model-configuration` built/passed, but production Metal
  compilation failed: `draft.metal:327` instantiates unsupported MPP width 4
  (must be a multiple of 8 or 16); `gdn.metal:91` assumes 8 simdgroups and its
  recurrence/output indexing are fixed at 8. Do not retry by changing only
  `SPLASH_TARGET_VERIFY_ROWS`.
- The short prompt naturally stopped at 804 tokens, so the interim acceptance
  prompt is now frozen at
  `evidence/prompts/15tps-long-output.txt`. A scored run requests 1,536 and must
  actually produce at least 1,024 tokens. The old short prompt remains for
  128-token screens.
- The phase-admission change from the isolated memory agent was cherry-picked
  into `/private/tmp/splash-s2-integrated` as `9d79d24` (source commit
  `2f0b238`). It validates prefill/decode allocation phases and raises the
  governor admission cap only after shared prefill is actually reported
  released. It does not grow an arena or make OS footprint observations valid.
  CPU targets `runtime-bootstrap`, `memory-governor`, and `engine-memory-plan`
  passed; sabotaging the release gate, prefill budget, or governor charge each
  failed with a diagnostic. The live 18 GiB process guard is unchanged. No
  model or GPU tests ran for this task.
- A read-only audit found no existing environment flag likely to provide the
  remaining 28% on its own. The read-path metadata task is complete; runtime
  profiling says the remaining gap is primarily GPU time, so the active work is
  focused on a GPU-kernel candidate and verified cache-capacity options.

## 2026-11-02 — T1.0c long-output baseline and T1.0d read metadata

- Frozen long-output baseline: requested and completed 1,536 tokens; native
  `/status` decode rate **10.40942484 tok/s**, TTFT excluded. Prompt SHA-256 is
  `a9e9e48c53792da6592a47694dd272ef4e22bc85442539b3f0ab4a03deb8a428`; full receipt is at
  `evidence/15tps-screen-20261102/iq3-width8-long-baseline-r1.receipt.json`.
  This is one baseline run, not the three-run 15 tok/s gate. The prior short
  prompt stopped at 804 tokens and remains a screen only.
- T1.0d committed in the integrated Splash worktree as `535f2bf` (agent source
  commit `587d422`): `ExpertStore` now converts read pieces directly to scheduled
  task metadata, removing one temporary vector/allocation per block batch.
  Focused `ssd-read-requests` passed; `ExpertStore.cpp` compiled; fail-first
  sabotage changed an extent length and the test failed with
  `projected extent byte count changed`. A synthetic CPU microbenchmark showed
  4.9–6.3 ms for the old setup and 0.9–1.4 ms for direct setup across
  4,000×300 metadata entries. This does not measure end-to-end tok/s; build and
  model A/B are in progress.

## 2026-11-02 — target-only decode rejection

- Started the target-only server directly from `/private/tmp/splash-s2-integrated`
  with the schema-7 server wrapper and the same 9,200M cache, prompt, binary,
  and request settings as the DFlash read-metadata screen. The one-process
  engine lock remained active.
- Native `/status`: 128 output tokens / 13,785.79446 ms = **9.2849 tok/s**,
  versus 10.7762 tok/s for DFlash on the same prompt/build. TTFT was 15.460 s;
  excluded from the decode rate. Target-only is rejected as a speed direction.
- Text matched the frozen greedy baseline prefix, but the request did not
  capture token IDs, so this is not an exactness proof. Swap usage decreased
  16 MiB (4,135.06 to 4,119.06 MiB). No second model process was running.
- Receipt/raw/status: `evidence/15tps-screen-20261102/iq3-target-only-longprompt-128-r1.*`.
- The active code candidate remains early read scheduling. The earlier claim
  that the remaining gap is primarily GPU time is not supported by the old
  host-gap trace (8.974 s exposed host-step gaps vs. 2.642 s zero-gap compute),
  and no per-kernel trace attributes the current long-run gap. Do not treat
  either attribution as settled until the new scheduling A/B is measured.

## 2026-11-02 — immediate 15 tok/s work continues

- User's immediate stop condition: do not stop until the current IQ3_S model has
  three frozen-long-prompt greedy runs, each ≥1,024 generated tokens, median
  ≥15.0 tok/s and each ≥14.5 tok/s, exact against the same INT8 target-only
  reference, guard active and no swap growth. No run has passed this gate; best
  same-prompt 128-token DFlash screen remains 10.7762 tok/s.
- User narrowed storage scope to the internal Apple AP0512Z only and said to use
  **4.8 GB/s as a planning assumption**. Do not run another extent benchmark or
  describe 4.8 as newly measured.
- **T1.0f:** Splash `cd8533d` reuses predictor-admission scratch buffers and
  compacts active candidate rows in place. Cherry-picked into integrated source
  as `bc978d2`. Focused CPU selector test and full isolated build passed; flipping
  the active-row predicate made the test fail with the expected mismatch. This
  only removes repeated small allocations; it is not a 15% or 15 tok/s claim.
- **T1.0g:** Whole-model MoE register override is unusable on this model: plan
  validation rejects shared `q20` weights with 640 inputs. With tile override
  unset, the known-good binary `e123cbca…` completed 128 outputs at **6.5036
  tok/s** (19,681.33967 ms), slower than staged DFlash at 10.7762. Reconstructed
  output text SHA matched target-only (`b106bce9…`, 649 chars); token IDs and
  swap delta were not captured. Raw/receipt/campaign are in
  `evidence/15tps-screen-20261102/iq3-moe-auto-longprompt-128-r2.*`. The server
  and native child stopped cleanly. Do not use auto/register as a speed profile.
- Kernel legality check: register gate/up K=2,560 passes for routed IQ3_S and
  shared Q2_0; down K=640 fails the register predicate for both. The current
  isolated agent candidate is opt-in `SPLASH_MOE_TILE=hybrid`: register/Table16
  gate/up and staged down for every expert. It preserves existing resident/
  missing filters; no build, tests or microbench result yet at this note. Agent
  owns only `MoE.cpp`/Metal and focused tests. No model run until build/tests and
  the standalone microbench show a gain.
- `SsdReaders` review found only about 116 ms total reader pickup time across
  3,024 loads in the traced request, against roughly 8.82 s of host-step work;
  scheduler bookkeeping alone cannot explain the gap. No scheduler code change.
- DFlashDraft source audit found graph construction with no per-call heap
  containers in `DFlashDraft.cpp`; the small plan recomputations lack evidence
  for a material gain. No code change until draft-vs-target timing is measured.
- Model process discipline: forced-register screen did not serve; the unset-tile
  screen served one model instance only and shut it down. Current best remains
  well below 15 tok/s. Continue testing; do not mark T1.0c done.
- Additional 128-token diagnostics, same frozen long prompt: fixed2/fixed3 verify
  rows measured 10.3375/10.0352 tok/s; early-stage candidate-read A/B was
  off/on/off = 10.7529/10.0430/10.6692 (on is 6.24% below the off mean);
  bounded:2/prefetch:2 measured 10.5642. For bounded:2, prefetch read 10.965 GB,
  6.314 GB useful and 4.651 GB unused, while swap grew 77.88 MiB. All are
  diagnostic and rejected; complete raw/status/request files are in the screen
  evidence directory. No ≥1,024-token 15 tok/s run has passed.

- The rejected-screen report and raw receipts are in Kaplumba commit
  `13e17d57`; T1.0g's task-status row is recorded in `8f5331fc`.
- Stage-timing audit found normal unconstrained DFlash decode constructs one
  `CommandGraph` for draft, verify and commit, then submits one command ticket.
  `CommandTiming` therefore reports only the combined GPU interval. Accurate
  per-stage timing would require splitting `decodeAsync` into multiple
  submissions and a new async ticket state machine. Constrained-path timing is
  not representative; test-only per-dispatch profiling waits after each
  dispatch and perturbs the path. No timing code was added. Continue with native
  `/status` wall time and existing traces until a speed change justifies the
  larger refactor.
- **T1.0i integrated as Splash `824f466`** (isolated commit `57794159`):
  `SPLASH_VERIFY_EXPLORE_CYCLES` controls forced full-row exploration; default
  remains 32 and `0` disables it. Invalid negative/overflow/malformed values
  retain the default. The focused test passed; sabotaging the cadence predicate
  failed with `two-lane cycles explore at another cadence`; restored test and
  full build passed. No live speed claim yet; screen `0` versus default using
  the same binary before adoption.
- Native token-ID parity can be captured separately with `SPLASH_TOKEN_TRACE`
  (`runtime/engine/TokenTrace.hpp`, emission in `NativeRuntime.cpp:523`). Leave
  it disabled in scored requests because it serializes token batches to disk;
  use one unscored target-only and one candidate pass for exact-ID comparison.
- **T1.0j integrated as Splash `f5f7c54`** (isolated commit `a4d829fa`):
  `SPLASH_SSD_READERS=1..64` changes only the production default reader pool;
  default stays 32 and explicitly sized `SsdReaders(n)` is untouched. The
  focused `ssd-readers` test and full build passed. Fail-first parser sabotage
  failed with `the configured default reader count ignored SPLASH_SSD_READERS`;
  restored test passed. No live rate result yet; next diagnostic is sequential
  16/32/48/64 native screens with the same model/settings.
- **T1.0h integrated as Splash `a8db468`.** Hybrid register/Table16 gate-up
  and staged down pass `execution-plans`, `moe-trace`, and the MTL-validated
  `moe-hybrid` fp64-bound test in the combined root build. The test reports
  exact expert-route matches; 1,124/20,480 BF16 values differ from staged by
  at most 0.00012207031, within the existing fp64 projection/rounding bounds.
  Standalone decode microbench improves random B1-B4 by 1.4/3.3/6.4/6.6%; pooled
  B1 regresses 0.6%, pooled B2-B4 improve 4.7/5.3/4.0%. This is not end-to-end
  throughput or token-ID proof.
- Combined root build at Splash `a8db468`:
  `make -j12 BUILD=/private/tmp/splash-15-root-build /private/tmp/splash-15-root-build/splash /private/tmp/splash-15-root-build/engine-tests/execution-plans /private/tmp/splash-15-root-build/engine-tests/moe-trace /private/tmp/splash-15-root-build/engine-tests/moe-hybrid /private/tmp/splash-15-root-build/engine-tests/ssd-readers /private/tmp/splash-15-root-build/engine-tests/verify-budget` passed. All five focused tests passed. Binary SHA-256 `7b0cfe50c0c33b2a61ea42b2e8acb2d41ea2468597b3654a366f89fadd84947c`; metallib SHA-256 `394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`. No model run on this binary yet.

## 2026-11-03 — 50 tok/s target reinstated; GPU-bound screens

- User changed the active target back to **50 tok/s**. The prior 15 tok/s
  screens and 42/47 projections are milestones only; neither completes this
  goal. Repo search found no valid live 50 tok/s run; historical 117–122 claims
  remain retracted.
- Revalidated current machine before further run: no model process; swap 4,563.5
  MiB; `memory_pressure -Q` reported 80% system-wide free. Schema-7 server is
  available from `/private/tmp/splash-s2-integrated` using
  `/private/tmp/splash-t3b1-worktree/.venv/bin/python` (working directory must
  be the integrated checkout).
- Hybrid MoE + default verify cadence: 128 outputs, native `/status` 11.729929
  s / **10.9123 tok/s**, 94 drafted / 68 accepted. Hybrid + exploration cadence
  0 + 32 SSD readers: 11.345800 s / **11.2817 tok/s**, 90/70. The latter's
  decode GPU timing was 11.741 s and model-timing wall 11.766 s; GPU compute is
  the dominant measured interval. No token trace; diagnostic only.
- Holding hybrid + exploration 0, SSD readers 16 measured 11.622033 s /
  11.0136 tok/s (86/68); readers 48 measured 11.525996 s / 11.1053 tok/s
  (90/70). Keep 32; do not continue this sweep. Raw/status/swap files are beside
  `report.md` in `evidence/15tps-screen-20261102/`.
- An earlier attempt with the schema-6 server wrapper against a schema-7 binary
  was stopped before a request; it is not a rate result. Use the integrated
  schema-7 wrapper as above.
- Three workstreams now run in separate Splash worktrees: B1 MoE dispatch
  fusion (`/private/tmp/splash-moe-b1-fusion`) and physical target-row pruning
  (`/private/tmp/splash-target-row-prune`), plus historical 50-tok/s branch
  audit. No agent may load the model. Each branch uses isolated build output;
  root owns integration and live GPU tests.
- The 11.28 tok/s row is far below 50, has no exact-token parity proof, and
  shows warning memory pressure. Continue toward the active 50 target; do not
  relabel 42/47 or short screens as completion.

## 2026-11-03 — local checkpoint retry and independent capacity arithmetic

- Found the exact IQ3_S shards locally in `~/Downloads`; prepared a linked
  model directory with `install.local.prepare_local_model` and the existing
  DFlash2 draft. Preparation completed without downloading or copying weights.
- Live Splash binary `/private/tmp/splash-15-root-build/splash` SHA-256:
  `748fa7740550c4c9d175d88c8560c6916440635c4d64103637ae33a9046ce5df`.
  Auto-memory attempts did not pass startup admission: observed 1,994 MiB and
  later 1,076 MiB reclaimable against the 2,048 MiB protected reserve. With
  `--max-memory 16G`, startup chose 2,774 expert slots / 5,670 MiB; it was
  stopped during unhealthy Metal command 1174 before serving a request. This
  is not a throughput result. Both attempts were stopped; no model process
  remains.
- Independent read-only arithmetic (agent; no shared-file edits): at the
  assumed 4.8 GB/s, 128 outputs allow 14.629 GB traffic at 42 tok/s, or
  12.808 GB at 47 tok/s with 2% overhead. Synthetic L1=60/L2=2,816 uses
  18.228 GB under 80/70 and 17.638 GB with a perfect one-step oracle. L1=60/
  L2=3,584 uses 12.944 GB but its exact arena is 1,612,578,816 B larger and
  projected max-context footprint is 1,612,436,360 B over the cap. These
  short-trace source-demand proxies do not certify physical I/O or speed.
- No verified unused reservation was found. The best plausible memory-neutral
  path is a longer replay (>=1,024 outputs) over actual predictor output and
  a better layout at L2=2,816, followed by interleaved live A/B only if the
  memory gate passes. No speed jump occurred; `/tmp/tokenspeed.txt` was not
  updated.

## 2026-11-05 — ceiling analysis (packed experts + early read-ahead, IQ3_S)

- Packed expert file `~/.kaplumba/models/splash-iq3-packed/experts.{bin,idx}` (51,153,731,584 B, 24,576 experts → 2.08 MB/expert-layer) plus `SPLASH_EXPERT_EARLY_AHEAD=1`, `SPLASH_SSD_READERS=8`, `SPLASH_AHEAD_READERS=4` (wt-packed commit 487b8b4). All runs hash 700f92216637.
  - 12 GB (`--expert-memory 5200M`), 3 interleaved reps: 8 readers 8.3/8.4/8.3 tok/s, SSD avg 4.34–4.40 GB/s (useful ~3.8), 523–530 MB/tok; 10 readers 8.1×3, 540–543 MB/tok.
  - 16 GB (9200M), single reps: verify auto 14.2 tok/s (2.2 tok/cycle, hit .764, 282 MB/tok); fixed3 13.5; fixed2 13.5 (1.7 tok/cycle); target-only 11.6.
- Time split, 16 GB auto, 256 tokens: decode wall 17.84 s, `total_host_wait_ms` 12.07 s → non-wait 5.78 s = 22.6 ms/token → GPU-side ceiling ≈44 tok/s at 2.2 tok/cycle. 42–47 requires ~zero exposed I/O.
- Cache bound (`tools/cache_bound_sim.py <routes.jsonl.gz> <slots/layer,...>`; replays per-layer verify-step unions from `spec/splash-iq3-expert-prefetch-50tps/evidence/t4-predictor-capture-20261102/medium-routes.jsonl.gz`, 614 steps, 5-row DFlash tiles, 10% warmup excluded):

  | slots/layer | LRU | LRFU(hl32) | Belady (oracle) |
  |---|---|---|---|
  | 55 (≈12 GB cfg) | .705 | .727 | .787 |
  | 80 | .772 | .801 | .868 |
  | 94 (≈16 GB cfg) | .808 | .830 | .896 |
  | 116 | .860 | .865 | .924 |
  | 160 | .920 | .914 | .953 |
  | 250 | .958 | .956 | .969 |

  At 94 slots even the oracle leaves ≈110 MB/tok → ≈40 tok/s at 4.4 GB/s. Cache policy alone cannot reach 42.
- Union of experts across verify rows (per layer, medium/short traces): 1 row 10.0/10.0, 2 rows 14.2/13.0, 3 rows 17.5/15.1, 4 rows 20.3/16.8, 5 rows 22.8/18.1. Marginal row ≈+3 experts vs +10 for a new token. Bytes/token therefore fall with accepted-tokens-per-cycle: all-5-accepted ≈4.6 experts/token vs 10. Higher draft acceptance (e.g. native MTP head) is the remaining lossless lever; it also amortizes the ~fixed 8-row GPU cycle.
- 8-row `decode` records in the same traces show a jump at row 6 (32.5) — those rows are not consecutive draft positions; excluded from the estimate.

## 2026-11-05 — native MTP head acceptance on the stock IQ3_S target (llama.cpp)

- Tool: `reference/llama.cpp` @3d65c90 built out-of-tree at `~/.kaplumba/scratch/llamabuild` (`-DGGML_METAL=ON`, target `llama-server`). Script `tools/mtp_acceptance_llamacpp.sh <tag> <draft_n_max> <ngl> [n_predict]`: target `~/.kaplumba/models/splash-iq3/...IQ3_S-00001-of-00002.gguf` + `-md ~/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-type draft-mtp`, CPU (`-ngl 0`), `-nr --no-warmup -fit off`, `LLAMA_ARG_LOAD_MODE=mmap`, greedy, same PROSE prompt as Splash runs, swap watchdog (kill at +1.5 GB). ~1.5–2.2 tok/s; acceptance only, not speed.
- Gotcha: default CPU repack copies weights into anonymous memory → immediate swap growth; `-nr` required. Even with mmap, prefill of 51 GB grows system swap ~1.5 GB (nt4 killed once).
- Results (n_predict 256 unless noted; "mean len" = tokens per verify step incl. the target token):
  - thinking ON (reasoning text), draft 4, 64 tok: acceptance 0.857 (48/56), mean len 4.43.
  - thinking OFF (`chat_template_kwargs.enable_thinking=false`, matches Splash output "# Field Guide: ..."): draft 3 → 0.489 (151/309), mean 2.47; draft 6 → 0.281 (159/565), mean 2.67; draft 8 → 0.215 (160/743), mean 2.70.
- Conclusion: on the benchmark prose, MTP ≈2.5–2.7 tokens/step vs DFlash 2.2–2.3 (verify auto) / ~2.6 (all rows, prior spec). Not the ~4 tokens/step the 42–47 budget needs; the high public MTP figures are code/reasoning text. Port map for a Splash MTP path (if ever wanted) is in this session's notes: same layer type as target layers 3,7,…,47; needs layer-47 4-stream residual capture (40,960 B/row), eh_proj [5120→2560] with [enorm(e); hnorm(h)] concat, 1-layer KV, recursive h feedback; ~1.36 GiB with experts requantized to IQ4.
- Combined ceiling at 16 GB (94 slots/layer), using tokens/step 2.7 and the union table above: per-token experts ≈7.4/layer → LRU-level hit (.808) ≈142 MB/tok ≈32 tok/s SSD bound; oracle (.896) ≈77 MB/tok. Real engine hit is .764 vs simulated LRU .808 — that 4-point gap is the nearest lossless lever.

## 2026-11-05 — CORRECTION: cache-bound table and row-union table above are PREFILL data

- `t4-predictor-capture-20261102/medium-routes.jsonl.gz` 5-row records are prompt prefill chunks (row_contexts positions 0–4, 5–9, … of a 901-token prompt, plus warmups); the trace has only 6 decode steps (32-token request). `tools/cache_bound_sim.py` filtered `rows<=8`, so the LRU/LRFU/Belady table and the "union across verify rows" table measure consecutive prompt tokens, not DFlash decode. Retracted: "oracle .896 at 94 slots", "≈40 tok/s ceiling", "+3 experts per extra row". Do not use them.
- Symptom that exposed it: the same sim on the first 116 steps from an empty cache gave .960 for LRU = LRFU = Belady.
- Unaffected (live measurements): tok/s, SSD GB/s, MB/tok, host-wait split (22.6 ms/token non-wait at 16 GB), MTP acceptance.
- Redo: capture a decode trace with `SPLASH_MOE_TRACE` on the PROSE prompt (1,024 tokens) and filter `phase=="decode"` only.

## 2026-11-05 — decode-only cache bound (valid; supersedes the retracted table)

- Trace: `evidence/decode-trace-1k/routes.jsonl.gz` — 1,024-token greedy PROSE run, 16 GB config (9200M, isolate blocks, packed + early-ahead + defer-wait, 8 readers), `SPLASH_MOE_TRACE`; 13.8 tok/s, 2.3 tok/cycle while traced. 487 decode cycles/block; union uses the first `verify_rows[0]` rows of each 8-row tile.
- `tools/cache_bound_sim.py` now filters `phase=="decode"` and honors `verify_rows`. Validation: simulated LRU at 94 slots = .754 vs live engine .762 (hL/hA runs) — sim matches engine.

  | slots/block | LRU | LRFU hl32 | LRFU hl≥128 | Belady |
  |---|---|---|---|---|
  | 55 (12 GB) | .614 | .649 | .653 | .743 |
  | 94 (16 GB) | .754 | .787 | .792 | .868 |
  | 116 | .811 | .838 | .844 | .906 |
  | 160 | .889 | .906 | — | .948 |
  | 250 | .961 | .965 | — | .979 |

  LRFU half-life sweep at 94: hl4 .763, hl8 .774, hl16 .781, hl32 .787, hl64 .790, hl128+ .792 (plateau = LFU over this 1k window).
- Union of experts per block vs rows verified: 1:10.0, 2:16.1, 3:21.8, 4:27.1, 5:32.6, 6:37.4, 7:41.6, 8:44.4 → ~+5.5 per extra row (not +3). Mean 19.2 unique/step at ~2.1 tok/step ≈ 9.1 experts/token/block.
- Ceiling at 16 GB with oracle eviction: 9.1 × .132 × 48 × 2.08 MB ≈ 120 MB/tok → ≈37 tok/s at 4.5 GB/s. 42–47 tok/s exact is not reachable at ≤16 GB even with perfect eviction. LRFU (.792) ≈ −15% reads vs LRU → expected ≈ +10% tok/s.
- Live A/B, 16 GB, 2 interleaved pairs, all hash 700f92216637: LRU 14.0/14.1 tok/s (hit .762/.761), ARC 14.0/14.2 (hit .762/.763) — ARC ≈ LRU.

## 2026-11-05 — LRFU eviction (Splash wt-packed e457162 + 985a67e, `SPLASH_EXPERT_CACHE_POLICY=lrfu`)

- Per-key decayed vote score (half-life `SPLASH_EXPERT_LRFU_HALF_LIFE`, default 128 votes-epochs), only decode demand routes vote (985a67e: short prefill chunks are not `longChunk`, so prompt routes voted and squatted → hit .656, 10.8 tok/s; fixed). Default stays LRU.
- 16 GB isolated (9200M), 256 tok, 3 interleaved pairs, hash 700f92216637: LRU hit .761/.763/.762, 14.1/14.1/14.2 tok/s; LRFU .771×3, 14.4/14.2/14.2.
- 16 GB isolated, 1,024 tok, 2 interleaved pairs, content hash c49a9d692434 for all 4: LRU hit .760/.760, 278 MB/tok, 14.1/13.9 tok/s; LRFU .786/.785, 261/259 MB/tok, 14.7/14.7 tok/s (+5%). Matches sim (.754→.792 over 1k).
- 12 GB shared pool (5200M, no isolation; epoch ticks per block route so half-life 6144): LRFU worse, hit .472/.471 vs .508/.509, 8.1/7.6 vs 8.3/8.2 tok/s. Do not use LRFU without isolation. 12 GB cannot use isolation (80 slots/block floor ≈ 8 GB > 5200M; the run hangs at startup).
- Profile seeding (sim, profile from first half of the same session): cold LFU .773 → seeded .784/.790 on second half — small, in-sample; not pursued.
- MoE trace aside: `tools/cache_bound_sim.py` replays reproduce the live LRU hit rate within .01; use it to screen eviction ideas before live runs.

## 2026-11-05 — demonstrated: engine reaches 47 tok/s when drafts are accepted; prose is draft- and SSD-bound

- Same 16 GB config + LRFU, 512 tokens, exact DFlash verify path (`probe2.py` `_PROMPT` override):
  - "Repeat the sentence "The cat sat on the mat." exactly 200 times…": **47.2 tok/s**, 8.0 tok/cycle (448/448 drafts accepted), hit .915, 91 MB/tok, host-wait 7.3 s, non-wait 6.9 ms/token.
  - "Count from 1 to 400…": 35.9 tok/s, 7.9 tok/cycle, hit .852, 123 MB/tok, non-wait 7.4 ms/token.
  - PROSE (benchmark, 1,024 tok): 14.7 tok/s, 2.3 tok/cycle, hit .786, 260 MB/tok, non-wait ~22 ms/token.
- Implication: cycle GPU+host time ≈ 55 ms regardless of accepted rows; prose with ~2.3 tok/cycle caps at ≈42 tok/s even with zero exposed I/O. Prose reaching 42–47 needs both more accepted tokens per cycle (neither DFlash nor native MTP gives >2.7 on this prose) and ~3× less SSD wait.
- External storage research (Haiku, unverified for concurrent use): TB5 NVMe ~5–7 GB/s single-drive reads on M4 Pro; internal+TB5 concurrent/aggregate never measured publicly; would need a 2 MB QD16 fio test internal / external / both. Even at ~10 GB/s aggregate, prose at 260 MB/tok is ≈38 tok/s SSD-bound before the ≈42 draft-bound GPU cap.

## 2026-11-06 — user decision and the prose bound

- User (AskUserQuestion): the target workload is free-form prose; no hardware or memory-limit changes (24 GB, internal SSD, ≤16 GB resident).
- Per-layer slot reallocation (`tools/slot_realloc_sim.py`, greedy 10-slot moves, same 94×48 total, optimized in-sample so optimistic): LRFU .792 → .809 (allocations 54–174/block); Belady .868 → .881.
- Bound for prose under these constraints: Belady (provably optimal eviction for a fixed-capacity cache) with optimal per-layer allocation leaves ≥ 9.1 × .119 × 48 × 2.08 MB ≈ 108 MB/token → ≤ 44 tok/s at the drive's 4.79 GB/s ceiling, and that assumes perfect future knowledge plus perfect read/compute overlap. Separately, ≈55 ms per verify cycle at ≈2.3 accepted tokens per cycle caps prose at ≈42 tok/s even with zero I/O. Any realizable online policy (LRFU+realloc .809 → ≈174 MB/token) is SSD-bound near ≈26 tok/s before overlap losses. 42–47 tok/s exact on free-form prose is therefore not achievable within these constraints; best measured 14.7 tok/s (LRFU, 1,024 tok).
- Remaining small polish options: per-layer adaptive slot counts (+~1.7 pts hit), GPU cycle-time work (cycle ≈55 ms vs ≈25 ms memory-bandwidth floor) which only pays once tokens/cycle or I/O improve.

## 2026-11-06 — drafter levers for prose (research, no live change)

- Installed draft: `~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/` (1.21 GB bf16, 5 layers, block_size 8, target_layer_ids [5,15,25,35,45], selector_top_k 16). Splash: 7 proposals, `DraftSelector` keeps top-16 per position but verifies one greedy chain; `--verify-rows auto` survival model (`sampling.metal:1396-1440`, prior `VerifyBudget.hpp:72`, refit 64, explore every 32).
- Published drafters (Haiku web research): no DFlash/EAGLE-3 checkpoint for Qwen3.8-Flash-Next beyond DFlash2; best prose-adjacent figures are other targets on MT-Bench (DFlash2 on dense 27B 4.10 at temp 1.0; MoE 35B-A3B 4.41 unverified). Nothing shows ≥3.5 tokens/step on free-form prose for this target. Block 16 longer accepts per z-lab card — needs a retrained checkpoint.
- Tree verification would spend extra rows; each row adds ≈5.5 experts/block (decode trace), ≈+29% SSD bytes per cycle, against a likely +10–15% accepted tokens. In the current SSD-bound regime that is net negative (consistent with fixed3/all-row being slower than auto). Not pursued.
- Status: under the user's constraints (free-form prose, 24 GB, internal SSD, ≤16 GB resident) no remaining lossless lever found that plausibly exceeds ~16–17 tok/s; best measured 14.7.

## 2026-11-06 — DFlash draft precision (Splash wt-draftq e12eddf, `SPLASH_DFLASH_DRAFT_FORMAT`)

- Splash loads the BF16 DFlash2 checkpoint and quantizes every projection to af4g64 (`DraftCheckpoint.hpp:15-20`); resident af4 522 MB, af6 641, af8 760, bf16 1214.
- 1,024-tok PROSE, 16 GB LRFU config, total memory held constant by lowering `--expert-memory` by the draft delta (9200/9086/8973/8540M); all hash c49a9d692434:
  af4 15.11 tok/s, 517/723 accepted, hit .786 | af6 15.06, 519/721, .785 | af8 14.97, 529/757, .784 | bf16 13.81, 529/749, .768.
- Draft precision moves prose acceptance by ≤2% (2.3→2.4 tok/cycle) — within noise; the memory it costs the expert cache outweighs it. Keep af4g64. Prose acceptance is limited by the draft model itself, not its quantization.
- Harness note: macOS cleans /private/tmp nightly; the old harness venv (/private/tmp/splash-t3b1-worktree/.venv) lost `transformers` on 2026-11-06 00:00. Harness now lives at ~/.kaplumba/scratch/harness/{t1,coldscore} and uses ~/.kaplumba/splash-runtime/.venv.
- Oracle diagnostic (wt-packed fe22ff6, `SPLASH_EXPERT_ORACLE_ROUTES/PREFETCH/PREFETCH_ALL/EVICT`): first attempt misaligned (≈23k/23,376 mismatches) because `--verify-rows auto` refits on measured cycle times (`VerifyBudget.cpp:193-198`), so cycle boundaries differ run to run. Re-running with `SPLASH_VERIFY_ROWS=fixed3` (deterministic) for both trace and replay.

## 2026-11-06 — DEMONSTRATED live ceiling: clairvoyant prefetch + Belady eviction = 24.7 tok/s on prose at 16 GB

- Splash wt-packed fe22ff6 diagnostic oracle (`SPLASH_EXPERT_ORACLE_ROUTES`), deterministic rows `SPLASH_VERIFY_ROWS=fixed3` for both the recording (`evidence/oracle-ceiling/trace3-routes.jsonl.gz`, 22,560 decode routes) and the replays. Every replay: `oracle_mismatches` 0, `oracle_exhausted` 0, content hash c49a9d692434 (identical output). 1,024-tok PROSE, 16 GB isolated config. Runner `evidence/oracle-ceiling/oracle3_run.sh`, raw status/logs alongside.

  | arm | tok/s | hit | read MB/tok | host wait s | non-wait ms/tok |
  |---|---|---|---|---|---|
  | trace (LRU, tracing on) | 13.28 | .769 | 304 | 54.2 | 22.4 |
  | LRFU, oracle loaded only | 14.63 | .794 | 277 | 47.5 | 21.9 |
  | + perfect prefetch (all of next route) | 18.44 | .794 | 203 | 33.0 | 22.0 |
  | + perfect prefetch + Belady eviction | **24.68** | **.878** | **120** | 20.7 | 20.3 |

- 120 MB/tok matches the offline Belady estimate (decode-trace sim). With perfect future knowledge the SSD still needs ≈27 ms/token vs ≈20 ms/token compute, so I/O stays exposed. This is the live upper bound for any prefetch + eviction policy at this memory on prose; 42–47 tok/s is not reachable at ≤16 GB on the internal SSD. (auto rows would choose rows differently, but per-token experts and the 55 ms cycle make the bound similar; auto measured 14.7 vs fixed3 14.6 under LRFU.)

## Decode arena growth: why it never engaged (2026-11-06)

- 9b40e9c growth fired during bootstrap warmup (3 decode warmups) → one-time memory audit failed
  `runtime_reserve_exceeded` (grown bytes unclassified; width-4 decode warmup on the grown arena peaked at
  17,702,518,784 B vs baseline peak 16,995,942,400 B) → engine stopped. Fix 943a1eb (wt-packed): growth armed only
  after the audit + phase checks (`Runtime::armExpertArenaGrowth`, test `testExpertGrowthArmsOnlyAfterWarmupsAndAudit`,
  sabotage: dropping the arm call fails with "expert arena growth was not armed exactly once after all warmups").
- After the fix, serving-time growth is refused by the governor (HostPressure), at both targets tried
  (11,046,899,200 → +1,410,514,944 B; 10,600,000,000 → +906,412,032 B). A/B 1,024 tok prose, LRFU, 16 GB, all
  hashes c49a9d692434: gB 15.02/15.11/15.08/15.08 tok/s, gG (no growth happened) 15.00/14.88/14.80/14.76.
- Root cause (SPLASH_EXPERT_GROW_LOG + `[governor] refuse` diagnostics): at the grow call (prompt completion, right
  after releaseSharedPrefillArena) the governor still charges the released prefill arena —
  `observed=17122543720` (vs 15,832,025,192 later in decode, Δ = 1,290,518,528 = the released bytes) and host
  `spare=1453015040` (vs 3,186,098,176 later), `constrained=1`. Growth is not under the engine's Serving mark, so
  the 1 GiB warning margin over (spare − reserve) applies. The release is not yet reflected when growth is tried.
- Next: retry growth at a decode step boundary once the release has landed (Sonnet task).
