# Tasks: 4 bpw root-cause investigation

Authoring and read-only research are authorized. **Diagnostic code changes and
production implementation need separate authorization.** The paused
implementation goal stays paused. Verification below describes required work,
not executed or passing tests unless explicitly recorded with evidence.

## Specification delivery

- [x] **D0 — Write the confirmed investigation specification**
  - Files: this folder's `spec.md`, `plan.md`, `tasks.md`,
    `implementation_notes.md`, initial `report.md` and bounded research evidence.
  - Intent: specify evidence needed to explain incoherence, swap, and speed;
    include independent correctness localization and physical feasibility.
  - Verify: requirement/task mapping, cited paths and baseline identities,
    consistent scope/status, JSON/CSV structure and arithmetic, no runtime edits,
    and `git diff --check`. No implementation-test coverage is claimed.
  - Commit: `27362834` (specification and initial read-only research).

## Investigation

- [ ] **I1 — Freeze artifacts and reproduce the runtime identity**
  - Files: `evidence/inventory.json`, per-run metadata, handover notes.
  - Intent: fingerprint actual binaries/checkpoints, defaults and both worktrees;
    distinguish declared manifest identities from revalidated content identities.
  - Verify: resolve every path/digest/profile/override; show the relevant branch
    differences; demonstrate that a different binary or checkpoint is identified
    as a different treatment. Do not reuse historical results as current runs.

- [x] **I2 — Audit checkpoint trust and the complete inspection call graph**
  - Files: `evidence/inspection-audit.md`, handover notes; read the repacker,
    manifest, safetensors, model-load, CLI and server paths.
  - Intent: explain layer/head layout resolution, trust checks, file bytes read,
    excluded payload reads, inspection multiplicity and admission order.
  - Verify: cite current `path:line` call sites and independent manifest/header
    values; record corruption/descriptor failure expectations without weakening
    authentication. No full checkpoint scan is called header-only.
  - Evidence: `evidence/inspection-audit.md`; source-only audit, no model scan.
  - Commit: `e569aff0` (audit); checklist hash recorded in the following commit.

- [ ] **I3 — Capture the smallest reproducible correctness failure**
  - Files: `evidence/runs/<run-id>/`, fixed synthetic corpus, handover notes;
    existing `real_4bpw_coherence.rs` only if a diagnostic adjustment is needed
    after code-change authorization.
  - Intent: record source/repacked failure on identical token IDs and the exact
    failing boundary, preserving partial evidence before errors/assertions.
  - Verify: short raw forward, greedy and fixed-seed cases; distinguish safe
    load rejection from a generation result. Demonstrate that a deliberate
    mismatch is captured before process failure. Record blocked runs explicitly.

- [ ] **I4 — Localize the first wrong numerical operation**
  - Files: bounded diagnostic fixtures/evidence; separately scoped Rust-only
    diagnostic harness if required; handover notes.
  - Intent: validate independent packed decode/math and replay identical inputs
    to locate the first format/index/scale/projection/attention/head failure.
  - Verify: known-value 4/8 bpw fixtures, rectangular grids, offsets, finite
    values, exact bits and inherited numerical limits; sabotage the actual route
    under test and record the failing operation. Include query tails,
    prefill/decode and cache boundaries implicated by the observed failure.

- [ ] **I5 — Isolate prompt, sampler and entrypoint behavior**
  - Files: prompt/token/RNG evidence, `report.md` working findings, notes;
    existing chat-render/sampling diagnostics only as needed and safe.
  - Intent: trace identical content through CLI generation, actual multi-turn
    chat, server and web requests, separating prompt IDs, logits, RNG and text.
  - Verify: role/BOS/EOS/Unicode cases, greedy low-margin decisions, fixed seed
    and default policy, RNG advancement, reset, and >=200-token budgets or
    recorded EOS/error. Independently sabotage prompt and sampler boundaries;
    a tokenizer-only check cannot claim generated-output parity.

- [ ] **I6 — Reconcile the memory ledger and determine physical feasibility**
  - Files: `evidence/memory-ledger.csv`, `evidence/feasibility.md`, notes.
  - Intent: price unique live backing pages and allocations at each phase,
    including baseline host use, KV transitions/reset and required headroom.
  - Verify: arithmetic, page unions/aliases, dtype/capacity geometry, GB/GiB,
    predicted versus measured origin, 1k/2k/8k/16k context budgets and uncertainty.
    Compare actual layer context clamps with estimator growth/reset bounds.
    State byte deficit for an infeasible plan; do not count estimates as fits.

- [ ] **I7 — Attribute swap and pressure to their first triggering phase**
  - Files: phase events and OS samples in `evidence/runs/<run-id>/`, notes.
  - Intent: correlate integrity reads, mapping, locking, allocations, prefill,
    decode, reset and teardown with system memory effects in safely admitted runs.
  - Verify: baseline versus new swap, process versus system counters, units,
    physical footprint plausibility, pressure/wired/compressor state and
    page-in attribution. Include safe growth/reset observations where possible;
    record unknown ownership and unavailable contexts explicitly.

- [ ] **I8 — Attribute model-loading latency**
  - Files: release loader phase evidence and summary, notes; optional diagnostic
    timing harness after code-change authorization, with no production trust changes.
  - Intent: quantify hashing/read volume, repeated inspections, metadata,
    mapping, locking, pipeline setup and natural cache-warming effects.
  - Verify: authenticated release path, exact call counts, first/repeated read
    distinction, at least three interleaved pairs for comparative claims,
    median/min/max/MAD and instrumentation cost. Never time the debug admission
    test as a release model load.

- [ ] **I9 — Attribute prefill and decode latency on actual production routes**
  - Files: GPU/host profiling and unprofiled run evidence, notes.
  - Intent: distinguish paging, weight/head bandwidth, decoding math,
    attention/KV, dispatch/sync and branch/default costs.
  - Authorized preliminary: record the synthetic K4 colmajor check already run,
    then compare the current EXL3 route with the unreachable `_bench` candidate
    in at least three interleaved pairs at a real projection shape. Keep this
    evidence separate from full-model release measurements. Synthetic A/B is
    complete; a real-weight projection comparison remains open.
  - Verify: resolved routes and shapes; end-to-end TTFT/prefill/decode metrics,
    matched context/token counts, >=3 interleaved pairs, host telemetry and
    spread. Label bandwidth bounds theoretical and exclude reference/tap work
    from production performance. No speed conclusion from an unsafe arm.

- [x] **I9a — Screen K4 column-major candidate on synthetic and real projections**
  - Files: `crates/engine/tests/rate4_colmajor_bit_exact.rs`, run evidence, report,
    and handover notes.
  - Intent: compare the unreachable candidate with the production dispatcher and
    independent scalar reference at a real layer shape, then repeat on actual
    q-projection bytes and transforms without full-model loading.
  - Verify: three interleaved pairs at 5376x8192; verify real route is
    `linear_gemv_exl3_k4_mcg`; retain the synthetic mismatch; confirm real
    candidate/production normalized-L2 errors are both about `3.39e-4` and the
    candidate is slower in the measured run. Run existing real projection suite.
    This rejects a speculative production route switch; it does not complete I9.
  - Evidence: `evidence/runs/2026-10-20-synthetic-k4-route-ab.md` and
    `evidence/runs/2026-10-20-real-k4-projection-route-ab.md`.
  - Commit: to be recorded immediately after the diagnostic evidence commit.

- [ ] **I10 — Prove or reject causal hypotheses with controlled comparisons**
  - Files: `evidence/hypotheses.json`, paired-run evidence, notes.
  - Intent: explain each symptom and determine interactions; change one safe
    diagnostic factor per comparison and retain negative results.
  - Verify: failing baseline, discriminating control/reference, actual route
    reachability, counterevidence and confounders. Sabotage each new diagnostic
    coverage claim and restore it. Unsafe/unavailable controls remain unresolved.

- [ ] **I11 — Publish the causal report and proposed next implementation scope**
  - Files: `report.md`, evidence index, this checklist and handover notes.
  - Intent: explain causes, physical feasibility and measured costs; rank the
    smallest justified fixes and their future quality/memory/speed checks.
  - Verify: audit R1–R7 and every acceptance criterion against primary evidence;
    distinguish proven, excluded-with-scope and unresolved hypotheses. Keep
    investigation incomplete if a symptom remains unresolved. No production
    fix, default change, checkpoint replacement, or old-goal completion claim.

## Execution ledger rules

Read-only research checkpoint: initial source/history/metadata findings are in
`report.md`, `evidence/inventory.json`, `evidence/memory-ledger.csv`, and the
handover notes. This includes the prior swap-fix audit, route/trust/harness gaps,
and a newly identified estimator/runtime capacity-bound mismatch. These are
partial I1/I2/I4/I6/I8/I9 observations; no investigation task is marked complete.

After each future completed task, update this file immediately with its actual
commit hash and evidence paths, append learned facts to the handover notes, and
commit that task separately. Amend the spec and plan first if reality changes
scope. A checked task requires its stated verification, including recorded
sabotage failures wherever coverage is claimed. Partial evidence is a progress
checkpoint, not task completion.
