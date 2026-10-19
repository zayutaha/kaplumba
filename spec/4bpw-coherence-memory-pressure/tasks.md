# Tasks: 4 bpw coherence and memory pressure

No implementation task is complete. Execute one task at a time. After its tests
and required sabotage pass, update this file and `implementation_notes.md`, then
commit with `spec/4bpw-coherence-memory-pressure: Tn <summary>`.

- [ ] **T1 — Freeze baselines, corpus, and evidence format**
  - Files: new fixtures/helpers under `crates/engine/tests/` and spec evidence.
  - Intent: identify source/repacked digests, exact prompts, seeds, sampler
    settings, route IDs, comparison metrics, and system telemetry schema.
  - Verify: fixture parsing, stable prompt hashes, invalid evidence records, and
    exact 1k/2k/8k/16k token-boundary construction without loading the model.

- [ ] **T2 — Implement complete streaming repack validation**
  - Files: `crates/engine/src/bin/repack_model.rs`, `exl3.rs`, focused tests.
  - Intent: validate every transformed tile position and every copied byte with
    bounded memory, checked arithmetic, and first-error diagnostics.
  - Verify: rectangular/rate `1..=8`/multi-shard fixtures, malformed/truncated
    data, all I/O boundaries, and transpose-index sabotage observed failing.

- [ ] **T3 — Publish a versioned, cryptographically bound repack manifest**
  - Files: repacker, manifest types, format tests.
  - Intent: record checkpoint/file/tensor identity and publish only after an
    independent full-tree verification and durability sync.
  - Verify: transformed/copied/vision/head records, path normalization, unknown
    versions, sidecar mismatch, interrupted publish, stale owned temp, unrelated
    temp, existing destination, and source immutability; sabotage each identity
    field that is claimed covered.

- [ ] **T4 — Fail closed on untrusted column-major checkpoints**
  - Files: `safetensors.rs`, model inspection/loading, verification tests.
  - Intent: reject missing/stale/corrupt manifests before Metal or payload mmap;
    recompute BLAKE3-256 file digests and always run deterministic probes.
  - Verify: byte/header/layout/file identity corruptions and exact
    regeneration diagnostics; prove rejection precedes Metal and payload access.

- [ ] **T5 — Prove production column-major projection routes**
  - Files: `linear.rs`, relevant Metal source only if evidence finds a defect,
    CPU-reference and route-identity tests.
  - Intent: establish CPU parity for real 4 bpw q/k/v/o/gate/up/down shapes and
    the 8 bpw head, including offsets, tails, query counts, and dispatch routes.
  - Verify: R4 projection thresholds; rate/layout/codebook/offset/route sabotage
    must produce numeric or route failure rather than an unrelated load error.

- [ ] **T6 — Localize and correct full-model divergence**
  - Files: model diagnostic hooks, serialized real-checkpoint comparison test,
    then only the first proven defective implementation path.
  - Intent: compare layer taps and raw/softcapped logits from source and freshly
    repacked checkpoints and correct the earliest divergence.
  - Verify: complete corpus, finite-value checks, R4 logit bounds, route IDs,
    pipeline on/off, repeated processes, and a sabotage at the corrected branch.
    Amend spec/plan before editing if the proven cause is outside current scope.

- [ ] **T7 — Prove templates and sampled-token coherence**
  - Files: `chat.rs`, `sampler.rs`, CLI/server fixtures; production code only if
    these tests identify a defect.
  - Intent: make exact prompt rendering and CPU/device sampling behavior equal
    across CLI, chat, server, source, and repacked paths.
  - Verify: roles, BOS/EOS, multi-turn, Unicode, reset, top-k ordering, top-p
    boundary, RNG advancement, fixed seeds, pipeline on/off, 200-token outputs,
    and independent template/sampler sabotages.

- [ ] **T8 — Add a model-specific 16k default and unified context policy**
  - Files: config/model/generate/chat plus CLI/server status and focused tests.
  - Intent: default 4 bpw to 16k while preserving 3 bpw at 32k; apply one
    effective bound to generation, chat, KV, admission, and product reporting.
  - Verify: defaults, explicit 64/16k/32k overrides, malformed/out-of-range
    values, source/repacked equality, server status, and unchanged 3 bpw default.

- [ ] **T9 — Build and benchmark the adaptive weight residency plan**
  - Files: `weights.rs`, admission-facing plan types, placement tests/evidence.
  - Intent: account and lock layer/head ranges separately, preflight required-hot
    bytes, and choose the smallest plan that passes page-in and speed gates.
  - Verify: page rounding/deduplication, shared boundaries, lock limits/partial
    failures/unlock pairing, three interleaved head and candidate-layer A/B pairs
    at short/16k, and pin-selection sabotage.

- [ ] **T10 — Lock embedding and vision exclusion invariants**
  - Files: `safetensors.rs`, `weights.rs`, placement/accounting tests.
  - Intent: keep the embedding sparse/unpinned and every vision range outside
    text copy, pin, residency, and dispatch under every residency plan.
  - Verify: all known prefixes, adjacent shared pages, mapping offsets, placement
    totals, real checkpoint census, and separate copy/pin/residency sabotages.

- [ ] **T11 — Bound KV transitions and shrink caches on reset**
  - Files: `gpu_cache.rs`, model/chat reset paths, admission transition model,
    cache lifecycle tests.
  - Intent: retain exact on-demand FP16 growth, charge old-plus-new overlap, and
    replace oversized caches with baseline allocations after synchronization.
  - Verify: every growth rung/boundary/overflow, pending-GPU-work ordering,
    sliding-ring migration, reset token equivalence, and five grow/reset cycles
    without capacity or memory staircase; sabotage the shrink and wait steps.

- [ ] **T12 — Make admission use the physical memory plan**
  - Files: `admission.rs`, model load diagnostics, CLI/server error plumbing.
  - Intent: include selected pin plan, KV transition peak, driver allowance, and
    20% physical headroom; print an exact safe-context retry command; preserve
    literal-`1` diagnostic force semantics.
  - Verify: arithmetic/overflow, existing swap, constrained supply, safe-context
    monotonicity, rejection before mapping, executable retry, force values, and
    admission-threshold sabotage.

- [ ] **T13 — Complete end-to-end coherence acceptance**
  - Files: acceptance harness/evidence and implementation notes.
  - Intent: prove freshly regenerated repacked output is coherent and equivalent
    through engine, CLI generation, interactive chat, server, and web-backed chat.
  - Verify: at least five prompts × 200 tokens for greedy/default sampling,
    repeated processes, all context bands, finite logits, manual review, failed
    model swap rollback, and unchanged API schemas.

- [ ] **T14 — Complete 16k zero-swap memory acceptance**
  - Files: evidence/notes; product code only after a spec amendment if a newly
    measured blocker requires an unplanned change.
  - Intent: demonstrate normal 16k load, prefill, decode, idle, and reset at
    green pressure, >=4.8 GiB headroom, zero system swap growth, zero process
    swap-outs, and bounded model-file page-ins.
  - Verify: stable baseline, `scripts/gpuq try`, `/usr/bin/time -l`, `top`,
    `vm_stat`, `memory_pressure`, `vm.swapusage`, six-second page-in samples,
    1k/2k/8k/16k runs, grow/reset cycles, unsafe 32k rejection, and telemetry
    parser sabotage.

- [ ] **T15 — Protect performance and close the spec**
  - Files: regression evidence, `tasks.md`, `implementation_notes.md`, and parent
    spec cross-references.
  - Intent: show no statistically significant decode regression, characterize
    TTFT/prefill/load/reset, protect 3 bpw, close superseded parent tasks, and
    demonstrate every acceptance criterion.
  - Verify: at least three interleaved A/B pairs with medians/ranges/MAD, full
    focused suites, formatting/check/clippy/tests for touched crates, 3 bpw
    correctness/memory/performance controls, and an audit of all sabotage logs.
