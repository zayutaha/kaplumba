# Tasks: Gemma 4 EXL3 4 bpw integration

Implementation is underway. Complete one task at a time, update this file and
`implementation_notes.md` immediately, and commit with
`spec/exl3-4bpw-integration: Tn ...`.

Ownership note (2026-10-19): unfinished production work in T6–T8, T11–T12, and
T14 is superseded by `spec/4bpw-coherence-memory-pressure`. Do not implement
those portions from this historical checklist; completed commits remain valid
prerequisites. T9–T10 retain their recorded format/product evidence, and T13 is
closed only through the new spec's final regression task.

- [x] **T1 — Canonical EXL3 descriptor and fail-closed metadata validation**
  - Commit: `90bbf056`.
  - Files: `crates/engine/src/config.rs`, `crates/engine/src/safetensors.rs`,
    focused config/header tests.
  - Intent: represent nominal 4 bpw separately from per-module integer rates;
    canonicalize `mcg`, `mul1`, and `3inst`; validate markers, multipliers,
    packed/unpacked signs, layout, shapes, dtypes, and harmless unknown fields
    before allocation.
  - Test: exercised all integer rates in descriptor fixtures, nominal 4 bpw
    with a 5 bpw module, the `3inst`/`plain` alias, packed signs, harmless versus
    decoding unknown fields, wrong rate rejection, marker payload validation,
    and existing shard offset boundaries. Full multi-codebook and packed/unpacked
    end-to-end matrix remains in T2–T4.

- [x] **T2 — Construct model linears from per-module descriptors**
  - Commit: `36823c08`.
  - Files: `crates/engine/src/model.rs`, `crates/engine/src/safetensors.rs`,
    loader/dispatch-selection tests.
  - Intent: remove checkpoint-wide MCG/rate assumptions and pass each validated
    module's rate, codebook, layout, and sign representation into
    `QuantizedLinear`.
  - Test: a nominal 4 bpw recipe with rate-5 3INST and rate-7 Mul1 modules
    selects distinct descriptors and sign/layout forms; invalid rate metadata
    fails before model construction. Forcing rate 4/MCG made the test fail at
    the explicit rate assertion.

- [x] **T3 — Prove row-major decode for the integer/codebook matrix**
  - Commit: `8f66c2d5`.
  - Files: `crates/kernels/src/linear.rs`, `linear.metal`, CPU EXL3 reference and
    focused matrix tests.
  - Intent: retain specialized MCG routes and prove generic `mul1`/`3inst`
    routing for integer rates `1..=8`.
  - Test: CPU-versus-Metal `gemv_buffer` matrix over 24 rate/codebook pairs,
    aligned and 2 byte offset storage; assert route identity and numeric result.
    Sabotaged rate routing, codebook value, and packed offset each failed.

- [x] **T4 — Prove prefill and fallback routing for every supported variant**
  - Commit: `aa6701e0`.
  - Files: `crates/kernels/src/linear.rs`, `linear.metal`, prefill/MRHS tests.
  - Intent: make the MCG 3 bpw MRHS specialization run only when eligible and
    route all other supported integer variants through generic GEMM.
  - Test: CPU parity for rates `1..=8` and all codebooks at 17 queries; route
    identity around 1/2/16/17/32/33 queries for Plain and MCG; output row tails;
    all cases pass. Removing the non-MCG fallback gate failed the explicit route
    assertion.

- [x] **T5 — Make trellis transposition rate-general and numerically proven**
  - Commit: `d9f72a43`.
  - Files: `crates/engine/src/exl3.rs`, focused reorder tests.
  - Intent: expose a rate-aware tile-grid transpose using `16 * module_bits`
    words per tile and preserve the legacy 3 bpw wrapper/head exception.
  - Test: rates `1..=8`, square one-tile and rectangular grids, bad rates,
    alignment, wrong widths, arithmetic overflow, and byte identity inside each
    tile. Reintroducing the 48-word width failed at rate 1.

- [ ] **T6 — Replace destructive repacking with transactional validation**
  - Commits: `380f95ea`, `63a0ed1a`, `a6b046ba`, `23239322`, plus the durability follow-up below; full installed checkpoint repack and one-token source/repack parity passed. Failure-injection and sabotage coverage remains pending.
  - Follow-up commit `e9ac9c29`: added injected partial-shard-write failure coverage; owned temporary cleanup and no destination publish pass. Six repacker tests pass. Header/shard I/O boundary injection and label/width sabotage remain open.
  - Files: `crates/engine/src/bin/repack_model.rs`, repacker integration tests.
  - Intent: refuse an existing destination, write an owned sibling temporary
    directory, align all tensors, preserve source/unknown metadata/vision bytes,
    validate the complete result plus sampled decodes, and atomically publish.
  - Test: valid row-to-column conversion, disk/error injection at header and
    shard boundaries, malformed trellis, killed run, stale owned temporary,
    unrelated temporary, existing destination, source immutability, and no false
    `colmajor` label. Sabotage label and width validation.

- [ ] **T7 — Lock embedding and vision offload invariants**
  - Additional commit: `4c7a4b98` adds explicit failing-`MADV_RANDOM` coverage; `b5b0431c` records the two offload sabotage results.
  - Progress: sabotage verified the loader-level vision exclusion (`source_bytes` became 6 instead of 2) and embedding classifier; restored zero-copy/unpinned embedding and vision residency fixtures pass. Added a failing-address `MADV_RANDOM` syscall test alongside the successful mapped-embedding test. Per-accounting-path copy/pin/residency sabotage remains open.
  - Commits: `01a3721d`, `c3a10399`, `7a204191`, `ae203280`, `7db67cc2`, `44ad091b`, `625e6cb8`. Forced short production load reported 20,041,212,740 B checkpoint; 18,889,725,668 B selected text; 1,151,487,072 B vision; 2,818,572,288 B mapped embedding; 18,503,396 B arena; 15,937,044,480 B pinned (15,943,712,768 B unique); 16,077,854,436 B residency; 0 alignment copies. Vision tensor count (356) and further-offload audit are recorded in the census/spec notes. Lightweight header-only production inspection reports 0 text/vision shared pages and 0 vision payload bytes on shared pages.
  - Files: `crates/engine/src/safetensors.rs`, `weights.rs`, `model.rs`, placement
    and residency tests.
  - Intent: keep BF16 embedding file-backed/unwired/outside residency with direct
    sparse GPU row reads; ensure vision ranges are never selected, copied,
    deliberately pinned, registered, or dispatched, while accounting separately
    for unavoidable page-rounded overlap.
  - Offload candidate audit: the 2.819 GB embedding and 1.409 GB LM head are
    already file-backed; 1.151 GB vision is excluded; 14.643 GB layer trellises
    are file-backed but pinned because unpinned runs regress badly. The forced
    census leaves only 18,503,396 B in the Metal arena for remaining tensors,
    so no additional offload candidate has a meaningful memory upside without
    a new speed risk. See `implementation_notes.md` (R7 audit).
  - Test: zero-copy offset correctness, `MADV_RANDOM` success/failure, arena and
    residency census, shared-page adjacency, all known vision prefixes, and the
    real checkpoint's expected 2.819 GB embedding plus 356/1.151 GB vision
    census. Deliberately include each excluded class in copy/pin/residency and
    observe the invariant test fail.

- [ ] **T8 — Add pre-allocation capacity admission**
  - Commit `11d2b86b` contains the first admission implementation; the task remains open for calibrated reserves and safe 16k physical acceptance.
  - Follow-ups: `bfe23977` invalid override handling, `cc1b7c3e` release guard validation, `d72d7d8e` exact weight-estimate accounting, and `d5fa48ea` exact KV/reserve accounting.
  - Invalid `KAPLUMBA_CONTEXT_LIMIT` now warns and falls back to 32768 instead of panicking; focused boundary test, CLI/web-feature check, and formatting check pass.
  - Release CLI rebuilt successfully; fresh 16k dry-reject was 22,419,329,772 B peak vs 10,656,595,968 B supply, safe context 0, with system swap unchanged at 3,599 MiB before/after.
  - Exact placement byte-count test passes; independently removing the trellis page, alignment, arena payload, or embedding exclusion each made it fail at the equality assertion. Threshold sabotage and restoration are recorded in `implementation_notes.md`.
  - Exact KV fixture totals (2k/4k/8k) pass; removing the 4-byte per-slot term fails all totals. Removing the 1 GiB driver/scratch reserve fails the 3 GiB reserve assertion. Both sabotages were restored and admission tests pass.
  - Progress: added header-only placement/KV estimate, host available-supply and swap snapshot, context ceiling override, monotonic safe-context calculation, and a pre-Metal/pre-payload rejection gate for 4 bpw. Five admission unit tests and the context-override bounds test pass; CLI/web-feature check passes. The release CLI rejected the installed checkpoint at 32k (23,762,162,412 B peak) and 16k (22,419,329,772 B peak) before payload mapping; at 16k available supply was 10,606,149,632 B and safe context was 0. System swap stayed at 3,655 MiB before and after. Sabotaging the admission threshold made `admission_reports_largest_context_and_rejects_before_load` fail at its expected `Insufficient` assertion. Reserve calibration and successful 16k physical validation remain pending.
  - Files: engine inspection/allocation modules, `model.rs`, memory proof tests.
  - Intent: compute physical demand from the validated placement plan, selected
    context KV, fixed scratch, driver overhead, and system reserve; reject an
    unsafe request before payload mmap or Metal allocation and report the safe
    context.
  - Test: exact KV boundaries, arithmetic overflow, low-memory and existing-swap
    states, monotonic safe-context result, no-allocation rejection probe, and
    reconciliation with `/usr/bin/time -l` plus system wired telemetry. Sabotage
    each major term and observe the estimator test fail.

- [ ] **T9 — Expose the descriptor through existing product strings**
  - Commits: `5d4cb69e`, `357f05a6`, `00188971`. Formatter/API catalog-label tests pass; source/repacked CLI label smoke runs pass; full server suite now passes 35/35, including the exact catalog/load schema test, catalog route, swap semantics, and failed-worker state tests. Browser-level UI discovery verification remains pending.
  - Schema regression test commit: `00188971`.
  - Progress: exact catalog/load response key-set test passes with an EXL3 label. Renaming serialized `status` caused a failing key-set assertion, then was reverted. Browser-level UI discovery check remains open.
  - Files: engine descriptor formatter, `crates/cli/src/main.rs`, `chat.rs`,
    `serve.rs`, `crates/server/src/api.rs`, `worker.rs`, and current UI display
    tests as needed.
  - Intent: show layer/head rate, codebook, and layout in CLI, model catalog,
    active status, and web UI without changing API schemas; keep failed loads
    from becoming ready.
  - Test: CLI/chat/server/web fixtures for source/repacked and invalid models,
    model swap rollback, unchanged serialized field sets, and stable model
    fingerprint behavior. Preserve unrelated dirty server edits.

- [ ] **T10 — Run real packed-weight correctness gates**
  - Progress (commit `fe82b08a`): installed MCG real-weight decode/prefill passed; EXL3 codec Metal matrix passed 2/2 and linear Metal matrix passed 9/9 (all integer-rate codebooks in the general decode and prefill routes, plus Mul1 fractional rates). Corrected the Metal codec oracle to round to fp16 and the fractional MMA fixture's MCG/Mul1 mismatch. Pinned upstream Mul1/3INST real tensor fixtures and intentional rate/codebook/layout corruption checks remain pending.
  - Files: existing `rate4_8_real_weights_bit_exact.rs`, new upstream fixture
    files/tests if needed, implementation notes.
  - Intent: validate real MCG tensors from `Gxma-4-bit-split` and pinned upstream
    `mul1`/`3inst` tensors against the independent CPU reference.
  - Test: decode and prefill on representative q/k/v/o/gate/up/down/head shapes;
    record error/RMS and pipeline identity. Force wrong rate, codebook, and layout
    separately and observe numeric failure rather than accepting a load error as
    kernel coverage.

- [ ] **T11 — End-to-end source/repack and product acceptance**
  - Files: end-to-end engine/CLI/server tests and implementation notes.
  - Intent: load direct row-major and repacked column-major checkpoints through
    every entry point; compare logits, deterministic greedy tokens, and model
    labels; manually inspect coherent text.
  - Test: fixed corpus, repeated-process determinism, malformed model errors,
    CLI chat, server swap, web discovery, no media/vision dispatch, NaN/Inf scan,
    and source/repack equivalence. Record the independent-engine limitation if a
    CUDA host remains unavailable.

- [ ] **T12 — Prove 16k memory safety and characterize 4 bpw performance**
  - Progress: forced one-token production load succeeded with 0 process swap operations, but system swap grew 1,185.57 MiB (3,636.12 → 4,821.69 MiB); top-unused fell to 201 MiB. This fails the system-swap acceptance criterion and is not 16k evidence.
  - Files: measurement harnesses already in the repository, evidence and
    implementation notes; product code only if a measured blocker requires a
    spec-compliant fix.
  - Intent: meet the zero process/system swap, pressure-level-1, bounded-page-in,
    fixed-scratch, and successful 16k requirements; record load, TTFT, prefill,
    decode, and physical memory at 1k/2k/8k/16k.
  - Test: `scripts/gpuq try`, interleaved controls, at least three A/B pairs,
    `/usr/bin/time -l`, `top`, `vm.swapusage`, pressure level, and six-second
    page-in samples. Also prove an unsafe context is rejected before allocation.

- [ ] **T13 — Protect 3 bpw and close the spec**
  - Files: regression suites, `tasks.md`, `implementation_notes.md`.
  - Intent: rerun deterministic correctness and interleaved load/prefill/decode/
    memory controls for `Gxma-repacked`, complete sabotage records, demonstrate
    every acceptance criterion, and close all discrepancies.
  - Test: focused suites from T1–T12, then repository formatting, check, clippy,
    and test commands appropriate to all touched crates; final GPU acceptance
    remains serialized through `scripts/gpuq`.

- [ ] **T14 — Add an explicit capacity-admission override**
  - Progress: `KAPLUMBA_FORCE_LOAD=1` now skips only `plan.check()` while
    preserving the context and emitting the estimate plus swap/failure warning.
    `cargo fmt --all -- --check`, release CLI build, and `git diff --check` pass.
    Runtime re-verification remains pending: the preceding forced load raised
    global swap by 1,542.50 MiB and the current host has not been re-cleared.
  - Files: `crates/engine/src/model.rs`, admission integration documentation,
    and `implementation_notes.md`.
  - Intent: recognize `KAPLUMBA_FORCE_LOAD=1`, bypass only the pre-allocation
    capacity rejection, and print a clear warning while retaining all normal
    context settings and memory diagnostics. The override may cause swap or
    load failure and is excluded from zero-swap acceptance.
  - Verification: build the release CLI and confirm its forced path reaches
    model loading; do not run a second model load without a fresh GPU/memory
    check.
