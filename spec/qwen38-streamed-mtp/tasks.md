# Task ledger: Qwen38 streamed native MTP

Current authorization: implementation of this spec is authorized. The user is
handling model acquisition; the partial download previously started here was
deleted at the user's request. D1 is complete, D2 remains pending until a full
verified snapshot is available, and T tasks are active implementation work.

After every task: run its focused checks and relevant regressions, deliberately
sabotage the actual branch before claiming test coverage, restore it, immediately
update this ledger/notes, and commit only that task's files. Record the resulting
hash immediately (a separate ledger follow-up commit may record a commit's hash).
Never stage another workstream's dirty files. Failed speed experiments stay
recorded and do not satisfy the feature's acceptance.

## Current delivery

- [x] **D1r — Review and reconcile the active implementation handoff.**
  - Files: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`.
  - Intent: replace stale D1-only statements with current implementation status;
    document the no-n-gram diagnostic boundary and current feasibility blocker.
  - Verify: requirement/settings remain consistent, implemented modules/statuses
    match the ledger, no diagnostic can pass exact-model acceptance, and
    `git diff --check` passes. No model/test run is claimed.
  - Outcome: reconciled implemented modules and task dependencies; documented
    the no-n-gram diagnostic boundary and current model/backend/memory blockers.
    `git diff --check` passed. No model or product test was run.
  - Commit: `6ca23283` (`spec/qwen38-streamed-mtp: reconcile handoff`).

- [x] **D1 — Draft and validate the confirmed handoff.**
  - Files: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md` here.
  - Intent: freeze the corrected non-thinking profile, 12-cell speed matrix,
    complete 18 GiB peak cap, isolated CLI scope, design, evidence and next steps.
  - Verify: required document sections, R1-R12 mapping, task IDs/dependencies,
    existing source links, byte/time arithmetic, explicit unmeasured claims and
    docs-only diff/whitespace. No runtime or test-coverage claim.
  - Outcome: four documents validated; 36 unique task IDs and all 12 requirement
    mappings checked; relative links, numeric bounds, corrected sampling profile
    and future-task status checked. No product code or runtime acceptance claim.
  - Commit: `2a426d7ecaf5c59bae9f470b57f4a33e80565ece`; this ledger follow-up
    records the resulting documentation commit.

- [ ] **D2 — Verify the user-provided immutable model download.**
  - Files: model directory outside the repository; this ledger and notes for the
    receipt/status. No project downloader or product source change.
  - Intent: verify all 23 files / 62,815,131,785 bytes at revision
    `65c895314393431c09050b2e04e250836b3a6eb4`, including the n-gram table and MTP patch.
  - Verify: all final sizes and upstream SHA-256/Git blob identities, no `.part`
    files, manifest completion timestamp, and a final independent inventory.
    Confirm the verifier diagnoses an intentionally wrong expected digest on a
    small fixture before claiming its corruption coverage. Do not load a model.
  - Progress: the partial transfer was deleted at the user's request. The user
    is handling acquisition; verify the destination only after they finish.
  - Commit: pending; background transfer initiation is not download completion.

## T1 — Provenance, workloads and independent semantics

- [ ] **T1a — Freeze implementation provenance and local conditions.**
  - Files: future `evidence/provenance.json`, notes; no product edit.
  - Intent: record clean isolated worktree/target, source/binary/toolchain hashes,
    verified snapshot/patch/reference identities, GPU/memory/disk conditions.
  - Verify: source/hash mismatch and incomplete download are diagnosed; model
    acquisition has not loaded the GPU or changed Gemma's files. Depends on D2.
  - Commit: pending.

- [ ] **T1b — Freeze exact-length Instruct fixtures and benchmark accounting.**
  - Files: future `evidence/fixtures/`, `evidence/fixture_manifest.json`,
    `crates/engine/examples/qwen38_fixture_tokens.rs`.
  - Intent: three prose/reasoning families, two exact rendered lengths, sampled
    profile .7/.80/20/0/1.5/1 and greedy control, 512-token budget, fixed seeds;
    preserve raw prompts/IDs/hashes and define prefill/decode counting.
  - Verify: template mode, 8,192/16,384 IDs, required generation headroom, changed
    fixture/hash/count rejection and no repeated-text/cache-trained padding.
    Depends on T1a; use standalone CPU tokenization before runtime integration.
  - Commit: pending.

- [x] **T1c0 — Establish the synthetic four-stream HC scalar oracle.**
  - Files: new `qwen38/reference.rs`, `tests/qwen38_reference.rs`.
  - Intent: encode grouped RMS normalization, residual writes, sigmoid injection
    weights and stream collapse for synthetic BF16 values.
  - Verify: distinct per-stream fixtures, zero/large gates, invalid geometry,
    BF16 boundaries and direct formula fixtures. This is a scalar oracle only;
    real tensor semantics remain gated on T1c/D2.
  - Outcome: added independent BF16 grouped RMS, stream residual-write, sigmoid
    injection-weight, and gated stream-collapse reference operations.
  - Verify: rustfmt passed; `cargo test -p kaplumba-engine --test
    qwen38_reference` (5 passed). Removing the configured `/ stream_count` from
    injection logits made the saturated negative-gate check fail (0 versus
    `2.7739588e-11`); restored and reran all five tests. Source formulas are
    cited in implementation notes. No model was loaded.
  - Commit: `0e2e02e1` (`spec/qwen38-streamed-mtp: T1c0 HC reference`).

- [ ] **T1c — Establish checkpoint-backed independent semantic fixtures.**
  - Files: new `qwen38/reference.rs`, `tests/qwen38_reference.rs`, fixture data.
  - Intent: independent EXL3 decode and HC/GDN/QSA/PLE/MoE/head fixtures, correct
    native MTP stream/position semantics and patch identity before optimization.
  - Verify: adversarial signs/codewords, dimensions, causal boundaries and real
    bounded tensor samples; mutations of decoder/routing/positions must fail.
    The production decoder cannot also be the only oracle. Depends on T1a.
  - Commit: pending.

## T2 — Qwen metadata and tokenizer boundary

- [x] **T2a — Add the Qwen-specific configuration boundary.**
  - Files: new `qwen38/config.rs`; `lib.rs` export; pinned config fixture/tests.
  - Intent: validate `qwen4_exp` geometry/layer types/token IDs separately from
    Gemma; read summary 2.05 as metadata, not a module kernel rate. This metadata
    task is independent of model shard acquisition and T1 tensor semantics.
  - Verify: pinned config fixture plus malformed/missing/mismatched geometry,
    unsupported models and accidental Gemma admission. The full immutable
    revision is pinned here; T2b verifies its tensor inventory after D2.
  - Outcome: added a separate Qwen config parser for the pinned `qwen4_exp`
    architecture, fixed layer cadence, HC/GDN/QSA/MoE/PLE/MTP geometry, token
    IDs and EXL3 summary. It preserves Gemma's existing config gate and labels
    2.05 as model-average metadata only. The fixture is the exact upstream
    `config.json`, pinned by SHA-256 in `implementation_notes.md`.
  - Verify: `rustfmt --edition 2024 --check` on the touched Rust files;
    `cargo test -p kaplumba-engine --test qwen38_config` (6 passed);
    `cargo test -p kaplumba-engine --lib config::tests` (7 passed). Inverting
    the root model-type guard made the minimal Gemma-rejection case fail; the
    guard was restored and both suites passed.
  - Commit: `3c5911ac` (`spec/qwen38-streamed-mtp: T2a Qwen config boundary`).
  - Follow-up: activation dtype is now explicit (`bfloat16` for this checkpoint);
    the parser rejects other formats until implemented. Commit:
    `cc36f085` (`spec/qwen38-streamed-mtp: T2a activation dtype`).

- [ ] **T2b — Build immutable Qwen tensor and byte-budget descriptors.**
  - Files: new `qwen38/weights.rs`; low-level safetensors reuse if necessary.
  - Intent: native MUL1 K2/K3/K4 shapes/signs/scales/layout, source ranges,
    target/MTP/patch separation, overflow-safe unique backing ledger.
  - Verify: actual headers/quant metadata; malformed ranges/rates/patches,
    alignment, stale index total, duplicate IDs, omitted vision residency.
    Keep the n-gram table source-backed and fetch bounded rows; never load the
    full table as resident memory. Include row-read scratch in the memory ledger.
    Depends on T2a; no full expert-bank materialization.
  - Commit: pending.

- [x] **T2c0 — Add the isolated text-only non-thinking prompt renderer.**
  - Files: new `qwen38/tokenizer.rs`, `tests/qwen38_tokenizer.rs`.
  - Intent: render the upstream Qwen user-turn and non-thinking assistant prefix;
    reject empty text and obvious media markers before tokenization.
  - Verify: exact template string, Unicode/newline preservation, empty input and
    image/audio/video rejection. This stage makes no tokenizer-ID claim and can
    proceed without T1b or checkpoint files.
  - Outcome: added the pure Instruct renderer with the upstream non-thinking
    `<think>\n\n</think>\n\n` generation prefix, template trimming, and text-only
    media-marker rejection. The actual checkpoint tokenizer IDs remain untested.
  - Verify: `rustfmt --edition 2024 --check` on the three touched Rust files;
    `cargo test -p kaplumba-engine --test qwen38_tokenizer` (4 passed). Removing
    the empty line inside the non-thinking block made the exact prompt test fail;
    restored and reran all four tests. No checkpoint or GPU was loaded.
  - Commit: `94f0e4af` (`spec/qwen38-streamed-mtp: T2c0 prompt renderer`).

- [x] **T2c1 — Add the tokenizer loader and streaming interface.**
  - Files: `qwen38/tokenizer.rs`, `tests/qwen38_tokenizer.rs`.
  - Intent: load `tokenizer.json`, encode the non-thinking text prompt, expose
    special/media IDs, and stream decoded output through a callback.
  - Verify: synthetic tokenizer fixture for prompt markers, media-ID rejection,
    Unicode output, unknown IDs and stream completion. This validates the API,
    not the checkpoint's numeric token mapping; independent of T1b.
  - Outcome: added local `tokenizer.json`/optional `tokenizer_config.json`
    loading, prompt encoding, special/media ID access, sampling exclusions,
    media rejection, and incremental decode with final flush.
  - Verify: `cargo test -p kaplumba-engine --lib qwen38::tokenizer::tests`
    (4 passed); `cargo test -p kaplumba-engine --test qwen38_tokenizer` (4
    passed); rustfmt check passed. Removing configured media IDs made the
    file-backed loader test fail on `loaded.is_media_id(image_id)`; restored and
    reran the suites. These tests use a synthetic tokenizer; real token IDs
    remain gated on T2c/D2.
  - Commit: `61179324` (`spec/qwen38-streamed-mtp: T2c1 tokenizer boundary`).

- [ ] **T2c — Verify the tokenizer against the Qwen checkpoint.**
  - Files: new `qwen38/tokenizer.rs`, `tests/qwen38_tokenizer.rs`.
  - Intent: pinned template, `enable_thinking=false`, correct generation prefix,
    verified checkpoint token IDs, Unicode stream decoding, EOS and
    unsupported-media rejection.
  - Verify: token fixtures, empty/multi-turn/Unicode messages, special IDs,
    partial UTF-8 boundaries and non-thinking template mutation. Depends on T1b/T2a.
  - Commit: pending.

## T3 — Requested sampling, including presence penalty

- [x] **T3a — Define the isolated Qwen sampling profile and CPU semantics.**
  - Files: new `qwen38/sampling.rs`, `tests/qwen38_sampling.rs`.
  - Intent: exact Instruct defaults, presence on generated tokens only, greedy
    penalized argmax, filtering order, validation, explicit RNG/proposal contract.
  - Verify: prompt-only token, first/repeated occurrence, penalty once versus
    frequency, ties, invalid/NaN settings, full support, neutral parameters and
    unmodified Gemma defaults. CPU semantics use synthetic logits and token IDs,
    so this task can proceed before D2/T1/T2; tokenizer and target integration
    remain later tasks.
  - Outcome: added an isolated Qwen profile/sampler, one-time generated-prefix
    presence subtraction, greedy point mass, and normalized filtered target
    distribution. Eight integration cases cover settings, ties, support,
    repetition, invalid inputs and fixed-seed replay. The test failed as expected
    when the active membership branch was deliberately inverted; observed output
    was `[1.0, 2.0, -1.0]` instead of `[2.5, 2.0, -2.5]`.
  - Verify: `rustfmt --edition 2024 --check` on the four touched Rust files;
    `cargo test -p kaplumba-engine --test qwen38_sampling` (8 passed);
    `cargo test -p kaplumba-engine --lib sampler::tests` (7 passed).
  - Commit: `61b373ff` (`spec/qwen38-streamed-mtp: T3a presence sampler`).

- [x] **T3b — Encode the same sampling transforms and history on GPU.**
  - Files: `crates/kernels/src/qwen_sampling.rs`, `qwen_sampling.metal`,
    `tests/qwen_sampling_presence.rs`.
  - Intent: bounded membership state and .7/.80/20/1.5 transforms without a
    full-logit host round trip in normal generation.
  - Verify: GPU/CPU transformed logits/distributions, membership reset and prefix
    boundaries; deliberately alter the active presence branch. Depends on T3a.
  - Outcome: added explicitly constructed Qwen-only Metal kernels for presence-aware
    top-k, reply-local bitmap clear, and token membership update. The Metal test
    matches the CPU top-k order and sampled token for a seeded fp16 fixture and
    confirms reset, generated-prefix seeding, and post-draw membership update.
    The Qwen pipelines are not built by Gemma's shared `ElementKernels` setup.
  - Verify: `rustfmt --edition 2024 --check` on the touched Rust files;
    `cargo test -p kaplumba-kernels --test qwen_sampling_presence` (1 GPU test
    passed). Inverting presence subtraction, breaking bitmap update, and breaking
    bitmap clear each made the active test fail with a ranked-token/bitmap diff;
    all mutations were restored and the final test passed.
  - Commit: `6d5716b9` (`spec/qwen38-streamed-mtp: T3b GPU presence sampler`).

- [x] **T3c0 — Add the isolated exact speculative-sampling reference.**
  - Files: new `qwen38/speculative.rs`, `tests/qwen38_speculative.rs`.
  - Intent: accept proposals with `min(1,p/q)` and draw exact rejection residual
    `max(p-q,0)` from explicit target/proposal distributions.
  - Verify: enumerated small distributions, identical/disjoint support, greedy
    point masses, draw boundaries, invalid/duplicate/non-normalized rows and
    zero residual. CPU reference only; native MTP integration remains T6c.
  - Outcome: added sparse-distribution validation, `min(1,p/q)` proposal
    acceptance, and normalized positive `p-q` rejection correction.
  - Verify: rustfmt passed; `cargo test -p kaplumba-engine --test
    qwen38_speculative` (4 passed). Reversing the residual to `q-p` made the
    correction fixture return token 20 instead of target token 10; restored and
    reran all four tests. Live proposal, RNG, presence-history, and rollback
    integration remain T6c.
  - Commit: `182978a7` (`spec/qwen38-streamed-mtp: T3c0 exact sampler`).

## T4 — Correct single-position Qwen primitives

- [ ] **T4a — Encode four-stream hyper-connections and final mixer.**
  - Files: new `qwen38/hyper_connection.rs`, relevant `qwen38.metal` bindings.
  - Intent: correct read/inject/write/norm operations and final output collapse.
  - Verify: independent fixtures, all four distinct streams, zero/large gates,
    dtype/rounding boundaries and real bounded tensors. Depends on T1c/T2b.
  - Commit: pending.

- [ ] **T4b — Encode GDN convolution, recurrent update and norm/gate.**
  - Files: new `qwen38/gdn.rs`, focused GDN Metal source/bindings.
  - Intent: native FP32 recurrence, head mapping and bounded convolution history.
  - Verify: multi-step reference states, reset, empty/one-token boundaries,
    distinct value/key heads and corrupted state sensitivity. Depends on T4a.
  - Commit: pending.

- [ ] **T4c — Encode QSA indexing and online sparse attention.**
  - Files: new `qwen38/qsa.rs`, focused QSA Metal source/bindings.
  - Intent: unquantized KV/raw index, causal four-token blocks, top-block
    selection, incomplete tail and online-softmax selected-token attention.
  - Verify: tiny independent reference, <=/>2,048 tokens, block/tail/tie/position
    boundaries and absence of context-square allocations. Depends on T4a.
  - Commit: pending.

- [ ] **T4d — Implement bounded PLE hashing and SSD row gathers.**
  - Files: new `qwen38/ple.rs`, `tests/qwen38_ple.rs`.
  - Intent: pinned hash/head primes/EOS segmentation, ng4 row decoding,
    convolution/injection and bounded row I/O without warming the complete table.
  - Verify: beginning/EOS/bigram/trigram/part boundaries, row/scale decoding,
    short/corrupt reads, repeated rows and partial-window restore. Depends on T2b/T4a.
  - Commit: pending.

- [ ] **T4e — Implement exact selected-expert/shared-expert execution.**
  - Files: new `qwen38/moe.rs`, focused routing/MoE Metal source/bindings.
  - Intent: native top-10, original router weights, shared gating, MUL1 expert
    transforms, SwiGLU, down projection and fixed-order reduction on supplied slots.
  - Verify: independent reference, shuffled/duplicate physical slots, all rates,
    expert-ID/byte mutations and late K tiles using the actual dispatched kernel.
    Depends on T2b/T4a.
  - Commit: pending.

## T5 — Bounded ordinary target and CLI baseline

- [ ] **T5a — Assemble the ordinary Qwen target with budgeted ownership.**
  - Files: new `qwen38/model.rs`, `qwen38/weights.rs`.
  - Intent: resident backbone/head, row embeddings, bounded demand expert reads,
    correctly owned GDN/QSA/PLE/HC state, full head and non-MTP serial fallback.
  - Verify: short real-checkpoint traces against semantic fixtures, both required
    context capacities, rejected over-budget loads and error cleanup. Depends on T3b/T4a-T4e.
  - Commit: pending.

- [ ] **T5b — Add fixed-chunk prefill with explicit scratch.**
  - Files: new `qwen38/prefill.rs`, Qwen model/state modules as needed.
  - Intent: causal GDN/QSA/PLE sequence processing; reuse one-layer union/read
    workspaces and fixed activation buffers; no retained graph/pool or L-square mask.
  - Verify: serial/chunked boundaries 1/511/512/513 and block tails, 1k/2k/8k/16k
    state/logit agreement and measured peak capacity/overlap. Depends on T5a.
  - Commit: pending.

- [ ] **T5c — Wire text-only CLI Qwen dispatch and explicit controls.**
  - Files: `crates/cli/src/args.rs`, `main.rs`, Qwen CLI adapter.
  - Intent: separate backend selection, non-thinking Instruct profile, sampler
    flags, 16/18 GiB budgets, context headroom, metrics and serial/MTP switch.
  - Verify: parsing/defaults/overrides, unknown-model/media errors, EOS/output,
    actual .7/.80/20/0/1.5/1 settings and unchanged Gemma CLI defaults. Depends on T2c/T3b/T5b.
  - Commit: pending.

## T6 — Correct native MTP before throughput work

- [ ] **T6a — Load and execute the native MTP head/mixer.**
  - Files: new `qwen38/mtp.rs`, Qwen weights/head fixtures.
  - Intent: authoritative four-stream tap and token pairing, per-stream norm,
    positions, patch mixer, own QSA/MoE and target readout; keep full head resident.
  - Verify: independent head fixtures and real greedy proposal trace; missing or
    wrong patch/tap/position diagnosed. Acceptance rate alone is not semantic proof.
    Depends on T1c/T5a.
  - Commit: pending.

- [ ] **T6b — Verify several positions with exact restorable state.**
  - Files: `qwen38/mtp.rs`, Qwen GDN/QSA/PLE/HC state modules.
  - Intent: each row reproduces a serial target position; bounded snapshot and
    partial-accept restoration of every recurrent/attention/index/PLE/HC boundary.
  - Verify: 1..4 rows, rejection at every position, all accepted, first correction,
    EOS/cancel/length boundaries, repeated reject/retry; mutate live rollback paths.
    Depends on T6a/T5b.
  - Commit: pending.

- [ ] **T6c — Add exact greedy/sampled acceptance with penalties.**
  - Files: `qwen38/mtp.rs`, `qwen38/sampling.rs`, focused acceptance tests.
  - Intent: greedy target identity, actual proposal q, exact p/q acceptance and
    corrected residual, row-causal presence history and safe RNG ownership.
  - Verify: enumerated small distributions, zero/one-hot/disjoint support,
    underflow, repeated drafts, rejected-prefix membership, seeded reproducibility;
    live greedy MTP-off/on IDs and statistically justified sampled checks.
    Depends on T3b/T6b. Nonzero presence must not disable MTP.
  - Commit: pending.

## T7 — Decide which costs must move

- [ ] **T7a — Measure serial/head/verify/all-hit costs on this M4.**
  - Files: new Rust Qwen diagnostic example; `evidence/round_costs.*`, notes.
  - Intent: measure real shapes at both contexts, round yield, penalties, actual
    1..4-row costs and a clearly labeled recorded-route all-hit replay ceiling.
  - Verify: actual PSOs/bytes/settings, GPU queue, no second model instance,
    unprofiled controls and complete wall-time numerator/denominator. Replay is
    attribution only; no fake cache hits in live acceptance. Depends on T6c/D2.
  - Commit: pending.

- [ ] **T7b — Add complete per-request Qwen performance/cache accounting.**
  - Files: actual metrics owner, Qwen model/streaming counters, Rust bench helper.
  - Intent: committed/proposed/rejected counts, per-round times, hit/miss reads,
    useful/late/wasted prefetch, TTFT/pp/s, fallback and memory ledger, tracing off
    for acceptance timings.
  - Verify: independently counted synthetic timing/count boundaries, EOS and
    partial rounds, no omitted host/streaming work and bounded disabled overhead.
    Depends on T7a; update confirmed metric/CLI paths in the plan.
  - Commit: pending.

## T8 — Streamed expert store and cache without hot-path handshakes

- [ ] **T8a — Build/read the lossless contiguous expert sidecar.**
  - Files: new `qwen38/expert_store.rs`, Rust repack example and store tests.
  - Intent: versioned source-bound aligned gate/up/down records and atomic
    publication; preserve the source-range fallback when disk space is insufficient.
  - Verify: complete byte/hash round trip, malformed/duplicate/overlapping ranges,
    stale source, interrupted publication, alignment/padding and disk-full recovery.
    Depends on T2b/T4e; no source overwrite or user-file deletion.
  - Commit: pending.

- [ ] **T8b — Implement a budgeted cache and stable GPU slot map.**
  - Files: new `qwen38/expert_cache.rs`, cache tests.
  - Intent: exact native records, counted page padding, per-layer/union floors,
    measured hotness/adaptive eviction, immutable in-flight mappings and leases.
  - Verify: zero/tiny budgets, collisions, all-hit/all-miss, layer skew, eviction
    under live readers, stale generations and no allocation beyond the ledger.
    Depends on T8a/T5a.
  - Commit: pending.

- [ ] **T8c — Fill safe slots through a bounded positioned-read pool.**
  - Files: new `qwen38/expert_io.rs`, cache/store integration tests.
  - Intent: direct reads into shared slots, bounded workers/bytes, F_NOCACHE,
    complete-before-publish ownership, cancellation and clean shutdown.
  - Verify: short reads/EINTR/error/corruption, cancellation mid-fill, stale
    completion, bounded queue, cleanup and record-sized uncached latency.
    Depends on T8b; all temporary/extra pages count toward 18 GiB.
  - Commit: pending.

- [ ] **T8d — Execute GPU cache hits without unconditional per-layer CPU waits.**
  - Files: Qwen model/MoE encoder and cache-map Metal path; narrow encoder edit
    only if required.
  - Intent: GPU IDs/map/gather; proved miss pause/resume or exact deferred-state
    restoration; safe map publication and slot epochs throughout command buffers.
  - Verify: identical hit/miss outputs, forced misses at each layer/verify row,
    actual GPU-path mutation, no stale slots or state on resume, measured handshakes
    and end-to-end A/B improvement. Depends on T8c/T6c/T7b.
  - Commit: pending.

- [ ] **T8e — Evaluate exact predictive I/O and cache policies separately.**
  - Files: Qwen prefetch/cache modules, per-candidate evidence/notes.
  - Intent: try next-layer router lookahead and measured cache allocations; use
    predictions for transfers only and retain the measured winner or exact fallback.
  - Verify: wrong/late/unused predictions preserve target routing/output; compare
    rotating held-out prompts with interleaved measurements, capacity and I/O waste.
    Depends on T8d. Rejecting a candidate does not close R9.
  - Commit: pending per independently verified candidate.

## T9 — Reduce actual MTP verification cost

- [ ] **T9a — Qualify small-row MUL1 K2/K4 projection kernels.**
  - Files: `crates/kernels/src/linear.rs`, dedicated Metal source and focused tests.
  - Intent: shared weight/decode work across 2..4 rows for the real Qwen shapes;
    retain serial arithmetic and safe dispatch fallback.
  - Verify: active-arm mutation, independent codeword/late-K checks, each row's
    serial output bits, streaming working set, and whole-round A/B at both contexts.
    Depends on T7a; re-evaluate after T8d integration.
  - Commit: pending per kernel/dispatch step.

- [ ] **T9b — Qualify shared HC work across verification rows.**
  - Files: Qwen HC/MTP modules and focused HC Metal kernel.
  - Intent: lower repeated HC reads using a measured shared-row path while
    preserving each committed row's arithmetic.
  - Verify: serial state/logit identity at 1..4 rows, pending-stream boundaries,
    active-kernel mutation, real round cost and peak overlap. Depends on T6c/T7a.
  - Commit: pending.

- [ ] **T9c — Qualify bounded GDN accepted-prefix replay.**
  - Files: Qwen GDN/MTP modules and focused recurrence Metal kernel.
  - Intent: replace per-row full-state capture with saved-start-state plus exact
    accepted-prefix replay if it reduces measured cost or peak memory.
  - Verify: rejection at every prefix, f32 rounding at each recurrence, repeated
    reject/retry, reset/cancel, actual replay-branch mutation, round cost and peak
    overlap. Depends on T6c/T7a; retain the qualified snapshot fallback.
  - Commit: pending.

- [ ] **T9d — Choose MTP depth from complete time per committed token.**
  - Files: Qwen MTP cost/depth policy and metrics; evidence.
  - Intent: price real draft/verify/I/O/rollback/penalty costs, shallow depths for
    low-yield prose and bounded serial fallback; keep every mode observable.
  - Verify: deterministic policy fixtures, error/empty buckets, changing context,
    low/high acceptance, all settings, and interleaved live improvement with actual
    native MTP engaged. Depends on T8d/T9a-T9c/T7b.
  - Commit: pending.

## T10 — End-to-end qualification and handoff

- [ ] **T10a — Prove exactness and lifecycle/error sensitivity.**
  - Files: `tests/qwen38_*`, immutable evidence, notes.
  - Intent: serial/streamed/MTP comparisons including presence=1.5, all rollback
    and cold-store paths, EOS, repeated turns, cancel/reset and failed I/O.
  - Verify: real-kernel/route/penalty/rollback sabotages produce diagnosable
    failures; restore then run the complete relevant suite. Depends on T9d.
  - Commit: pending.

- [ ] **T10b — Prove whole-process <=18 GiB peak and record other metrics.**
  - Files: Rust memory-proof harness and `evidence/memory/`, notes.
  - Intent: OS footprint + unique backing/capacity ledger through load,
    cold/warm 1k/2k/8k/16k prefill, greedy/sampled sustained decode and cleanup;
    measure 16 GiB preferred configuration and TTFT/pp/s without a numeric floor.
  - Verify: /usr/bin/time -l footprint, actual Metal/mapping ownership, swap
    deltas, capacity peaks and no missing child/buffer allocations. All model
    runs use GPU queue and normal admission. Depends on T10a.
  - Commit: pending.

- [ ] **T10c — Pass the sustained 12-cell speed matrix.**
  - Files: Rust benchmark runner, `evidence/qualification/`, results and notes.
  - Intent: fixed Instruct/greedy settings and 512-token replies; at least three
    interleaved repetitions/cell, rotating prompts, two independent sessions;
    each cell median >=35 tokens/s, 40 target, complete token/round/cache records.
  - Verify: exact fixture/settings identities, no early-EOS substitution or fake
    hits, actual native MTP, all decode overhead included, footprint <=18 GiB
    and no swap growth. Preserve every failure/noisy result. Depends on T10b.
  - Commit: pending; failure creates further exact optimization tasks, not completion.

- [ ] **T10d — Prove Gemma compatibility and finalize the implementation handoff.**
  - Files: relevant existing regression tests, this spec/plan/ledger/notes,
    future `results.md` and working CLI commands.
  - Intent: preserve Gemma defaults/exact outputs/loading/GPU queue, report every
    acceptance cell and limitation, remove temporary harnesses/worktrees and record
    commits/source citations/failed approaches for the next owner.
  - Verify: relevant existing tests and agreed Gemma controls pass; D2/T1-T10c
    complete, R1-R12 demonstrated, no unverified throughput/coverage claim or
    dangling implementation artifact. Depends on T10c.
  - Commit: pending.

## Optional no-n-gram diagnostic

- This is not an acceptance task and cannot satisfy R3/R9/R10. After a runnable
  serial backend exists, determine from pinned semantics whether omitting the
  n-gram table has a defined behavior. If and only if an explicit diagnostic
  mode can be implemented without changing the normal path, compare one fixed
  prompt with the n-gram-on run and record semantic deviation, speed, memory,
  and errors. Do not add a silent zero-row or skip-PLE fallback. If no supported
  behavior exists, record “not runnable without n-gram table” and stop there.
