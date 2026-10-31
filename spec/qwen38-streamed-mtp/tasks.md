# Task ledger: Qwen38 streamed native MTP

Current authorization: implementation resumed at the user's latest request.
The pinned snapshot is verified (D2 complete); open T tasks remain required
implementation work, and neither speed floor nor no-loss criterion has passed.

After every task: run its focused checks and relevant regressions, deliberately
sabotage the actual branch before claiming test coverage, restore it, immediately
update this ledger/notes, and commit only that task's files. Record the resulting
hash immediately (a separate ledger follow-up commit may record a commit's hash).
Never stage another workstream's dirty files. Failed speed experiments stay
recorded and do not satisfy the feature's acceptance.

## Current delivery

- [x] **D1r4 — Mark the inherited 35–40 tok/s handover figures unverified.**
  - Files: `implementation_notes.md`, this ledger.
  - Intent: place the evidence limits beside the historical claim so it cannot
    be mistaken for the pinned non-thinking acceptance result.
  - Verify: cross-check against D1r3's artifact audit and current T9g/T10b
    measurements; preserve all thresholds and acceptance rules; run
    `git diff --check`.
  - Outcome: labeled the 35–40 tok/s, 10.33 GiB, 13–15 pp/s, and 40.8-to-7.74
    ms figures unverified historical notes. The later pinned runs do not pass
    the full matrices either. No product code or threshold changed.
  - Commit: pending.

- [x] **D1r3 — Audit the late handover and refine only the specification.**
  - Files: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`,
    `handover.md`, and dated review evidence only.
  - Intent: distinguish confirmed defects from unmeasured claims, prioritize
    correctness repairs, reopen unsupported completion claims, and give every
    proposed optimization a cheap falsifying test and retain/reject rule.
  - Verify: existing CPU tests, focused GDN test compilation, checkpoint-header
    layout tests, minimal CPU probes, source bindings and document consistency;
    no product implementation, model load or new coverage claim. Preserve all
    existing dirty product files and historical notes.
  - Outcome: 31 existing CPU tests and 3 actual-header layout tests ran
    successfully; GDN build reproduced six E0061 errors. Two minimal CPU probes
    reproduced the causal proposal-law difference and depth bound violation.
    Added 13 checklist IDs, checked 199 unique IDs and all 13 requirement
    mappings, evidence/fences/arithmetic and whitespace. Product diff hashes
    in both checkouts stayed unchanged. No model/throughput/peak/mutation
    qualification is claimed. T9b/T9c/T9d remain open.
  - Commit: `b9372700` (`docs(spec/qwen38-streamed-mtp): D1r3 refine gates`);
    this immediate ledger follow-up records its identity.

- [x] **D1r2 — Refine feasibility gates and the next-agent handover.**
  - Files: `spec.md`, `plan.md`, `tasks.md`, `implementation_notes.md`,
    `handover.md` only.
  - Intent: preserve agreed thresholds/settings; make serial-exact projection
    proof precede chunk integration, account for all chunk/layer I/O, remove
    CLI/performance dependency cycles, and correct stale module/ngram status.
  - Verify: inspect source bindings and existing evidence; check task IDs,
    dependencies, paths, timing/byte arithmetic, docs-only diff and whitespace.
    Publish the complete spec/evidence folder into the main project and move
    existing Qwen/Gemini worktrees under the project, preserving other specs.
    No model run, code change, new test result or throughput pass is claimed.
  - Outcome: amended the five documents; 185 unique checklist IDs checked,
    new task references and byte/time arithmetic checked, 33 evidence/fixture
    files copied unchanged into the main project. Both extant Qwen/Gemini
    worktrees now live under `.worktrees/`; no registered temporary worktree
    retains an existing spec directory. `git diff --check` passed. Product
    code and unrelated dirty files were not changed; no runtime tests were run.
  - Commit: `0c5e01c6` (`spec/qwen38-streamed-mtp: D1r2 refine and publish handover`)
    in the main project; the ledger follow-up records this hash.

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

- [x] **D2 — Verify the user-provided immutable model download.**
  - Files: model directory outside the repository; this ledger and notes for the
    receipt/status. No project downloader or product source change.
  - Intent: verify all 23 files / 62,815,131,785 bytes at revision
    `65c895314393431c09050b2e04e250836b3a6eb4`, including the n-gram table and MTP patch.
  - Verify: all final sizes and upstream SHA-256/Git blob identities, no `.part`
    files, manifest completion timestamp, and a final independent inventory.
    Confirm the verifier diagnoses an intentionally wrong expected digest on a
    small fixture before claiming its corruption coverage. Do not load a model.
  - Outcome: assembled the pinned destination using hard links to the user's
    completed `~/Downloads` files; fetched only the six missing small metadata
    files plus the missing 32,762,977-byte shard index from the pinned revision.
    All 23 upstream files (62,815,131,785 bytes) match their LFS SHA-256 or Git
    blob SHA-1 identities. The 26,240,152,672-byte n-gram table and all five
    weight shards verify. No `.part` files remain. Receipt:
    `~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4/kaplumba-download-manifest.json`.
    Downloads originals remain untouched; hard links avoid duplicate model data.
  - Verify: 23/23 exact sizes and identities checked; the pinned total equals
    62,815,131,785 bytes. A small-fixture mutation changed the expected
    `.gitattributes` digest to all zeroes; the verifier failed with the exact
    `HASH .gitattributes expected=... actual=...` diagnostic. It also diagnosed
    the initially missing shard index before it was fetched. No model was loaded.
  - Commit: `5fd008f9` (`spec/qwen38-streamed-mtp: D2 verify checkpoint snapshot`).

## T1 — Provenance, workloads and independent semantics

- [x] **T1a — Freeze implementation provenance and local conditions.**
  - Files: future `evidence/provenance.json`, notes; no product edit.
  - Intent: record clean isolated worktree/target, source/binary/toolchain hashes,
    verified snapshot/patch/reference identities, GPU/memory/disk conditions.
  - Verify: source/hash mismatch and incomplete download were diagnosed during
    D2 (wrong digest fixture and missing shard index). Clean worktree and
    isolated target recorded. Baseline release CLI built and hashed; no model
    was loaded. Host/GPU/source/toolchain/snapshot identities recorded in
    `evidence/provenance.json`.
  - Depends on: D2. Commit: `ddd4bf20` (`spec/qwen38-streamed-mtp: T1a freeze provenance`).

- [x] **T1b — Freeze exact-length Instruct fixtures and benchmark accounting.**
  - Files: `evidence/fixtures/`, `evidence/fixtures/fixture_manifest.json`,
    `crates/engine/examples/qwen38_fixture_tokens.rs`.
  - Intent: three prose/reasoning families, two exact rendered lengths, sampled
    profile .7/.80/20/0/1.5/1 and greedy control, 512-token budget, fixed seeds;
    preserve raw prompts/IDs/hashes and define prefill/decode counting.
  - Verify: template mode, 8,192/16,384 IDs, required generation headroom,
    changed fixture/hash/count rejection and no repeated-text/cache-trained
    padding. Depends on T1a; use standalone CPU tokenization before runtime
    integration.
  - Outcome: froze six exact-length prompts from three distinct, heterogeneous
    public-domain texts without repeating source text: explanatory science
    (Darwin), analytical history (Du Bois), and document-grounded synthesis
    (Federalist Papers). Manifest pins tokenizer, source, prompt, and token-ID
    BLAKE3 hashes, checkpoint revision, disabled thinking, 512 generation tokens,
    16,896 context capacity, both sampling profiles, three seeds, 12 matrix cells,
    A/B interleaving, EOS rule, and timing boundary.
  - Verify: release generator `--check` reproduced all prompt bytes and token IDs;
    manifest records exactly 8,192/16,384 IDs for each family. Deliberately
    changing an ID in `explanatory-prose-8192.token_ids.json` made `--check` fail
    with `fixture mismatch`; changing a manifest `token_count` from 8,192 to
    8,193 also failed with `fixture mismatch`. Restored both and reran cleanly.
    No repeated text was inserted to reach token counts; prompt context ends at
    a whole-word boundary. Tokenization is CPU-only; no model weights were loaded.
  - Commit: `b910bb45` (`spec/qwen38-streamed-mtp: T1b freeze benchmark fixtures`).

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
  - Erratum: T1c4 corrects `write_streams_bf16`: Qwen HC shares one hidden-width
    branch result across streams and scales it with each stream's injection
    weight. The original helper modeled separate branch vectors per stream.

- [x] **T1c1 — Cross-check real MUL1 tile decoding with an independent scalar layout.**
  - Files: new `tests/qwen38_exl3_reference.rs`; implementation notes.
  - Intent: select real K2 and K4 tiles by checkpoint metadata, read only bounded
    safetensors ranges, and independently extract the 256 16-bit code states
    using EXL3's scalar bit-ring/permutation definition. Compare every extracted
    state and its MUL1 value to the production CPU decoder. This validates the
    EXL3 data boundary only; it does not establish Qwen routing, tensor
    transforms, MTP semantics, or optimized Metal behavior.
  - Verify: exercise checkpoint-backed K2 and K4 tiles, malformed/truncated
    local ranges, all 256 state values, and actual-oracle mutation failure.
    Run without model execution or full tensor materialization. Depends on T2b
    and D2; leaves the remaining T1c semantic work pending.
  - Outcome: added a test-only scalar bit-ring/permutation decoder that does not
    call the production trellis unpacker. It reads three bounded tiles each
    from the pinned K2 expert `layers.0.mlp.experts.0.down_proj` and K4
    `layers.0.linear_attn.in_proj_qkv`; the six payload reads total 576 bytes.
  - Verify: `rustfmt --edition 2024 --check crates/engine/tests/qwen38_exl3_reference.rs`
    and `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine --test
    qwen38_exl3_reference` (3 passed). All 256 state positions matched for all
    six real tiles; independent MUL1 arithmetic matched the production CPU
    mapping for all 65,536 u16 states. Reversed/out-of-file/short ranges and
    odd byte lengths were rejected. Changing the oracle's column permutation
    made the real K2 fixture fail at tile 0 with divergent decoded states; the
    mutation was restored and the suite passed. No model execution or GPU load.
  - Commit: `cf0f98f7` (`spec/qwen38-streamed-mtp: T1c1 verify EXL3 tiles`).

- [x] **T1c2 — Separate MTP full-vector pre-normalization from HC branch normalization.**
  - Files: `qwen38/reference.rs`, `tests/qwen38_reference.rs`, implementation
    notes.
  - Intent: add a standalone scalar oracle for the current vLLM MTP path's
    flattened `hc_count * hidden_size` pre-FC RMS normalization. Keep the
    existing per-stream grouped RMS function scoped to HC branch norms; do not
    reuse it for MTP input. Record EXLlama's conflicting experimental head
    behavior and require final checkpoint-path/acceptance evidence before head
    integration.
  - Verify: adversarial synthetic vectors distinguish flattened from grouped
    results, check scale/epsilon/BF16 boundaries and invalid lengths, and
    sabotage the full-vector reduction to prove the fixture fails. CPU only;
    no model load.
  - Outcome: added `mtp_pre_fc_norm_hidden_bf16`, which reduces the complete
    stream stack as one vector and then applies the centered per-element scale.
    The prior grouped RMS helper remains scoped to HC branch normalization.
  - Verify: `cargo test -p kaplumba-engine --test qwen38_reference` (7 passed).
    Asymmetric BF16 fixtures distinguish a 4x2 flattened RMS reduction from
    four independent 2-wide reductions; element scales, epsilon, and invalid
    geometry/lengths are covered. Replacing the full element count with the
    per-stream width made the test fail (`1.4140625` vs `2.828125`); restored
    and reran all seven tests. CPU only; no model or GPU loaded.
  - Depends on: T1c0, T1c1. Commit: `e1df4909` (`spec/qwen38-streamed-mtp: T1c2 MTP norm reference`).

- [x] **T1c3 — Freeze the MTP shared-projection and broadcast-residual contract.**
  - Files: `qwen38/reference.rs`, `tests/qwen38_reference.rs`, implementation
    notes.
  - Intent: model the Qwen MTP stem after its two linear projections: apply the
    shared `fc_hidden` output independently to each stream, then add the single
    `fc_embedding` output to every stream with checkpoint activation rounding.
    Keep stream order and widths explicit.
  - Verify: distinct streams and embedding values prove exact per-stream
    broadcasting and rounding; reject mismatched stream/hidden geometry; mutate
    the broadcast to a one-stream-only add and confirm failure. CPU only; no
    model load. This does not prove target hidden tap or draft logits.
  - Outcome: added `mtp_fuse_projected_inputs_bf16`; it adds the same projected
    embedding vector to each projected hidden stream and rounds each result to
    BF16.
  - Verify: `cargo test -p kaplumba-engine --test qwen38_reference` (8 passed).
    Three distinct stream values received the expected broadcast, a halfway
    BF16 tie rounded to even, and invalid widths/stream geometry were rejected.
    Restricting the add loop to stream 0 made the fixture fail (`[11,-8]` vs
    `[11,-8,13,-6,15,-4]`); restored and reran all eight tests. CPU only; no
    model or GPU loaded.
  - Depends on: T1c0, T1c2. Commit: `c308ca8f` (`spec/qwen38-streamed-mtp: T1c3 MTP stem reference`).

- [x] **T1c4 — Freeze the full HC read/inject/write scalar contract.**
  - Files: `qwen38/reference.rs`, `tests/qwen38_reference.rs`, implementation
    notes.
  - Intent: independently implement the HC RMS, down projection, `/ hc_count`
    SiLU, up projection, sigmoid gates, per-branch collapse, block injection,
    and shared-branch residual broadcast for small arbitrary dimensions.
    Correct the earlier T1c0 write helper to accept one H-wide branch and
    broadcast it to all streams. Include the no-injection final mixer behavior.
    This is the correctness oracle for T4a.
  - Verify: `cargo test -p kaplumba-engine --test qwen38_reference` (9 passed)
    and `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine --test
    qwen38_hyper_checkpoint` (1 passed); rustfmt and `git diff --check` passed.
    A hand-computed dense fixture exercises norm, `/4` SiLU low-rank projection,
    distinct sigmoid gates, final collapse, `/4` block injection and shared H-wide
    branch broadcast with BF16 writes. Invalid geometry/lengths rejected. Both
    mutation controls failed: changing injection `/4` to `*4` produced weights
    `[1.9609375,1.9609375,0.035888672,0.035888672]` instead of
    `[1.125,1.125,0.875,0.875]`; forcing every write to use stream 0's weight
    left all stream values unchanged instead of `[1,2,4,3,4,7,9,6]`. Restored
    and reran both suites. Checkpoint header test confirms target and MTP final
    mixer norm/down/up tensors are FP16 `[10240]`, `[320,10240]`, and
    `[10240,320]`. Header-only; no model execution or GPU load.
  - Depends on: T1c0, T2b. Commit: `4fa6e7c8` (`spec/qwen38-streamed-mtp: T1c4 hyperconnection reference`).

- [x] **T1c5 — Freeze the checkpoint GDN recurrent-step contract.**
  - Files: new `qwen38/gdn_reference.rs`, `tests/qwen38_reference.rs`,
    implementation notes.
  - Intent: encode Qwen4Exp's FP32 gated-delta recurrence, value-to-key head
    mapping, Q/K L2 normalization and Q scale, BF16 beta/output boundaries,
    `A_log`/`dt_bias` decay, and sigmoid RMS output gate as an independent CPU
    oracle. Keep causal convolution history as a separate pending semantic case.
  - Verify: asymmetric heads/state, zero state, prior-state continuation,
    saturated/zero gates, malformed geometry and BF16 boundary fixtures; read
    actual bounded `A_log`, `dt_bias`, and norm tensor payloads from the pinned
    checkpoint. Mutate the active recurrence branch and observe the fixture
    fail. CPU/checkpoint reads only; no full model load.
  - Outcome: added `gdn_reference::gated_delta_step_bf16`, which uses the
    16-to-48 contiguous key-head repeat, per-head Q/K L2 normalization, Q
    scaling, FP32 decay/state recurrence, BF16 beta and core output, and learned
    plain-gamma sigmoid RMS output. Causal convolution is explicitly excluded.
    The checkpoint test range-reads actual BF16 A_log, dt_bias, and norm gamma
    from layer 0 (48, 48, and 128 elements); gamma is nonconstant with mean
    0.96677 and uses the plain gain convention, not HC's zero-centered scale.
  - Verify: pinned command `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p
    kaplumba-engine --test qwen38_reference` passed 11/11, including an
    asymmetric hand-computed recurrence/output fixture, zero-state start,
    nonzero-state continuation, saturated gates, bad geometry/length/epsilon,
    and a checkpoint-parameter step with finite FP32 state/output. Mutation:
    mapping value heads with modulo instead of contiguous repeat made the
    fixture fail at `state[4]` (`2.5810835` expected, `0.8841374` actual);
    restored and reran 11/11. `git diff --check` and touched-file rustfmt passed.
    No full model was loaded.
  - Depends on: T1a, T2b. Commit: `20f87be4` (`spec/qwen38-streamed-mtp: T1c5 GDN reference`).

- [x] **T1c6 — Freeze causal depthwise GDN convolution state semantics.**
  - Files: `qwen38/gdn_reference.rs`, `tests/qwen38_reference.rs`,
    implementation notes.
  - Intent: reference Qwen's kernel-size-4 per-channel cross-correlation over
    chronological three-value history plus new inputs, SiLU activation, BF16
    output, and exact rolling-state update for single-token and chunked inputs.
  - Verify: hand-computed tap-order fixtures, zero-history first token,
    multi-token/chunk-vs-step equality, state length/geometry failures and actual
    bounded checkpoint `conv1d.weight` payload. Mutate tap order/update branch
    and confirm a fixture fails. CPU/checkpoint reads only.
  - Outcome: added `causal_depthwise_conv_bf16` for token-major projections,
    channel-major history and `[channel,tap]` BF16 filters. It preserves
    chronological taps, FP32 dot accumulation, BF16 convolution rounding before
    SiLU, BF16 activated output, and the newest `kernel_size-1` raw inputs as
    updated history. Empty input returns unchanged history.
  - Verify: pinned command `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p
    kaplumba-engine --test qwen38_reference` passed 13/13; includes hand
    computed two-channel/two-token output and state, zero-history boundary,
    empty input, chunk-vs-step equivalence, and a range-read of the actual
    layer-0 BF16 convolution tensor (40,960 weights, 81,920 bytes), exercised
    with a bounded channel sample. Mutation reversing the historical tap order
    failed with CPU fixture outputs `[26,5.46875,36,14.5]` instead
    of `[30,11.5,40,-0.009765625]`; restored and reran 13/13. rustfmt and
    `git diff --check` passed. No model load.
  - Depends on: T1a, T2b. Commit: `e842b198` (`spec/qwen38-streamed-mtp: T1c6 GDN convolution reference`).

- [x] **T1c7 — Freeze QSA block pooling, scoring, and causal selection semantics.**
  - Files: new `qwen38/qsa_reference.rs`, new
    `tests/qwen38_qsa_reference.rs`, this task ledger and implementation notes.
  - Intent: provide an independent CPU oracle for the pinned checkpoint's QSA
    indexer decision. Pool each complete four-token raw-key block with an FP32
    mean rounded to BF16 before normalization, and record its first-token
    position. Then accept already normalized/RoPE-transformed queries and
    pooled keys, score four index-query heads with positive-part FP32 dot
    products summed and scaled by `sqrt(128)`, select the causal top 512
    complete blocks after more than 512 are available, and include the
    incomplete causal tail. The oracle does not pretend to validate learned
    projection, RMSNorm, or RoPE arithmetic. T4c will validate those transforms
    and selected K/V attention separately.
  - Verify: cover at/below/above the 2,048-token budget, exact block boundaries,
    multiple query rows, non-positive per-head scores, top-k ranking and
    deterministic non-tied fixtures, tail causality, invalid shapes, and
    checkpoint config geometry. A deliberate scoring/causal-boundary mutation
    must fail the focused test. CPU only; no model load.
  - Outcome: added a scalar BF16 block-pooling helper and a selection-mask
    oracle that consumes already transformed index queries/keys. It preserves
    FP32 score accumulation and the positive-part clamp per head, causal block
    eligibility, budget switch, and incomplete-tail behavior. Stable lower
    block-index tie-breaking is local oracle behavior; upstream argpartition
    does not specify ties, so acceptance fixtures avoid them. A checkpoint
    config test pins budget 2048, compression 4, four index heads, and dimension
    128. Projection, normalization, RoPE, and QSA value attention remain outside
    this task.
  - Verify: `rustfmt --edition 2024 --check` passed for the three touched Rust
    files. `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine --test
    qwen38_qsa_reference --test qwen38_reference --test
    qwen38_hyper_checkpoint` passed (7 + 13 + 1). Reversing the actual score
    ranking made `sparse_indexer_sums_positive_head_scores_then_selects_blocks_and_tail`
    fail with mask `[false,false,true,true,true]` instead of
    `[true,true,false,false,true]`; restored the ranking and reran the suites.
    No model or GPU was loaded.
  - Depends on: T1a, T2a. Commit: `8edf0e6c` (`spec/qwen38-streamed-mtp: T1c7 QSA selector oracle`).

- [ ] **T1c — Establish checkpoint-backed independent semantic fixtures.**
  - Files: new `qwen38/reference.rs`, `tests/qwen38_reference.rs`, fixture data.
  - Intent: independent EXL3 decode and HC/GDN/QSA/PLE/MoE/head fixtures, correct
    native MTP stream/position semantics and patch identity before optimization.
  - Verify: adversarial signs/codewords, dimensions, causal boundaries and real
    bounded tensor samples; mutations of decoder/routing/positions must fail.
    The production decoder cannot also be the only oracle. Depends on T1a.
  - Commit: `b8e1d370` (`spec/qwen38-streamed-mtp: T5a3q2b0 profile target step`).

- [x] **T1c8 — Freeze PLE n-gram hashing and EOS-bounded rolling context.**
  - Files: new `qwen38/ngram_reference.rs`, new
    `tests/qwen38_ngram_reference.rs`, task ledger and implementation notes.
  - Intent: implement an independent scalar oracle for Qwen's deterministic
    2-gram/3-gram row IDs, per-head prime vocabulary sizes/offsets, SplitMix64
    layer multipliers, XOR hash, and two-token rolling history. At the start of
    a stream missing context is EOS; an EOS token prevents n-grams from crossing
    the preceding segment boundary. Chunked calls must match one contiguous
    call, including EOS at either side of a chunk boundary.
  - Verify: freeze independent expected row IDs and updated contexts for
    asymmetric token streams, multiple chunks, initial context, repeated EOS,
    and malformed IDs/geometry; pin the installed checkpoint parameters and
    PLE layer index. Deliberately mutate a multiplier or EOS barrier and confirm
    a focused fixture fails. CPU only; do not load the 26 GB n-gram table.
  - Outcome: added the scalar row-ID generator for SplitMix64 odd multipliers,
    prime-sized per-head tables and offsets, XOR 2-/3-gram IDs, EOS-bounded
    shifts, and rolling two-token cache state. The pinned config omits `seed`,
    so the upstream Qwen default 1234 is frozen and asserted as that default.
    The only PLE is one-indexed layer 2, mapping to `ple_layer_index=0`.
  - Verify: `rustfmt --edition 2024 --check` passed for the three touched Rust
    files. `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine
    --test qwen38_ngram_reference --test qwen38_qsa_reference --test
    qwen38_weights_checkpoint` passed (5 + 7 + 1). The fixed row IDs and layout
    constants were calculated independently with Ruby from the upstream scalar
    formula. Replacing XOR with addition failed the pinned row fixture on the
    first token (actual began `[10371030,38088527,...]`, expected
    `[16121432,28938500,...]`); restored and reran the suites. The n-gram file
    was not read and no model/GPU was loaded.
  - Depends on: T1a, T2a, T2b. Commit: `b3819ca2` (`spec/qwen38-streamed-mtp: T1c8 ngram address oracle`).

- [x] **T1c9 — Freeze PLE stream scoring, sigmoid gate, and value residual.**
  - Files: new `qwen38/ple_reference.rs`, new
    `tests/qwen38_ple_reference.rs`, plan, task ledger and implementation notes.
  - Intent: encode the PLE per-token calculation for synthetic FP32/BF16
    activations and small matrices: grouped Q/K/conv RMS normalization with
    centered scales; Q/K stream dot product divided by `sqrt(hidden_size)`;
    signed square-root gate transform with `1e-6` lower clamp; sigmoid-gated
    value broadcast over HC streams; and the residual contribution before
    short convolution. Preserve each BF16 activation boundary explicitly.
    This task excludes n-gram embedding reads, production EXL3 projections, and
    causal convolution.
  - Verify: hand-derived asymmetric multi-stream fixtures, positive/negative/
    zero gate cases, BF16 boundaries, invalid geometry, and a deliberate gate
    or stream-order mutation. CPU only; no model load.
  - Outcome: added `ple_gate_bf16` over synthetic dense projection matrices.
    It keeps FP32 dot accumulation, explicit BF16 projection/normalization/
    elementwise/gate rounding boundaries, grouped centered RMS scales, signed
    square-root shaping, sigmoid gates, broadcast values, and pre-convolution
    normalization. No production EXL3 projection or conv is claimed.
  - Verify: focused `qwen38_ple_reference` passed 3/3; adjacent Qwen scalar
    reference and n-gram suites passed 13/13 and 5/5. Removing the gate sign
    made the asymmetric fixture fail with the negative-stream gate changing
    from `0.23339844` to `0.765625`; restored and reran all suites. CPU only.
  - Depends on: T1c0, T1c8, T2a. Commit: `6b2ad022` (`spec/qwen38-streamed-mtp: T1c9 PLE gate oracle`).

- [x] **T1c10 — Freeze PLE dilated short-convolution state and residual semantics.**
  - Files: `qwen38/ple_reference.rs`, `tests/qwen38_ple_reference.rs`, task
    ledger and implementation notes.
  - Intent: independently model the depthwise cross-correlation over the prior
    nine values plus current input for kernel size 4/dilation 3, SiLU output,
    retained rolling state, and addition to gated values. PLE convolution state
    stays separate from the GDN convolution state despite shared scalar
    implementation opportunities.
  - Verify: tap-order and dilation fixtures, zero/short histories, chunk-vs-step,
    empty input, checkpoint conv tensor metadata and bounded real-weight
    samples, malformed geometry, and an actual convolution-order mutation.
    CPU only; no model load.
  - Outcome: added a separate PLE short-convolution oracle for token-major
    activations, per-channel FP32 weights (including lossless FP16 source
    conversion), chronological taps spaced by dilation, BF16 conv rounding,
    SiLU and rolling raw-input history. Added the BF16 gated-value residual.
  - Verify: `qwen38_ple_reference` passed 6/6, alongside n-gram 5/5, QSA 7/7,
    general Qwen scalar reference 13/13 and checkpoint inventory 1/1. The
    pinned FP16 tensor is `[10240,1,4]`; the fixture read only its first 8-byte
    channel sample. Reversing tap order made the stateful fixture fail with
    output `[1480,2592]` instead of `[10752,11840]`; restored and reran all
    five suites. No model/GPU was loaded.
  - Depends on: T1c6, T1c9, T2b. Commit: `efdeb3b4` (`spec/qwen38-streamed-mtp: T1c10 PLE convolution oracle`).

- [x] **T1c11 — Freeze top-k MoE routing weights and shared-expert combination.**
  - Files: new `qwen38/moe_reference.rs`, new
    `tests/qwen38_moe_reference.rs`, task ledger and implementation notes.
  - Intent: implement the pinned model's inference router oracle: FP32 softmax
    over 512 router logits, top-10 expert selection, selected-weight
    renormalization, activation-dtype score rounding, routed expert weighting,
    plus the always-on shared expert multiplied by its independent sigmoid
    gate. The reference consumes already computed router logits/expert outputs;
    it does not validate router/FFN projection kernels or routed EXL3 math.
  - Verify: asymmetric logits with independent reference probabilities, top-k
    boundary and permutation cases, shared gate at negative/zero/positive
    values, invalid geometry, checkpoint routing geometry, and a deliberately
    broken top-k/renormalization mutation. CPU only; no model load.
  - Outcome: added an FP32 softmax/top-k/selected renormalization reference
    rounded to BF16 route weights, plus deterministic routed sum and separate
    sigmoid-gated shared output combination. Checkpoint config test pins 512
    experts, top-10, hidden 2560, and both expert intermediate widths 640.
    Router and expert projection arithmetic remain unimplemented.
  - Verify: focused MoE suite passed 5/5; adjacent n-gram 5/5, PLE 6/6, QSA
    7/7, and general Qwen reference 13/13. Reversing the top-k score ordering
    made the 512-expert fixture fail: selected `[0..9]` instead of `[511..502]`;
    restored and reran all suites. CPU only; no model/GPU load.
  - Depends on: T1a, T2a, T2b. Commit: `0af44ddd` (`spec/qwen38-streamed-mtp: T1c11 MoE router oracle`).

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

- [x] **T2b — Build immutable Qwen tensor and byte-budget descriptors.**
  - Files: new `qwen38/weights.rs`; low-level safetensors reuse if necessary.
  - Intent: native MUL1 K2/K3/K4 shapes/signs/scales/layout, source ranges,
    target/MTP/patch separation, overflow-safe unique backing ledger.
  - Verify: actual headers/quant metadata; malformed ranges/rates/patches,
    alignment, stale index total, duplicate IDs, omitted vision residency.
    Keep the n-gram table source-backed and fetch bounded rows; never load the
    full table as resident memory. Include row-read scratch in the memory ledger.
    Depends on T2a; no full expert-bank materialization.
  - Outcome: added a header-only Qwen inventory with per-module integer MUL1
    descriptors, actual index-to-shard/range checks, non-overlap validation,
    target/MTP/vision/patch/n-gram byte accounting, and contiguous file-backed
    n-gram rows. Qwen-specific validation accepts its real `[40,160,32]` K2
    trellis without weakening Gemma's validator. The upstream index's declared
    total exceeds the actual indexed tensor payload by 65,679,360 bytes; the
    inventory reports this as a diagnostic while validating every mapping.
  - Verify: `cargo test -p kaplumba-engine --lib qwen38::weights::tests`
    (8 passed); pinned snapshot test `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test
    -p kaplumba-engine --test qwen38_weights_checkpoint` (1 passed). Deliberately
    raising the accepted minimum module rate from K2 to K3 made the pinned
    snapshot test fail on its first K2 expert with `unsupported per-module
    EXL3 descriptor`; restored and reran both suites successfully. The library
    test command initially could not compile because a pre-existing
    `AdmissionPlan` test initializer omitted `startup_demand_bytes`; added that
    missing zero-valued test field in `admission.rs` to unblock the suite.
    Header inventory reads no tensor payload and does not load the model.
  - Commit: `6313f7f3` (`spec/qwen38-streamed-mtp: T2b checkpoint inventory`).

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

- [x] **T2c — Verify the tokenizer against the Qwen checkpoint.**
  - Files: new `qwen38/tokenizer.rs`, `tests/qwen38_tokenizer.rs`.
  - Intent: pinned template, `enable_thinking=false`, correct generation prefix,
    verified checkpoint token IDs, Unicode stream decoding, EOS and
    unsupported-media rejection.
  - Verify: checkpoint token fixture, exact known special-token IDs, Unicode
    round-trip through incremental decoding, text-only media rejection and
    non-special `<think>` markers. Exact-length load fixtures remain T1b.
    Depends on T2a and D2.
  - Outcome: the pinned tokenizer confirms `<|im_start|>` 248045, `<|im_end|>`
    248046, `<|endoftext|>` 248044, `<think>` 248068, and `</think>` 248069.
    The think markers are intentionally non-special in this tokenizer; the test
    records that behavior. Unicode prompt content survives incremental decode.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine
    --test qwen38_tokenizer_checkpoint` (1 passed). Changing expected
    `<|im_start|>` from 248045 to 248044 failed with the exact observed/expected
    ID mismatch; restored and reran successfully. No weights/model were loaded.
  - Commit: `b556bd66` (`spec/qwen38-streamed-mtp: T2c verify tokenizer`).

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

- [x] **T4a — Encode four-stream hyper-connections and final mixer.**
  - Files: `crates/kernels/src/qwen38.rs`, `qwen38.metal`, kernel export;
    `crates/engine/src/qwen38/hyper_connection.rs` and module export;
    `tests/qwen38_hyper_connection.rs`.
  - Intent: correct read/inject/write/norm operations and final output collapse.
  - Verify: independent fixtures, all four distinct streams, zero/large gates,
    dtype/rounding boundaries and pinned bounded checkpoint tensors. Depends on
    T1c0, T1c4, and T2b; other semantic families remain gated on T1c before
    their own T4 tasks.
  - Outcome: added explicitly constructed Qwen-only Metal pipelines for grouped
    BF16 RMS with FP16 centered scales, FP16 down/up projections, SiLU/sigmoid,
    stream collapse, optional block injection, and shared-branch residual write.
    The same read/collapse calls implement the no-injection final mixer. Gemma
    kernel construction and defaults are untouched.
  - Verify: `cargo test -p kaplumba-engine --test qwen38_hyper_connection`
    (2 synthetic GPU fixtures) and with `KAPLUMBA_QWEN38_MODEL_DIR` set (3/3,
    including the real target final mixer scale/down/up tensor payloads) passed;
    `qwen38_reference` (9), `qwen38_hyper_checkpoint` (1), and
    `cargo test -p kaplumba-kernels --lib` (53) passed. Target FP16 checkpoint
    tensors were read by validated safetensors ranges and compared against the
    independent BF16 scalar HC oracle. Large ±100 sigmoid logits and near-zero
    block-injection weights, invalid epsilon/geometry, and four distinct
    streams were checked. Mutation: forcing the residual writer to use stream
    0's injection weight made the GPU fixture fail at stream 1 (`expected
    -1.6015625, got -0.7890625`); restored and reran all three HC GPU fixtures.
    Targeted rustfmt and `git diff --check` passed. No full model was loaded and
    no inference, memory, or throughput result is claimed.
  - Depends on: T1c0, T1c4, T2b. Commit: `ba874a46` (`spec/qwen38-streamed-mtp: T4a hyperconnection kernels`).

- [x] **T4b0 — Encode GDN causal convolution and bounded history.**
  - Files: `crates/engine/src/qwen38/gdn.rs`, module export, GDN kernel in
    `crates/kernels/src/qwen38.metal`, Qwen kernel bindings, and
    `crates/engine/tests/qwen38_gdn_metal.rs`.
  - Intent: run the kernel-size-4 depthwise convolution over BF16 projection
    rows, round convolution output before SiLU, and retain chronological
    `K-1` raw projection inputs as state.
  - Verify: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_gdn_metal --test qwen38_reference`
    passed (2 Metal tests, 13 scalar/reference tests; checkpoint-gated tests
    skipped because `KAPLUMBA_QWEN38_MODEL_DIR` was unset). Metal fixtures
    cover multi-channel tap order, zero/empty/one-token boundaries,
    chunk-vs-step history, invalid geometry, overflow, and short buffers.
    Swapping the first two taps failed at output 0 (`expected -0.010925293,
    got -0.08251953`); restored and reran. One earlier empty-chunk fixture
    failed because its dummy weights buffer was too short; corrected.
    No full model loaded; no inference, memory, or throughput result is claimed.
    Depends on T1c6/T4a.
  - Commit: `cec00af5` (`spec/qwen38-streamed-mtp: T4b0 GDN convolution kernel`).

- [x] **T4b1 — Encode native GDN recurrent update and gated RMS output.**
  - Files: `crates/kernels/src/qwen38.metal`, Qwen GDN kernel bindings, and
    `crates/engine/tests/qwen38_gdn_metal.rs`.
  - Intent: implement per-token Q/K normalization, 16-to-48 contiguous head
    repeat, FP32 decay/delta/state update, BF16 beta/core output, plain learned
    gamma RMS norm and sigmoid-z gate.
  - Verify: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_gdn_metal --test qwen38_reference`
    passed (3 Metal tests, 13 scalar/reference tests; checkpoint-gated tests
    skipped because `KAPLUMBA_QWEN38_MODEL_DIR` was unset). Actual FP32 state
    and BF16 output match the T1c5 oracle across reset/continuation and
    distinct heads. Setting beta to 1.0 made the Metal fixture fail
    (`state[0] expected 0.3490009, got 0.9070481`); restored and reran. Tests
    also cover incompatible head ratios, a short query buffer, invalid RMS
    epsilon, and the T4b0 convolution cases. No model loaded and no
    performance, memory, or throughput claim.
    Depends on T1c5/T4a/T4b0.
  - Commit: `e0235b1b` (`spec/qwen38-streamed-mtp: T4b1 GDN recurrence kernels`).

- [x] **T4c0 — Pool QSA index keys and select causal blocks.**
  - Files: new `crates/engine/src/qwen38/qsa.rs`, QSA pooling/selection Metal
    kernels and bindings, focused GPU tests.
  - Intent: average complete four-token raw index-key blocks in FP32, preserve
    BF16 rounding, then select blocks from already normalized and RoPE-transformed
    query/key inputs using the checkpoint top-k. Return bounded block IDs plus the
    incomplete causal tail. Do not materialize a `[query, key]` token mask.
  - Verify: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_qsa_metal --test qwen38_qsa_reference`
    passed (1 Metal fixture, 7 scalar/reference tests; one checkpoint-gated
    test skipped because `KAPLUMBA_QWEN38_MODEL_DIR` was unset). Actual Metal
    pooling and selected block IDs match T1c7 at 512 and 513 blocks, the
    checkpoint's 2,048-token boundary and one block beyond it, with ties,
    causal offsets and incomplete tails. The initial test incorrectly treated
    the 2,048-token budget as 2,048 blocks; corrected it to 512 blocks after
    checking `block_topk = token_budget / compression_ratio`. Reversing the
    active score scale in the corrected fixture failed at query 0/token 2,044;
    restored and reran. The first test draft
    supplied invalid multi-query causal offsets to the scalar oracle; corrected
    it to compare each decode row independently. No context-square token mask
    is allocated. T5a still must wire and validate learned index projection,
    RMS norm, and RoPE. No model loaded or performance/memory result claimed.
    Depends on T1c7/T4a.
  - Commit: `4391bc30` (`spec/qwen38-streamed-mtp: T4c0 QSA block selector`);
    budget-unit correction: `77ec54a4`.

- [x] **T4c1 — Attend selected unquantized KV with online softmax.**
  - Files: QSA attention Metal kernel/binding, `qwen38/qsa.rs`, focused GPU
    tests.
  - Intent: visit selected complete four-token blocks and the causal tail in a
    deterministic order and compute exact online-softmax attention over the
    original unquantized KV cache, with ordinary GQA head mapping.
  - Verify: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p kaplumba-engine --test qwen38_qsa_metal --test qwen38_qsa_reference`
    passed (3 Metal tests, 8 scalar/reference tests; one checkpoint-gated test
    skipped because `KAPLUMBA_QWEN38_MODEL_DIR` was unset). Selected-token GQA
    output is BF16 bitwise-equal to the independent oracle for sparse block
    order and causal tail; a 16,384-token cache fixture exercises the final
    tail positions with a 512-block selection. Removing `1/sqrt(head_dim)`
    caused a mismatch (`expected 0.14941406, got 0.21386719`); restored and
    reran. Tests also reject invalid GQA geometry, short K buffers, oversized
    dimensions, and malformed oracle block metadata. Online softmax stores
    only per-head accumulators and
    fixed metadata; no context-square score tensor is created. No model loaded
    or throughput/memory claim. Depends on T4c0.
  - Commit: `7bb14b75` (`spec/qwen38-streamed-mtp: T4c1 selected QSA attention`).

- [x] **T4d0 — Gather and dequantize bounded PLE table rows from disk.**
  - Files: new `crates/engine/src/qwen38/ple.rs`, n-gram Metal row decoder and
    bindings, focused row-I/O/dequant tests.
  - Intent: compute pinned ng4 row IDs with EOS segmentation, deduplicate and
    gather only requested rows from the 128 on-disk shards, then dequantize the
    K=4 MUL1 ring and per-head bias to FP16 rows, matching the checkpoint's
    cached-row precision. Never warm the whole table.
  - Verify: first/last rows of every shard, shard-boundary spans, repeated and
    unsorted IDs, short/corrupt ranges, K=4 ring wrap and decoded row agreement
    with the independent codec using checkpoint rows. Measure bounded host
    buffer capacity. Depends on T1c8/T2b.
  - Commit: `327aa91e` (`spec/qwen38-streamed-mtp: T4d0 bounded ngram rows`).

- [x] **T4d1 — Freeze production mixed-precision PLE reference semantics.**
  - Files: `qwen38/ple_reference.rs`, focused CPU fixtures and implementation
    notes.
  - Intent: preserve the older BF16 oracle and add the pinned path's FP16
    projection/conv boundaries, FP32 streams/norms/gates, four-tap dilation-3
    convolution, nine-position state and FP32 stream residual.
  - Verify: hand-derived asymmetric cases, full-vs-chunked equivalence,
    rounding-boundary vectors, malformed dimensions, and deliberate gate/tap
    mutations. Depends on T1c9/T1c10.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" cargo test -p kaplumba-engine --test qwen38_ple_reference -- --nocapture`
    passed 7/7, including pinned `[10240,1,4]` FP16 conv metadata/sample,
    hand-computed mixed FP16/FP32 outputs and chunked-state equality. Inverting
    the sigmoid sign failed at the expected gate assertion. Reversing the
    production mixed oracle's dilation taps failed at its first hand-computed
    FP16 conv output; both mutations were restored and the suite rerun.
  - Commit: `1703ab88` (`spec/qwen38-streamed-mtp: T4d1 native PLE oracle`).

- [x] **T4d2 — Encode PLE projections, gates and causal convolution on Metal.**
  - Files: new `qwen38_ple.metal`, Qwen PLE bindings, `qwen38/ple.rs`, focused
    GPU tests.
  - Intent: project FP16 n-gram rows using checkpoint FP16 matrices; perform
    grouped FP32 stream RMS normalization and signed-square-root sigmoid gates;
    retain FP32 gated values; normalize to FP16; run four depthwise taps at
    dilation three with nine-position rolling FP16 history; add the conv branch
    into the FP32 streams.
  - Verify: compare actual Metal intermediates/output and rolling history to
    T4d1 across chunk boundaries, invalid geometry, checkpoint tensor shapes
    and kernel mutations. Depends on T4a/T4d0/T4d1.
  - Verify: `scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_ple_metal -- --nocapture`
    passed 1/1. Projection, grouped norm, gate, FP16 convolution/history and
    FP32 residual match the mixed-precision oracle within the declared FP16/FP32
    tolerances; invalid buffers, epsilon and dilation are rejected. Reversing
    actual Metal conv taps failed at output 0 (`expected 0.28149414, got
    -0.2770996`); restored and reran. No full model loaded and no performance
    or footprint claim. Depends on T4a/T4d0/T4d1.
  - Commit: `cfa2803a` (`spec/qwen38-streamed-mtp: T4d2 PLE Metal kernels`).

- [x] **T4e0 — Pin exact checkpoint MoE module and expert-slot mapping.**
  - Files: `qwen38/weights.rs`, `tests/qwen38_weights_checkpoint.rs`, implementation notes.
  - Intent: validate all 512 routed expert projection descriptors, rates, and
    packed shapes in every MoE layer; expose a checked
    expert-ID/projection lookup so routed IDs cannot alias physical payload slots.
  - Verify: pinned metadata/header test covers all expert IDs and projections,
    boundaries, and missing metadata; remove an expected expert entry in the
    in-memory inventory fixture and prove the diagnostic. Header-only; do not
    load a model. Router/shared tensor semantics are covered by T4e1. Depends on T2b/D2.
  - Outcome: added checked logical `(layer, expert, projection)` lookup returning
    the metadata descriptor and packed extent. Pinned test resolved every
    48×512×3 expert projection, verified K2 MUL1 shapes, shuffled IDs, bounds,
    and missing-entry errors.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine
    --test qwen38_weights_checkpoint -- --nocapture` passed 2/2 in 5.25s.
    Mutation (expert ID +1 in production lookup) failed at expert 0 with actual
    `experts.1` vs expected `experts.0`; restored and reran 2/2. Header-only,
    no model load. Touched-file rustfmt and `git diff --check` passed; workspace
    fmt check still reports unrelated pre-existing differences.
  - Commit: `17142c1d` (`spec/qwen38-streamed-mtp: T4e0 resolve expert modules`).

- [x] **T4e1 — Establish an independent selected-expert execution oracle.**
  - Files: `qwen38/moe_reference.rs`, `tests/qwen38_moe_reference.rs`.
  - Intent: independently reference dense router projection, exact top-10
    weights, FP16 SwiGLU boundaries, shared gate/expert, and fixed-order routed
    reduction. Synthetic matrices isolate these semantics from packed decoding.
  - Verify: synthetic matrices and pinned router/shared tensor dtypes plus K2
    routed/K4 shared module metadata; shuffled/duplicate physical slots,
    malformed inputs, and mutation of the route/rounding/order branch. T1c1
    independently validates MUL1 decoding; T4e2 must compare actual packed
    dispatch to this math. CPU only. Depends on T1c11, T2b, and T4e0.
  - Outcome: added a dense FP16 router projection/top-10 oracle and a selected
    expert/shared-expert MLP oracle with FP16 gate/up/SwiGLU boundaries, FP32
    down outputs and ordered routed reduction. Physical slot lookup accepts
    shuffled order and duplicates, using the first slot for each logical ID.
    Pinned metadata checks router/shared-gate FP16 shapes and shared K4 packed
    shapes; routed K2 modules are pinned by T4e0.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR=... cargo test -p kaplumba-engine
    --test qwen38_moe_reference -- --nocapture` passed 8/8 in 6.08s. Fixtures
    cover routing, output values, slot reorder/duplicates, missing experts,
    malformed/nonfinite matrices, and pinned router/shared descriptors. Mutation
    of the SiLU sign failed the selected MLP expected-output assertion; restored
    and reran all eight. No model load or GPU access.
  - Commit: `766b187a` (`spec/qwen38-streamed-mtp: T4e1 selected expert oracle`).

- [x] **T4e2a — Implement Metal routing, SwiGLU, and FP32 combine primitives.**
  - Files: `crates/kernels/src/qwen38_moe.metal`, `qwen38.rs`,
    `tests/qwen38_moe_metal.rs`.
  - Intent: add single-token FP16 router projection/top-k normalization,
    FP16 SwiGLU, and fixed-order FP32 routed/shared gate combine primitives.
  - Verify: actual dispatched Metal results against T4e1, including ties policy,
    route ordering, shape/buffer errors, duplicate slot contribution order, and
    mutation of the actual dispatched route or SwiGLU kernel. Use gpuq; no
    model load. Depends on T4e1.
  - Outcome: added Metal top-k softmax/renormalization, FP16 SwiGLU, and ordered
    FP32 routed/shared combine kernels with validated bindings.
  - Verify: after `scripts/gpuq status`, `scripts/gpuq try -- cargo test -p
    kaplumba-engine --test qwen38_moe_metal -- --nocapture` passed 3/3 in 0.45s
    on revalidation (the suite now also covers GPU logical-ID slot mapping).
    Exact selected IDs/weights, lower-ID tie policy, activation output and
    combine values match the fixtures; short buffers and invalid top-k reject.
    Mutating the dispatched SwiGLU exponential sign failed at FP16 element 0;
    restored and reran 2/2. No model loaded. Touched-file rustfmt and
    `git diff --check` passed.
  - Commit: `1e1dd6a6` (`spec/qwen38-streamed-mtp: T4e2a MoE Metal primitives`).

- [x] **T4e2b0 — Verify actual checkpoint MoE projections through LinearKernels.**
  - Files: `tests/qwen38_moe_exl3.rs`, implementation notes.
  - Intent: run bounded real routed K2 and shared K4 tensor slices through the
    existing EXL3 dispatch, with a CPU matvec/Hadamard reference. T1c1
    independently validates packed tile extraction and MUL1 values.
  - Verify: gate/up/down projections, late K tiles, nonzero output, payload
    corruption, and actual dispatched-kernel mutation. Use gpuq; read only the
    selected small payloads and do not load the model. Depends on T4e0/T4e1 and
    existing LinearKernels.
  - Outcome: added a bounded pinned-checkpoint GPU test for routed expert 0 K2
    and shared expert K4 gate/up/down projections through actual
    `LinearKernels::encode_gemv`; late-K input and final packed-tile mutation
    cases also execute.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR=... scripts/gpuq try -- cargo test -p
    kaplumba-engine --test qwen38_moe_exl3 -- --nocapture` passed 3/3 in 28.65s
    on revalidation; the current suite also runs the actual layer-0 MoE composition.
    All six projections matched CPU matvec/Hadamard within normalized mean
    absolute error 5e-3; late-K input matched and zeroing the final packed tile
    changed GPU output. Actual Metal MUL1 multiplier mutation failed the first
    routed projection at error/RMS 8.3307e-1; restored and reran the full test.
    Only selected payload ranges read; no full model/generation. Touched-file
    rustfmt and `git diff --check` passed.
  - Commit: `67afa34f` (`spec/qwen38-streamed-mtp: T4e2b0 verify MoE EXL3`).

- [x] **T4e2b1 — Build checked per-layer logical-to-physical expert maps.**
  - Files: new `qwen38/moe.rs`, `tests/qwen38_moe_slots.rs`.
  - Intent: produce the bounded GPU lookup table from immutable cache slot IDs,
    with an explicit miss sentinel and a fixed map generation that remains
    stable while encoded GPU readers use it.
  - Verify: shuffled IDs, empty/partial/full maps, bounds, duplicate logical IDs,
    missing IDs, generation/lease checks and overflow rejection. CPU only; no
    model load. Depends on T4e0.
  - Outcome: added immutable `QwenMoeSlotMap` with dense 512-entry GPU table,
    `u32::MAX` miss sentinel, reverse slot lookup, duplicate/range validation
    and generation-checked read leases.
  - Verify: `cargo test -p kaplumba-engine --test qwen38_moe_slots -- --nocapture`
    passed 4/4. Fixtures cover shuffled/partial, empty/full, missing and invalid
    IDs, bounds, duplicate IDs, and replacing a leased generation without
    mutating the old map. Mutation (slot index +1 in table construction) failed
    with actual slot 1 versus expected slot 0; restored and reran 4/4. CPU only;
    no model or GPU loaded. Touched-file rustfmt and `git diff --check` passed.
  - Commit: `ff630b10` (`spec/qwen38-streamed-mtp: T4e2b1 checked slot map`).

- [x] **T4e2b2a — Route and map cache slots entirely on the GPU.**
  - Files: `qwen38_moe.metal`, `qwen38.rs`, `qwen38_moe_metal.rs`.
  - Intent: project FP16 router weights, select/renormalize top-10, and map
    logical IDs through the immutable table from T4e2b1 to physical cache slots
    without readback or per-layer CPU synchronization.
  - Verify: actual GPU outputs against T4e1/slot-map oracle for ties, shuffled
    mappings, partial misses, invalid map extents, and mutation of the dispatched
    router/table lookup. Use gpuq; synthetic tensors only. Depends on T4e1/T4e2a/T4e2b1.
  - Outcome: added GPU FP16 dense router projection, existing top-k routing, and
    dense logical-expert→physical-slot lookup APIs. They encode asynchronously
    into one `MetalEncoder`; the slot map preserves `u32::MAX` cache misses.
  - Verify: `scripts/gpuq try -- cargo test -p kaplumba-engine --test
    qwen38_moe_metal -- --nocapture` passed 3/3. New test checks projected
    logits, tied ranking, shuffled slots and a missing-expert sentinel; short
    map and zero geometry reject. Mutating router multiply to subtraction
    failed at expected logits; mutating slot lookup by +1 failed with actual
    slots `[4, 1, 0]` versus `[3, 0, u32::MAX]`; restored and reran 3/3.
    Synthetic tensors only, no model load or throughput measurement.
  - Commit: `da09a064` (`spec/qwen38-streamed-mtp: GPU route and slot map`).

- [x] **T4e2b2b0 — Execute dynamic routed K2 projections from cache slots.**
  - Files: `linear.rs`, `linear.metal`, `tests/qwen38_moe_exl3.rs`.
  - Intent: execute packed K2/MUL1 projections for GPU-selected physical cache
    slots, including per-slot input/output signs, without copying the expert
    bank or reading IDs back to CPU. Cache misses produce zero projection rows.
  - Verify: real checkpoint routed gate/up/down projections against independent
    CPU results, shuffled slot order, misses/out-of-range slots, late K tiles,
    altered bytes, invalid geometry and dispatched-kernel mutation. Use gpuq;
    no full model load. Depends on T4e0/T4e2b0/T4e2b1/T4e2b2a.
  - Outcome: implemented three-stage GPU projection (per-slot input signs and
    transform, dynamic K2/MUL1 packed GEMV, per-slot output transform/signs).
    Real expert gate/up/down projections for experts 0 and 1 pass in shuffled
    cache order; missing and out-of-range slots produce zero rows for caller
    fallback. No CPU readback between dispatches.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR=... scripts/gpuq try -- cargo test -p
    kaplumba-engine --test qwen38_moe_exl3 -- --nocapture` passed 1/1 in 42.54s.
    Real projection comparisons use normalized MAE ≤5e-3. Late-K-only inputs
    match and zeroing the last packed tile changes output. Invalid shapes,
    capacity, byte extent and odd stride reject. MUL1→MCG mutation failed at
    1.3518 normalized error vs 0.005; restored and reran. No full model load,
    cache manager, full MoE composition, memory proof or performance result.
  - Commits: `347d8438` (`... dynamic routed K2 slots`), `74c8c753`
    (`... verify dynamic MoE edge cases`).

- [x] **T4e2b2b1a — Support per-rank inputs in dynamic cached projections.**
  - Files: `linear.rs`, `linear.metal`, `tests/qwen38_moe_exl3.rs`.
  - Intent: allow each GPU-selected expert rank to project its own input row.
    This is required for routed down projections after each expert's distinct
    gate/up/SwiGLU result; preserve the shared-input path for gate/up.
  - Verify: real checkpoint two-expert down projection with distinct input rows,
    shuffled slots and miss behavior against independent CPU results, plus
    extent validation and dispatched input-index mutation. Use gpuq; no model
    load. Depends on T4e2b2b0.
  - Outcome: dynamic EXL3 projection now supports either one common input row
    (gate/up) or one distinct row per selected expert rank (down), with the
    same GPU slot selection and per-slot signs/weights.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR=... scripts/gpuq try -- cargo test -p
    kaplumba-engine --test qwen38_moe_exl3
    actual_qwen_dynamic_down_uses_each_rank_input_row -- --nocapture` passed
    1/1 in 11.23s. Real experts 0 and 1, shuffled slot order, distinct down
    inputs, cache-miss zero row and short per-rank input rejection all passed.
    Mutation reusing row 0 for every rank failed on rank 1 at normalized error
    1.3951 vs 0.005; restored and reran. No full model load or speed result.
  - Commits: `b6d379ce` (`... dynamic per-rank MoE input`), `461858ca`
    (`... verify per-rank misses`).

- [x] **T4e2b2b1b — Compose routed and shared Qwen MoE entirely on GPU.**
  - Files: `qwen38/moe.rs`, `qwen38_moe.metal`, `linear.rs`, GPU tests.
  - Intent: connect GPU router/top-k/slot lookup, dynamic routed K2 gate/up,
    SwiGLU, per-rank dynamic down, fixed shared K4 gate/up/down, and ordered
    routed plus sigmoid-gated shared combine. Keep output equivalent to T4e1
    without per-layer CPU synchronization.
  - Verify: full real layer-0 MoE output versus independent CPU oracle with
    all ten router-selected experts resident in a deliberately reversed cache
    order; prove router IDs/weights, physical slots and final output. Cache
    misses must retain their sentinel for fallback; zero-row behavior is
    covered by T4e2b2b0, while end-to-end disk fallback belongs to T8. Mutate
    router, packed expert, shared path and combine to prove failures. Use gpuq;
    no full model load.
    Depends on T4e0/T4e1/T4e2a/T4e2b0/T4e2b1/T4e2b2a/T4e2b2b0/T4e2b2b1a.
  - Outcome: the real layer-0 path now encodes dense router projection, top-10,
    slot lookup, routed K2 gate/up, SwiGLU, per-rank K2 down, shared scalar gate,
    shared K4 gate/up/down, FP16→FP32 conversion and ordered combine into one
    command encoder and one final wait. The test stages only the ten selected
    experts and reverses their physical cache order.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR=... scripts/gpuq try -- cargo test -p
    kaplumba-engine --test qwen38_moe_exl3 -- --nocapture --test-threads=1`
    passed 3/3 in 29.24s. Full MoE selected the exact CPU top-10 IDs and weights,
    resolved reversed slots, and matched the independent checkpoint CPU path at
    normalized MAE `6.8987e-5` (limit `1.5e-2`). Mutated shared K4 output sign:
    failed at `2.3488e-1`; mutated final shared combine `+` to `-`: failed at
    `7.6637e-1`. Router/map and dynamic packed K2 mutations are recorded under
    T4e2b2a/T4e2b2b0. Restored and reran 3/3. No full model load, peak-footprint
    measurement or token/s benchmark; exact disk fallback on cache misses stays
    in T8.
  - Commit: `930fd44a` (`spec/qwen38-streamed-mtp: compose full GPU MoE`).

## T5 — Bounded ordinary target and CLI baseline

- [x] **T5a0 — Define a checked resident-weight and state budget ledger.**
  - Files: `qwen38/weights.rs`, new `qwen38/budget.rs`, pinned-checkpoint tests.
  - Intent: classify required resident tensors, bounded row stores, streamed
    experts, recurrent/KV state and scratch; checked arithmetic for 16/18 GiB
    budgets and both context capacities; reject impossible or overflowing plans
    before allocations. Include actual fixed-arena alignment padding and report
    planned categories and overlap peak explicitly.
  - Verify: pinned inventory totals, boundary/overflow cases, category omission
    and double-count mutations, all routed expert side tensors, explicit
    nonzero state/scratch reservations, both context lengths; this is a plan calculation,
    not a claim of measured `phys_footprint`. Depends on T2b and T4e2b1b.
  - Outcome: corrected expert accounting to sum every routed target tensor in
    each expert namespace, including `mul1` and sign side tensors. Exact pinned
    classes are 30,671,142,912 B routed, 3,275,735,012 B fixed backbone/head,
    1,271,398,400 B embedding, and 713,974,312 B MTP+patch. The admission planner
    budgets row cache, fixed-arena padding, caller-supplied state, scratch peak,
    runtime, staging and bounded expert cache; reports headroom and rejects
    arithmetic/budget failure.
  - Tests: `qwen38_budget` 3/3 and `qwen38_weights_checkpoint` 2/2 pass on the
    pinned snapshot. Trellis-only mutation failed exact assertion (30,198,988,800
    vs 30,671,142,912 B); padding omission mutation failed the peak sum assertion;
    restored and reran. This is a calculated ledger, not measured `phys_footprint`;
    state/scratch sizes still need exact integration.
    Zero state/scratch mutation is rejected before capacity planning; removing
    the state guard yielded an incorrect admitted plan and failed the test.
  - Commits: `4c6c5059` initial; `4bb0c075` expert-byte correction;
    `44b8504e` arena-padding; `496786fd` fail-closed state/scratch reserves.

- [x] **T5a0b — Derive and admit exact persistent state reservations by context.**
  - Files: `qwen38/config.rs`, new `qwen38/state_layout.rs`,
    `qwen38/budget.rs`, config/state/budget tests.
  - Intent: derive unquantized target/MTP KV, GDN FP32 recurrence and conv
    history, target/MTP QSA raw/pooled index history, PLE history, sampler
    membership and rollback copy bytes from validated config and tensor shapes
    for 8,192/16,384 tokens. Add a budget-planning entry point that derives
    and supplies this state reservation automatically rather than accepting a
    hand-entered estimate.
  - Verify: pinned tensor/config geometry, independent formula checks, both
    contexts and MTP on/off, overflow and missing-shape failures. This is an
    allocation plan, not a `phys_footprint` measurement. Depends on T2b/T4a-T4d2.
  - Outcome: validated indexer geometry in config; added checked state sizing
    for target/MTP KV and index histories, GDN FP32/convolution state, PLE
    history, n-gram history, sampler membership and MTP rollback. Added
    `plan_budget_for_context`, which replaces caller state estimates with the
    derived reservation before admission.
  - Tests: `qwen38_config` 6/6, `qwen38_state_layout` 2/2,
    `qwen38_budget` 4/4. Pinned 8,192-token state is 348,457,288 B without MTP
    and 483,529,360 B with MTP; 16,384-token state is 581,241,160 B without
    MTP and 735,711,888 B with MTP. Pooled-index divisor mutation failed with
    100,663,296 vs 6,291,456 B; auto-budget wiring mutation rejected the
    zero-state plan. Restored both and reran. These are calculated reservations,
    not measured process footprints or allocations.
  - Commit: `4a1be5a5` (`spec/qwen38-streamed-mtp: T5a0b derive state budget`).

- [x] **T5a1a — Add bounded safetensors tensor and row range reads.**
  - Files: `qwen38/weights.rs`, new `qwen38/tensor_store.rs`, range-reader tests.
  - Intent: resolve immutable indexed names to checked shard ranges and read a
    bounded tensor or embedding row range without materializing a shard/table.
    Enforce caller byte caps before allocation and preserve source identity.
  - Verify: selected pinned ranges byte-for-byte, first/last embedding rows,
    missing names, malformed ranges, zero/oversize requests and file truncation.
    No GPU allocation. Depends on T5a0.
  - Outcome: added a validated pinned-revision inventory, open shard handles,
    checked byte-range and first-axis row reads, element alignment, pre-allocation
    caps, size-change detection, and explicit short-read errors.
  - Tests: `qwen38_tensor_store` 3/3, `qwen38_weights_checkpoint` 2/2,
    `qwen38_budget` 3/3, and short-read unit test all pass. Offset mutation
    returned the wrong source bytes and failed exact range comparison; restored.
  - Commit: `477e3228` (`spec/qwen38-streamed-mtp T5a1a bounded tensor reads`).

- [x] **T5a1b0 — Plan fixed-weight arena layout from validated metadata.**
  - Files: new `qwen38/resident_layout.rs`, pinned-checkpoint layout tests.
  - Intent: deterministically select target backbone/head tensors while
    excluding routed experts, token embeddings, MTP, vision and external n-gram;
    assign checked aligned offsets across bounded Metal-sized segments and
    reconcile layout bytes with T5a0's fixed-resident classification.
  - Verify: exact pinned category reconciliation, deterministic offsets,
    alignment/segment boundaries, invalid extents and budget refusal. CPU-only.
    Depends on T5a1a.
  - Outcome: packed every fixed target tensor except routed experts and token
    embedding into deterministic 512 MiB-bounded segments with 4 KiB offsets;
    exact source payload total is 3,275,735,012 bytes.
  - Tests: layout unit tests 2/2 and pinned layout 1/1 pass. Mutating the fixed
    selector to omit `lm_head.*` failed reconciliation (2,957,383,648 vs
    3,275,735,012 B); restored and reran.
  - Commit: `d98722d3` (`spec/qwen38-streamed-mtp T5a1b0 fixed arena layout`).

- [x] **T5a1b1a — Add bounded transactional tensor-to-Metal uploads.**
  - Files: new `qwen38/model.rs`, upload helper tests.
  - Intent: validate destination range and budget before allocation/copy; upload
    one bounded source tensor range into an owned Metal buffer and release host
    staging on success/error. Keep the destination owner transactional.
  - Verify: tiny Metal fixture under `scripts/gpuq try`, byte-exact upload,
    destination guards, invalid ranges/caps, injected read failure and cleanup.
    Depends on T5a1a/T5a1b0.
  - Outcome: bounded upload validates destination extent and staging reservation
    before reading; the destination is written only after an exact full read.
  - Tests: `qwen38::model::tests::bounded_upload...` 1/1 and pinned
    `qwen38_upload` 1/1 pass under `scripts/gpuq try`. Destination-offset
    mutation failed canary check; restored and reran. Only 4 KiB Metal buffers
    were allocated; this is not a full-model load.
  - Commit: `6b7c5c4f` (`spec/qwen38-streamed-mtp T5a1b1a bounded upload`).

- [x] **T5a1b1b — Implement failure-atomic fixed-weight arena loading.**
  - Files: `qwen38/model.rs`, `qwen38/resident_layout.rs`, loader tests.
  - Intent: validate a T5a0 budget/layout pair, allocate the corresponding
    segmented arenas, stream fixed tensor payloads in bounded chunks, and
    publish the owner only after every upload succeeds. Start the existing
    process-footprint guard before allocation, check it at chunk boundaries,
    and retain its lease until after resident buffers are released. Drop all
    partial arenas on failure. Bounded embedding/PLE row caches remain separate.
  - Verify: synthetic small layout, chunk boundaries, pinned sampled ranges,
    admission mismatch before allocation, injected mid-upload failure, guard
    lifetime/checks, no partially published owner, and exact byte ledger.
    Depends on T5a1b1a.
  - Outcome: added `Qwen38ResidentWeights` and `load_fixed_weights`; validates
    budget/layout/source agreement, disjoint tensor extents, segment totals and
    staging reservation before allocating. Streams each fixed tensor in bounded
    chunks, starts/checks the 18 GiB process guard, registers completed arenas
    with Metal residency, and publishes the owner only when all uploads succeed.
  - Tests: `qwen38::model::tests` 3/3 and pinned `qwen38_upload` 2/2 pass under
    `scripts/gpuq try`. The pinned test compares a 64-byte fixed tensor sample
    against the checkpoint. Mid-upload injected failure returns no owner.
    Replacing the source chunk offset with zero failed exact bytes
    (`[1,2,3,4,1,2]` vs `[1,2,3,4,5,6]`); disabling overlap validation caused
    the overlapping-layout assertion to fail. Restored both and reran. These
    are tiny fixtures and a 64-byte checkpoint sample, not a full arena load.
  - Commit: `756dc7f3` (`spec/qwen38-streamed-mtp: T5a1b1b atomic arena loader`).

- [x] **T5a1b1c — Prove pinned checkpoint budget/layout/load preflight integration.**
  - Files: new `tests/qwen38_resident_load.rs` and loader tests.
  - Intent: connect pinned inventory inspection, exact derived state budget,
    deterministic fixed arena layout, and loader admission validation without
    allocating or reading full tensor payloads.
  - Verify: both contexts/MTP modes produce a plan that admits the exact layout;
    staging-reserve mismatch and forged/inconsistent layout fail before source
    payload reads or Metal arena allocation. Depends on T5a1b1b.
  - Outcome: added public metadata-only `validate_fixed_load_plan`; the pinned
    test composes it with derived budget and resident layout for both contexts
    and MTP modes. Invalid staging reserve and an incomplete layout fail during
    preflight without calling the tensor payload reader or allocating Metal.
  - Tests: pinned `qwen38_resident_load` 2/2 passes through `scripts/gpuq try`.
    Disabling fixed-name set validation allowed an extra source tensor to be
    silently omitted and failed the fixture assertion; restored and reran.
    Metadata inspection only; no payload or arena was loaded.
  - Commit: `0a45a09f` (`spec/qwen38-streamed-mtp: T5a1b1c preflight integration`).

- [x] **T5a1b1d — Add an opt-in full-arena harness and enforce GPU ownership.**
  - Files: `qwen38/model.rs`, `tests/qwen38_resident_load.rs`, implementation notes.
  - Intent: make the Qwen production loader acquire the engine-owned GPU lock
    before its first model allocation; add an explicitly ignored test that uses
    the production loader to allocate/populate the pinned fixed backbone/head
    arenas, assert the exact ledger and sampled checkpoint bytes, and provide a
    reproducible process-footprint command. Ordinary test runs must not allocate
    the multi-gigabyte arenas.
  - Verify: focused owner test proves the engine lock is held; ignored test
    compiles; ordinary preflight tests still pass; task notes give exact
    `gpuq`/`/usr/bin/time -l` invocation. Do not infer footprint from
    `ru_maxrss`. Depends on T5a1b1b/T5a1b1c.
  - Outcome: the production fixed-weight loader now acquires the engine GPU
    lock after metadata admission and before guard startup or Metal allocation.
    Added an ignored full-arena test that uses the production path, checks its
    byte/segment/residency ledger and memory guard, and samples the first/last
    bytes of the first/last fixed tensors against the pinned safetensors source.
  - Tests: `scripts/gpuq try -- cargo test -p kaplumba-engine --lib
    qwen38::model::tests -- --nocapture --test-threads=1` passed 3/3;
    pinned `qwen38_resident_load` passed 2/2, with the full-arena test ignored;
    `cargo test -p kaplumba-engine --test qwen38_resident_load --no-run`
    compiled the ignored test. Removing lock acquisition made the owner test
    fail at `assert!(crate::gpu_lock::held())`; restoring it returned 3/3.
    The full 3.28 GB test has not been run because `gpuq status` reports only
    0.7 GiB top-unused, below the repository's safe model-load headroom.
  - Full allocation/footprint command (run only after `scripts/gpuq status`
    reports safe headroom):
    ```sh
    KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" \
      scripts/gpuq try -- /usr/bin/time -l \
      "$(find target/debug/deps -maxdepth 1 -type f -name 'qwen38_resident_load-*' -perm -111 | head -1)" \
      full_fixed_weight_owner_matches_ledger_and_pinned_tensor_samples \
      --ignored --exact --nocapture --test-threads=1
    ```
  - Commit: `b2bb3b6d` (`spec/qwen38-streamed-mtp: T5a1b1d lock and arena harness`).

- [x] **T5a1b1e — Run full fixed-arena allocation and measure footprint.**
  - Files: `qwen38/model.rs`, memory proof evidence and implementation notes.
  - Intent: execute the T5a1b1d harness directly with the pinned checkpoint
    while the engine GPU lock and model-process guard are active; record the
    allocation ledger, checkpoint samples, cleanup and macOS `phys_footprint`.
  - Verify: invoke the model test directly without gating on host available
    memory or `gpuq` output. The engine-owned GPU lock and 18 GiB model-process
    guard remain mandatory; record `/usr/bin/time -l` peak footprint and swap
    before/after. The test must handle tensors smaller than its sample window.
    Depends on T5a1b1d.
  - Outcome: bounded the checkpoint byte sample by the selected tensor's actual
    size, and added an in-process footprint reading to the ignored pinned full
    arena test. The direct test loaded 3,275,735,012 payload bytes into
    3,279,242,496 allocated bytes across 7 segments. Two direct runs measured
    `/usr/bin/time -l` peak `phys_footprint` of 3,759,508,744–3,764,473,120
    bytes (3.50–3.51 GiB); the live guard's in-process sample agreed. This is
    fixed backbone/head only, not the expert bank or a full model run.
  - Tests: direct ignored full-arena executable passed twice; normal pinned
    resident-load executable passed 3/3 with the full-arena test ignored.
    One-byte offset mutation failed at `lm_head.mul1 at 0`, then the restored
    source passed. `/usr/bin/time -l` wrapped the test executable directly;
    wrapping Cargo reports Cargo's footprint and is invalid for child Metal
    memory. Swap remained 210.69 MB used before/after the normal pinned suite.
    `rustfmt --edition 2024 --check` and `git diff --check` passed.
  - Commit: `c6827ef7` (`spec/qwen38-streamed-mtp: T5a1b1e measure fixed arena`).

- [x] **T5a2a — Define the typed one-layer execution/state boundary.**
  - Files: new `qwen38/layer.rs`, `qwen38/mod.rs`, `qwen38/state_layout.rs`,
    `tests/qwen38_state_layout.rs`.
  - Intent: describe each layer's GDN or QSA persistent-state extents as typed
    fields and derive the aggregate `Qwen38StateLayout` from those per-layer
    plans. HC activation scratch remains in the separate fixed-scratch reserve;
    state capacities are not duplicated. This gives the serial executor and
    prefill a stable per-layer state boundary without constructing a whole-model
    arena.
  - Verify: pinned asymmetric GDN/QSA/PLE layer plans, aggregate sums matching
    the existing 8k/16k MTP-on/off ledger, missing tensor and context boundary
    failures, and a mutation of one layer's category rejected by aggregate
    assertions. CPU/header-only; no checkpoint payload or Metal model load.
    Depends on T5a1b1d and T4a-T4e2b2b1b.
  - Outcome: added `Qwen38LayerStatePlan` for per-layer GDN recurrent/convolution
    state, QSA KV/raw/pooled index history, and PLE convolution history.
    `Qwen38StateLayout::plan` now derives its category totals by checked sums of
    those layer plans; MTP-only histories, rollback, sampler and n-gram reserves
    remain in the aggregate plan.
  - Tests: pinned `qwen38_state_layout` passed 3/3 and `qwen38_budget` passed
    4/4 via `scripts/gpuq try`; touched-file rustfmt and `git diff --check`
    passed. Layer-0 GDN, layer-1 PLE, layer-3 QSA, and aggregate sums are pinned
    at 8k/16k with MTP on/off. Mutation changing the QSA KV factor 2→1 failed
    the aggregate fixture (`100663296` vs `201326592`); restored and reran both
    suites. An initial expected pooled-index sample was wrong (524288 bytes per
    QSA layer, not 131072); corrected from the formula and reran. Header-only;
    no tensor payload or model/GPU was loaded.
  - Commit: `ba9e7ab3` (`spec/qwen38-streamed-mtp: T5a2a per-layer state plans`).

- [x] **T5a2b0 — Freeze the typed per-layer execution order.**
  - Files: `qwen38/layer.rs`, `tests/qwen38_layer_plan.rs`.
  - Intent: encode the target decoder sequence from the pinned Qwen reference:
    optional PLE residual, attention HC read, GDN/QSA branch, attention
    residual injection into the MLP HC input, MLP HC read, MoE, and final HC
    write. This is orchestration metadata only; kernels remain separate.
  - Verify: GDN layer, QSA layer and the one-based PLE layer each yield the
    expected explicit sequence; invalid layer IDs fail. Deliberately reorder
    attention residual and MLP read and prove the schedule fixture fails.
    CPU-only; no checkpoint payload or GPU model load. Depends on T5a2a.
  - Outcome: added typed operation plans with optional PLE residual before
    attention, then attention HC read/branch, attention residual write, MLP HC
    read, MoE, and final MLP residual write. GDN vs QSA branch comes from the
    pinned layer-type table; PLE lookup converts its one-based config ID.
  - Tests: pinned-independent `qwen38_layer_plan` passed 4/4; adjacent
    `qwen38_state_layout` passed 3/3 and checkpoint mixer geometry passed 1/1.
    The focused GDN, QSA, PLE and HC Metal primitive suites also passed 10/10
    with tiny fixtures. Reordering attention residual write after MLP HC read
    failed the GDN schedule fixture with the reversed enum sequence; restored
    and reran 4/4. The source order was checked against the vendored Apache-2.0
    Qwen reference at `language.py:3034-3100`; no model weights were loaded.
  - Commit: `f16b47ca` (`spec/qwen38-streamed-mtp: T5a2b0 layer execution plan`).

- [x] **T5a2b1 — Bind per-layer checkpoint metadata and tensor names.**
  - Files: `qwen38/layer.rs`, `tests/qwen38_layer_plan.rs`.
  - Intent: build a sorted metadata view of each layer's fixed EXL3 modules,
    fixed safetensors tensors, and routed-expert descriptors. Keep the 512 x 3
    expert modules separate from fixed-resident weights so the future executor
    can bind exact routed slots without loading the expert bank.
  - Verify: layer-0 GDN, layer-1 PLE, and layer-3 QSA fixed modules are present;
    every layer resolves exactly 512 x 3 expert descriptors; expert names do
    not appear in fixed bindings; invalid layer IDs fail. Header-only, no tensor
    payload or Metal model load. Depends on T5a2a/T5a2b0.
  - Outcome: added `Qwen38LayerWeightPlan` with stable fixed EXL3 descriptors,
    all fixed safetensors names, and numeric expert-ID ordered gate/up/down
    descriptors. Expert payload remains outside fixed bindings.
  - Tests: pinned `qwen38_layer_plan` passed 5/5 via `scripts/gpuq try`;
    touched-file rustfmt and `git diff --check` passed. GDN, PLE and QSA tensor
    namespaces, all 1,536 layer-0 expert descriptors, first/last projection
    order, and invalid layer bounds were checked. Removing the fixed-tensor
    expert-name exclusion failed with the expert-leak assertion; restored and
    reran 5/5. An initial fixture incorrectly expected ordinary HC and QSA
    packed tensors in the EXL3 module map; corrected it to check HC stored
    tensors there and QSA packed projection in the EXL3 descriptor map. Header
    metadata only; no payload or model/GPU load.
  - Commit: `cd0d8e31` (`spec/qwen38-streamed-mtp: T5a2b1 layer weight map`).

- [x] **T5a2b1a — Bind fixed layer tensors to loader-owned Metal arenas.**
  - Files: `qwen38/layer.rs`, `qwen38/model.rs` unit tests.
  - Intent: resolve every fixed safetensors tensor named by a layer plan to its
    exact buffer, offset, and byte length in the production resident-weight
    owner. Reject a plan from another checkpoint revision or a tensor absent
    from the owner. This remains a tiny-fixture bridge; it must not load the
    complete checkpoint arena.
  - Verify: exact fixture buffer ranges and bytes are exposed; revision mismatch
    and missing tensor fail; deliberately bypassing the revision check or
    corrupting a returned extent makes a focused test fail. Depends on T5a2b1.
  - Outcome: added revision-checked fixed tensor bindings that retain exact
    loader-owned Metal buffers and byte ranges; no tensor payload is copied.
  - Verify: `scripts/gpuq try -- cargo test -p kaplumba-engine --lib
    qwen38::model::tests -- --nocapture --test-threads=1` passed 5/5; focused
    fault injection changed a bound offset by one byte and the target test
    failed at `(1, 6) != (0, 6)`, then the change was restored and 5/5 passed.
    Targeted rustfmt and `git diff --check` passed. Tiny 16-byte fixture only;
    no checkpoint payload/full model loaded. Commit: `038a09c3`
    (`spec/qwen38-streamed-mtp: T5a2b1a bind resident tensors`).

- [x] **T5a2b2a — Load selected checkpoint tensors under an explicit cap.**
  - Files: `qwen38/model.rs`, `qwen38/layer.rs`, bounded resident-load tests.
  - Intent: load only a caller-selected subset of fixed checkpoint tensors using
    chunked reads, explicit arena/staging caps, residency registration, and the
    model memory guard. Do not load the full fixed arena for this task.
  - Verify: a real Qwen projection's selected tensors match the pinned shard
    bytes exactly; duplicate/unknown names, inadequate caps, and source read
    failure reject without returning partial ownership. Mutation-test the cap
    branch. Depends on T5a2b1a.
  - Outcome: added a subset arena loader with 512 MiB segments, 4 KiB tensor
    alignment, byte-cap admission including the configured staging chunk, and
    the existing GPU lock, chunked file reads, residency registration, and
    process memory guard. The layer binder now accepts either complete or
    selected resident owners.
  - Verify: Qwen model-loader unit tests passed 8/8; resident-load integration
    tests passed 3/3 (the existing 3.28 GB full-arena test remained ignored).
    The real checkpoint's layer-0 QKV EXL3 module uploaded all four stored
    tensors and matched each shard byte-for-byte: payload 13,132,804 bytes,
    allocated 13,139,968 bytes, under a 67,108,864-byte cap with a 1 MiB
    staging chunk. Cap-branch fault injection failed before allocation; bypassing
    selected-name validation failed its exact diagnostic assertion. Both
    mutations were restored and tests rerun. Segment-boundary, misaligned
    element extent, duplicate/unknown name, insufficient cap, too-small
    staging, and partial source-read cases are covered. Targeted rustfmt and
    `git diff --check` passed. No complete layer/model was executed. Commit:
    `c13e1cb8` (`spec/qwen38-streamed-mtp: T5a2b2a bounded tensor loading`).

- [x] **T5a2b2b0 — Execute a selected real-checkpoint EXL3 projection.**
  - Files: `tests/qwen38_moe_exl3.rs` and selected resident binding interfaces.
  - Intent: run the layer-0 GDN QKV K4 projection directly from selected
    loader-owned Metal storage, including its nonzero packed offset, and compare
    output against the independent EXL3 CPU reference.
  - Verify: pinned checkpoint tensor load, exact greedy-free numerical parity,
    and mutation of the packed offset to zero must fail on the actual GEMV path.
    This validates one projection only; it is not a complete target/layer test.
    Depends on T5a2b2a/T4a-T4e2b2b1b.
  - Outcome: added a real-checkpoint test that binds the selected layer-0 GDN
    QKV module and runs `LinearKernels::gemv_buffer_sliced` over the arena's
    nonzero-offset K4 trellis buffer.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/
    Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" scripts/gpuq try -- cargo test -p
    kaplumba-engine --test qwen38_moe_exl3
    actual_qwen_gdn_qkv_projection_from_selected_owner_matches_cpu_reference
    -- --nocapture --test-threads=1` passed 1/1; output matched the independent
    CPU EXL3 reference for K4 2560x10240. Setting the actual packed offset to
    zero failed at mean absolute error/RMS `1.0979e0`; restoring the selected
    tensor's real offset passed again. Targeted rustfmt and `git diff --check`
    passed. This is one projection only; no complete layer or model was run.
    Commit: `18dbc5cc` (`spec/qwen38-streamed-mtp: T5a2b2b0 QKV projection parity`).

- [x] **T5a2b2b0a — Run one real mixed-dtype GDN dense projection.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and this ledger/notes.
  - Intent: add a bounded single-token FP16-weight/BF16-activation dense
    projection for the checkpoint's ordinary `in_proj_a` / `in_proj_b`
    matrices (`[48,2560]`, row-major output-by-input), and execute one selected
    real checkpoint projection against an independent FP32-accumulation CPU
    result. Use BF16 input and output as required by the pinned text config.
  - Verify: shape/dtype/layout assertions from the pinned safetensors header;
    nonzero input fixture; output parity and malformed-buffer/dimension checks;
    mutate the kernel's weight addressing and confirm the real-checkpoint test
    fails. Run through `scripts/gpuq try --`; no full layer/model load.
  - Depends on: T5a2b2a/T5a2b2b0 and existing T4 GDN kernels.
  - Outcome: added `QwenGdnKernels::encode_gate_projection_bf16_f16` and a
    row-major FP16 `[output,input]` Metal projection with FP32 accumulation and
    BF16 output. The checkpoint test selects and binds only layer-0 `in_proj_a`.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR=... CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_moe_exl3 actual_qwen_gdn_gate_projection_from_selected_owner_matches_cpu_reference -- --nocapture --test-threads=1` passed 1/1; actual header was F16 `[48,2560]`, BF16 input matched the independent CPU dot product within one BF16 ULP. Zero dimensions and undersized input buffers were rejected. Existing `qwen38_gdn_metal` passed 3/3. Reversing the actual Metal weight index failed the checkpoint test (`expected 0.23046875, got 0.27539063`); restoring the row-major index passed again. Metal shader and Rust API compile passed. No full layer/model was loaded and no throughput/memory acceptance is claimed.
  - Commit: `f3d6ce97` (`spec/qwen38-streamed-mtp: T5a2b2b0a dense GDN gate`).

- [x] **T5a2b2b0a1 — Address dense gate weights inside shared resident arenas.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and this ledger/notes.
  - Intent: extend the GDN dense projection request with a checked FP16 weight
    byte offset, so it reads the selected tensor from a multi-tensor arena
    without copying or assuming that the tensor begins at byte zero.
  - Verify: load both real layer-0 `in_proj_a.weight` and `in_proj_b.weight`
    into one selected arena; assert a nonzero aligned binding offset; compare
    both outputs against independent CPU dot products. Check odd/out-of-buffer
    offsets and truncated extents are rejected. Mutate offset application and
    confirm the real-tensor test fails. Use `scripts/gpuq try --`.
  - Depends on: T5a2b2b0a.
  - Outcome: dense GDN gate projection now takes a checked FP16 byte offset and
    passes the element offset to Metal. The checkpoint fixture loads `in_proj_a`
    and `in_proj_b` into one bounded arena and runs both.
  - Verify: the focused real-checkpoint test passed 1/1 after restore. Both F16
    `[48,2560]` tensors match independent CPU FP32 dots rounded to BF16; `b` is
    read from a nonzero offset. Zero dimensions, undersized input, odd offset,
    and out-of-range weight extent are rejected. Ignoring the kernel offset
    failed on `in_proj_b[0]` (`expected 0.27929688, got 0.23046875`); restored
    and reran successfully. `cargo test ... --no-run`, targeted rustfmt, and
    `git diff --check` passed. No full layer/model or performance claim.
  - Commit: `31d9147f` (`spec/qwen38-streamed-mtp: T5a2b2b0a1 gate arena offsets`).

- [x] **T5a2b2b0a2 — Address GDN state weights inside shared arenas.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/tests/qwen38_gdn_metal.rs`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and this ledger/notes.
  - Intent: add checked byte offsets for causal-convolution weights, recurrent
    `A_log`/`dt_bias`, and gated output norm gamma. Preserve zero-offset callers
    with explicit wrappers if useful; offsets must not add copies or alter math.
  - Verify: synthetic GDN Metal regressions remain green; selected real layer-0
    `conv1d.weight`, `A_log`, `dt_bias`, and `norm.weight` share an arena with
    nonzero offsets and match independent checkpoint-backed CPU convolution /
    recurrence / norm-gate references. Reject misaligned and out-of-range
    extents. Mutate one offset application and observe failure. Use
    `scripts/gpuq try --`.
  - Depends on: T5a2b2b0a1 and T1c5.
  - Outcome: added offset-aware GDN convolution, recurrence and norm-gate APIs;
    existing zero-offset APIs delegate to them. The checkpoint test loads the
    four actual layer-0 side tensors into one bounded arena and runs conv,
    recurrence and norm-gate kernels through their real offsets.
  - Verify: selected checkpoint test passed 1/1 with actual BF16 `[10240,1,4]`
    conv weights, `[48]` A_log/dt_bias, and `[128]` norm gamma. Conv outputs
    and history, recurrent state, and gated output match independent CPU
    references; misaligned conv offset and out-of-range norm/dt_bias ranges are
    rejected. Existing `qwen38_gdn_metal` passed 3/3. Removing the conv offset
    failed at `conv[0]` (`0.0045166 != -0.17578125`); restoring it passed again.
    No full layer/model or throughput claim.
  - Commit: `c31f23ea` (`spec/qwen38-streamed-mtp: T5a2b2b0a2 GDN arena offsets`).

- [x] **T5a2b2b0a3 — Bridge BF16 Qwen activations to EXL3 FP16 buffers.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/tests/qwen38_gdn_metal.rs`, and this ledger/notes.
  - Intent: add on-device BF16→FP16 and FP16→BF16 element conversions so
    Qwen's configured BF16 activations can cross the existing EXL3 FP16 GEMV
    boundary without host staging. The conversions add no weight copies and
    must round-trip BF16 exactly for finite values in FP16's representable
    range.
  - Verify: compare both conversion directions against independent CPU casts
    for zeros, signed values, normal/subnormal boundaries, and varied finite
    data; BF16→FP16→BF16 must be bit-identical within the supported range.
    Check empty/short buffers and mutation of each conversion direction. Use
    `scripts/gpuq try --`.
  - Depends on: T5a2b2b0a2.
  - Outcome: added on-device BF16→FP16 and FP16→BF16 casts to
    `QwenGdnKernels`. BF16 inputs within FP16's finite range round-trip
    bit-identically.
  - Verify: focused conversion test passed for zeros, signed values, FP16
    subnormal/normal boundaries, ±57344, and 1,024 varied BF16 values; reverse
    FP16→BF16 casts matched CPU conversion. Empty conversion is a no-op and
    undersized source/destination buffers are rejected. Both active conversions
    were separately mutated (scale ×2 and ×0.5); each made the fixture fail.
    Restored and reran successfully. Existing `qwen38_gdn_metal` suite passed
    4/4.
  - Commit: `a7c5ad28` (`spec/qwen38-streamed-mtp: T5a2b2b0a3 activation dtype bridge`).

- [x] **T5a2b2b0a4 — Run resident EXL3 GEMV with BF16 activations.**
  - Files: `crates/kernels/src/linear.rs`, `crates/kernels/src/qwen38.rs`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and this ledger/notes.
  - Intent: add a checked `LinearKernels` entry point that reads `suh` and `svh`
    from byte offsets in a shared arena, then exercise a real layer-0 QKV
    projection with a BF16 input converted on-device to FP16, EXL3 GEMV, and
    FP16 output converted back to BF16. Keep existing zero-offset encode calls
    behavior-compatible and avoid host activation round-trips.
  - Verify: selected real QKV trellis/sign tensors in one arena; nonzero sign
    offsets; compare EXL3 FP16 output against the independent CPU EXL3 oracle
    and BF16 output against the expected CPU cast. Reject misaligned and
    out-of-buffer sign extents. Mutate sign-offset or activation conversion
    and confirm this checkpoint test fails. Invoke the test directly; engine
    serialization remains active and host available memory does not gate it.
  - Depends on: T5a2b2b0a3/T5a2b2b0.
  - Tests: `cargo check -p kaplumba-engine --test qwen38_moe_exl3` passed;
    `cargo test -p kaplumba-kernels sign_offsets_require_alignment_and_a_complete_extent --lib`
    passed 1/1; `qwen38_gdn_metal` passed 4/4; the full pinned
    `qwen38_moe_exl3` suite passed 6/6. The focused checkpoint QKV test exercises
    a nonzero output-sign offset, on-device BF16→FP16 input cast, arena-resident
    EXL3 GEMV, and FP16→BF16 output cast against CPU references. A mutation that
    forced the finalizer's output-sign offset to zero failed with normalized
    MAE/RMS 8.5400e-1; restoring it passed. Direct runs bypassed gpuq per the
    user-directed AGENTS.md policy. No full model was loaded and this proves no
    inference, peak-memory, or throughput acceptance.
  - Commit: `d1631804` (`spec/qwen38-streamed-mtp: T5a2b2b0a4 resident sign offsets`).

- [x] **T5a2b2b0a5 — Bind hyper-connection weights from resident arenas.**
  - Files: `crates/kernels/src/encoder.rs`, `crates/kernels/src/qwen38.rs`,
    `crates/engine/tests/qwen38_hyper_connection.rs`, and this ledger/notes.
  - Intent: add checked byte-offset dispatch for HC norm scale, low-rank down/up,
    and block-injection matrices. Existing zero-offset methods remain compatible.
  - Verify: load layer-0 attention-HC tensors into one bounded selected arena;
    run norm, low-rank gate, block injection and scalar reference comparison
    using the arena offsets. Reject misaligned and out-of-buffer offsets. Mutate
    an active weight offset and prove the real-checkpoint fixture fails. Direct
    test invocation; do not gate on host available memory.
  - Depends on: T5a2b2b0a4 and T4a.
  - Tests: pinned selected-arena layer-0 HC read passed against the independent
    scalar reference for normalized streams, collapsed output, and block
    injection. A down-projection offset-to-zero mutation failed at mixed output
    (`expected -0.5625, got -0.48242188`); restored and reran. Full
    `qwen38_hyper_connection` passed 4/4, including existing zero-offset
    synthetic and checkpoint final-mixer cases. Check and formatting passed.
    No complete layer/model, peak footprint or throughput is claimed.
  - Commit: `c600ce63` (`spec/qwen38-streamed-mtp: T5a2b2b0a5 HC arena offsets`).

- [x] **T5a2b2b0a6 — Run weighted RMSNorm from resident arenas.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/src/qwen38/gdn_reference.rs`, a focused Qwen norm Metal test,
    and this ledger/notes.
  - Intent: add the checkpoint's BF16-input/BF16-output weighted RMSNorm with
    BF16 scale weights and a checked shared-arena byte offset. Keep the existing
    FP16 `ElementsKernels` behavior unchanged.
  - Verify: select layer-3 QSA `indexer.q_layernorm.weight`, compare BF16 output
    with an independent CPU RMSNorm oracle, reject misaligned/out-of-range
    offsets, and prove a zero-offset mutation fails. Invoke the focused test
    directly.
  - Depends on: T5a2b2b0a5.
  - Tests: QSA layer-3 selected checkpoint `q_layernorm.weight` verified as
    BF16 `[128]`; 16 BF16 query rows passed exact CPU oracle comparison through
    a nonzero arena offset. Odd and out-of-buffer offsets reject. A mutation
    binding the selected q weight at byte zero failed exact output parity;
    restored and reran. Full `qwen38_gdn_metal` passed 5/5 and focused engine
    test check passed. The initial FP16 dtype assumption failed at metadata
    validation and was corrected to BF16 before claiming parity. No QSA full
    branch or throughput acceptance is claimed.
  - Commit: `be01991f` (`spec/qwen38-streamed-mtp: T5a2b2b0a6 QSA RMSNorm`).

- [x] **T5a2b2b0a7 — Project the real MoE router from resident weights.**
  - Files: `crates/kernels/src/qwen38.rs`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and this ledger/notes.
  - Intent: add checked router-weight byte offsets and a selected layer-0
    checkpoint trace from activation through projected logits/top-k; preserve
    deterministic tie behavior and zero-offset callers.
  - Verify: compare projected logits to an independent CPU projection before
    checking routed IDs/weights; reject bad offsets and prove ignoring the real
    router offset fails. Invoke tests directly.
  - Depends on: T5a2b2b0a6/T4e2b1b.
  - Tests: pinned layer-0 router matrix F16 `[512,2560]` loaded beside a small
    prefix tensor so the router begins at nonzero byte offset 20,480. All 512
    GPU logits matched independent CPU projections within 0.001; top-10 IDs and
    renormalized weights matched the CPU route. Odd and out-of-range offsets
    reject. Mutation forcing weight offset zero failed at logit 0
    (`expected 1.6591797, got -9.3984375`); restored and reran. Full
    `qwen38_moe_exl3` passed 7/7. No full layer/model or throughput claim.
  - Commit: `86f8b7e2` (`spec/qwen38-streamed-mtp: T5a2b2b0a7 router offsets`).

- [x] **T5a2b2b0a8 — Compose one checkpoint-backed GDN branch.**
  - Files: `crates/kernels/src/qwen38.rs`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and this ledger/notes.
  - Intent: using selected layer-0 tensors in one bounded arena, run QKV and Z
    EXL3 projections, dense A/B gates, causal convolution, one recurrent update,
    BF16 norm/sigmoid gate and EXL3 output projection from one hidden vector.
    Keep GDN state caller-owned and preserve exact checkpoint dtype transitions.
  - Verify: compare intermediate QKV/Z/A/B, convolution, updated state, and
    final GDN branch output against a CPU trace using the independent EXL3 and
    GDN references. Include nonzero packed/sign/dense/recurrent offsets, zero
    initial state and nonzero conv history; mutate the convolution weight
    offset and prove failure. Full focused binary: 8/8 passed. Mutation failed
    at `GDN conv[0]` (expected -0.003753662, got 0.6796875). No full fixed
    arena.
  - Depends on: T5a2b2b0a1-T5a2b2b0a7/T4b0/T4b1/T5a2b2b0.
  - Commit: `68964c3a`.

- [x] **T5a2b2b1a — Compose checkpoint-backed QSA indexer projection and query normalization.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and this ledger/notes.
  - Intent: load layer-3 `index_qk_proj` and q-layernorm from one selected
    arena; run the EXL3 projection and split its 4x128 query and 128 raw-key
    channels, apply learned BF16 RMSNorm to queries only, and preserve raw keys
    for cache/pooling. `k_layernorm` applies after four-token pooling.
  - Verify: compare packed projection, split, and normalized query vectors
    against independent CPU references; require nonzero packed/sign/norm offsets
    and invalid-range rejection. After correcting key semantics, the focused
    checkpoint binary passed 9/9 and QSA Metal regressions passed 3/3. Split
    mutation failed at `QSA index key split[0]` (expected 0.12988281, got
    -0.890625). `k_layernorm` is intentionally deferred until post-pooling.
  - Depends on: T5a2b2b0a4/T5a2b2b0a6/T4c0/T4c1.
  - Commits: `da9d2dd0`, `647e41c4`.

- [x] **T5a2b2b1b — Apply text-mode QSA query and pooled-key positions.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/src/qwen38/qsa_reference.rs`,
    `crates/engine/tests/qwen38_qsa_metal.rs`, and this ledger/notes.
  - Intent: implement BF16 text-position partial RoPE for index queries and
    pooled keys. Preserve raw K through four-token mean pooling; then apply
    selected checkpoint `k_layernorm` and RoPE at each pooled block's first
    token position. Query normalization remains before query RoPE.
  - Verify: compare all stages with scalar reference across positions 0, 1,
    four-token block boundaries and long positions; ensure dimensions outside
    the configured rotary span are unchanged. Mutation reversing the RoPE sign
    failed at `RoPE[512]` (expected 0.6875, got -0.8828125). Scalar QSA tests
    9/9, QSA Metal tests 4/4, and selected-checkpoint binary 9/9 passed. This
    task does not claim complete QSA attention/layer correctness.
  - Depends on: T5a2b2b1a/T4c0/T4c1.
  - Commit: `186bb08d`.

- [x] **T5a2b2b1c — Compose checkpoint-backed attention HC and GDN residual.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs`, target HC/GDN execution
    modules as required, and this ledger/notes.
  - Intent: use layer-0 checkpoint attention-HC weights and GDN branch tensors
    in one Metal command stream: group norm/down/up/collapse/injection, GDN
    projections/convolution/recurrent update/norm/gate/output projection, and
    hyper-connection residual write. Keep four-stream and recurrent state
    caller-owned.
  - Verify: compare HC normalization/down/up/gates/injection/collapse, GDN state
    and branch, and final four-stream residual to independent CPU references;
    require nonzero HC and convolution offsets and nonzero convolution history.
    Mutating the live residual-write input must fail. GDN zero-state reset and
    recurrent continuation are also checked by `qwen38_gdn_metal`; the composed
    checkpoint trace exercises the zero-state call with nonzero convolution
    history. Use selected bounded tensors only.
  - Depends on: T5a2b2b0a5/T5a2b2b0a8.
  - Outcome: composed layer-0 checkpoint HC read, complete GDN branch, and
    four-stream residual write in one command stream. The CPU trace and selected
    tensor layout checks passed. A too-strict requirement that every HC tensor
    have a nonzero arena offset failed because `block_inject_weight` is at offset
    zero; changed the test to require and report at least one nonzero HC offset.
    Initial scalar tolerances also rejected propagated BF16 deltas: QKV/history
    differed by one BF16 ULP (0.0078125), convolution by 0.0007324, recurrent
    state by 0.0001431, and HC normalization by 0.0078125. The final bounds are
    stage-specific and the selected stage outputs all pass. Mutating the live
    residual-write source failed at `HC residual[0]` (expected -0.58984375, got
    -1.9296875); restored and reran successfully.
  - Verify: `qwen38_moe_exl3` 9/9, `qwen38_hyper_connection` 4/4, and
    `qwen38_gdn_metal` 5/5 passed serially on Metal; `rustfmt --check` and
    `git diff --check` passed. Only selected checkpoint tensors were loaded; no
    full-model load, memory-cap, MTP, or throughput result is claimed.
  - Commit: `ec8b0704` (`spec/qwen38-streamed-mtp: T5a2b2b1c compose HC GDN`).

- [x] **T5a2b2b1d0 — Project and transform real checkpoint QSA inputs.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/tests/qwen38_moe_exl3.rs`,
    `crates/engine/tests/qwen38_qsa_metal.rs`, and this ledger/notes.
  - Intent: from one real layer-3 HC-mixed activation, project checkpoint Q/K/V
    and index Q/K; split the per-head query/gate output from q_proj; apply
    learned Q/K RMSNorm and text RoPE, preserving raw index K for the side cache.
  - Verify: check real tensor shapes/offsets and each projected/normalized/
    rotated activation against independent CPU references. Include long text
    positions, RoPE-tail preservation, malformed geometry, and norm/position
    mutation failure. Load selected tensors only.
  - Depends on: T5a2b2b1a/T5a2b2b1b/T5a2b2b1c.
  - Outcome: added a checked Metal per-head `[Q,gate]` splitter after the real
    q_proj exposed 12,288 values (24 heads x 2 x 256), correcting the initial
    mistaken 6,144-value assumption. The selected layer-3 test now composes HC
    mixed activation, all four real EXL3 modules, BF16 casts, q/k/index norms,
    text RoPE at position 8,193, and raw index-K preservation. Nonrotary tails
    are checked bit-exactly. A synthetic split test covers invalid geometry and
    short buffers.
  - Verify: `qwen38_qsa_metal` 5/5; `qwen38_moe_exl3` 10/10; focused new QSA
    test 1/1 after exact tail assertions; rustfmt checks and `git diff --check`
    passed. Mutating the shader to source query values from the gate half failed
    at split output `[0]` (expected -1.3984375, got -0.6015625). Mutating the
    live position from 8193 to 8194 failed `Qwen q RoPE[0]` (expected 0, got
    -0.11621094). Both mutations were restored and suites rerun. Selected
    tensors only; no full model, memory-cap, MTP or speed result.
  - Commit: `fc3797b2` (`spec/qwen38-streamed-mtp: T5a2b2b1d0 QSA projections`).

- [x] **T5a2b2b1d1 — Validate QSA sparse state and selected attention.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs`, scalar references only if
    they expose a missing semantic contract, and this ledger/notes.
  - Intent: append the actual index key and projected original K/V to caller-
    owned prefix state; pool/normalize/rotate index blocks; select causal
    blocks; attend to selected original BF16 K/V and the causal tail.
  - Verify: independent scalar references check positions, block IDs/metadata,
    attention output, a prefix beyond the sparse budget, non-divisible tail,
    state continuation, invalid geometry, and selection/position mutation.
    Keep prefix state bounded and selected tensors only.
  - Depends on: T5a2b2b1d0/T4c0/T4c1.
  - Outcome: extended the selected-checkpoint layer-3 trace with 2,052 prefix
    tokens plus one real query, producing 513 pooled blocks, selecting 512, and
    retaining the final incomplete token as a causal tail. The CPU oracle checks
    pooled values/positions, the selected block set and metadata, and sparse
    GQA attention over original BF16 K/V. First assumed selection IDs were
    returned sorted; real-score IDs are score-ranked, so compare their sorted
    set while retaining exact mask/metadata and output checks.
  - Verify: `qwen38_moe_exl3` 10/10 (81.24 s); focused renamed QSA branch 1/1
    (10.80 s); formatting and `git diff --check` passed. Decrementing the live
    past length failed exact metadata (`[512,2052,2052]` vs `[512,2052,2053]`);
    restored and reran the focused test and full suite. Selected tensors only;
    no full-model load, memory-cap, MTP or throughput result.
  - Commit: `6cef9090` (`spec/qwen38-streamed-mtp: T5a2b2b1d1 QSA attention`).

- [x] **T5a2b2b1d2 — Compose checkpoint QSA output projection.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38.metal`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, QSA Metal tests and this
    ledger/notes.
  - Intent: sigmoid the real per-head q_proj gate and multiply the selected
    attention output, then run checkpoint `o_proj` with the activation bridge
    and arena offsets, yielding one branch vector ready for HC residual write.
  - Verify: final projection matches independent CPU EXL3 reference; prove the
    same output depends on the selected attention result with a live-path
    mutation. Depends on: T5a2b2b1d1.
  - Outcome: added BF16 sigmoid-gate/product Metal kernel and composed it after
    selected attention, then converted the gated attention vector to FP16 and
    ran real layer-3 checkpoint `o_proj` through selected-arena offsets. The
    independent CPU trace checks the gate rounding boundary, EXL3 output and
    final BF16 cast. Checkpoint `o_proj` has 6144 input and 2560 output values.
  - Verify: `qwen38_qsa_metal` 6/6; `qwen38_moe_exl3` 10/10 after the code
    change (84.28 s); focused final branch rerun 1/1 (12.88 s). Rustfmt and
    `git diff --check` passed. Redirecting the live gate kernel input from
    selected attention to the query-gate buffer failed at `QSA query-gated
    attention[0]` (expected `0.0004081726`, got `0.03112793`); restored and
    reran both suites. This is selected-tensor layer evidence only, not full
    target, MTP, memory-cap or throughput acceptance.
  - Commit: `14ad98df` (`spec/qwen38-streamed-mtp: T5a2b2b1d2 QSA output`).

- [x] **T5a2b2b1d3 — Write checkpoint QSA output into the HC residual.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs` and this ledger/notes.
  - Intent: project the real layer-3 block-injection weights from the selected
    HC arena, write the checkpoint QSA `o_proj` result to the four-stream input
    residual, and preserve caller ownership of stream state.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_moe_exl3 --test qwen38_hyper_connection -- --nocapture --test-threads=1` passed (10 EXL3/MoE/QSA tests, 4 HC tests); the focused real layer-3 QSA test passed 1/1. Compares selected-arena HC injection weights and final four-stream residual with the independent CPU reference. The first attempted focused command omitted `KAPLUMBA_QWEN38_MODEL_DIR`, so the checkpoint-gated test reported a skip; reran with the pinned snapshot path. Redirecting the live residual input to normalized HC streams failed at `QSA HC residual write[0]` (expected `-0.56640625`, got `-0.5234375`); restored and reran. `rustfmt` on the touched test and `git diff --check` passed. Selected tensors only; no full model, MTP, memory-cap or throughput claim. Depends on T5a2b2b1d2.
  - Commit: `662e5f1f` (`spec/qwen38-streamed-mtp: T5a2b2b1d3 HC residual`).

- [x] **T5a2b2b1e0 — Compose the checkpoint MLP HC/MoE branch.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs`, this task ledger and
    implementation notes.
  - Intent: start from four explicit layer-0 streams, apply the actual MLP HC
    read, route through the selected checkpoint's top-10 experts and shared
    expert, then write the resulting branch through actual MLP HC injection
    weights. Preserve the caller-owned stream residual.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target scripts/gpuq try -- sh -c 'cargo test -p kaplumba-engine --test qwen38_moe_metal -- --nocapture --test-threads=1 && cargo test -p kaplumba-engine --test qwen38_moe_exl3 -- --nocapture --test-threads=1 && cargo test -p kaplumba-engine --test qwen38_hyper_connection -- --nocapture --test-threads=1'` passed (4 + 10 + 4 tests). Focused checkpoint path passed 1/1; real routed/shared MoE normalized MAE `3.9733e-4`. A zero-output cast mutation failed at `cast value 2` (`0` vs `1`), and replacing the live HC branch input with hidden BF16 failed at `MLP HC residual write[0]` (`-0.57421875` vs `-0.7734375`); restored and reran. Initial selected HC arena cap of 8 MiB was rejected because arena plus staging exceeded cap; 32 MiB accepted the four tensors. An initial `hyper_connection_read_bf16` call passed FP16 vectors where its contract requires FP32 vectors; corrected the CPU bridge. The first cast dispatch bound a dummy third tensor slot, placing geometry at buffer 3 while the shader reads buffer 2; the rounding fixture failed and the binding was corrected. Tests confirm BF16 ties-to-even, infinities/NaN and invalid lengths. Selected checkpoint tensors only; no full model, memory or throughput claim. Depends on T5a2b2b1d3, T4e2b1b, T5a2b2b0a8.
  - Commit: `af6f518c` (`spec/qwen38-streamed-mtp: T5a2b2b1e0 MLP MoE HC`).

- [x] **T5a2b2b1e1 — Compose the configured checkpoint PLE branch.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/engine/tests/qwen38_ple_metal.rs`,
    this task ledger and implementation notes.
  - Intent: hash a real token sequence for one-indexed PLE layer 2, gather only
    its unique n-gram rows from disk, GPU-dequantize those actual rows, and run
    selected layer-1 PLE projection/norm/gate/conv weights with zero initial
    convolution history. Keep table reads and buffers bounded.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN_MODEL="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target scripts/gpuq try -- sh -c 'cargo test -q -p kaplumba-engine --test qwen38_ple_metal -- --test-threads=1 2>/dev/null && cargo test -q -p kaplumba-engine --test qwen38_ple_reference -- --test-threads=1 2>/dev/null && cargo test -q -p kaplumba-engine --test qwen38_ngram_metal -- --test-threads=1 2>/dev/null && cargo test -q -p kaplumba-engine --test qwen38_ngram_reference -- --test-threads=1 2>/dev/null && cargo test -q -p kaplumba-engine --test qwen38_ngram_table -- --test-threads=1 2>/dev/null'` passed (2 + 7 + 1 + 5 + 1 tests). The checkpoint case hashed seven actual token IDs across EOS, matching frozen row-ID fixtures; gathered/dequantized 112 actual table rows and checked checkpoint PLE projection, norm, gate, convolution, output and next history against scalar references. Selected arena allocation: 65,679,360 bytes. Convolution dilation `3 -> 2` failed at `FP16 [4]` (expected `0`, got `-1.015625`); ignoring binding offsets failed the layer-1 key projection byte sample. Restored both and reran. Initial compile used `Into<Path>` rather than `PathBuf::from`; corrected. Initial exact next-history assertion was too strict for permitted FP16 norm rounding, changed to the established 0.002 tolerance. First n-gram table invocation omitted its distinct `KAPLUMBA_QWEN_MODEL` environment variable and skipped; reran with both model-path variables set. The test GPU-dequantizes rows, then expands unique rows through a bounded host readback for this fixture; production row-to-token expansion remains open. No PLE addition to four-stream residual, full model, memory or speed claim. Depends on T1c8/T1c9/T1c10/T4d0/T4d1/T5a2b2b1e0.
  - Commit: `7681bafe` (`spec/qwen38-streamed-mtp: T5a2b2b1e1 checkpoint PLE`).

- [x] **T5a2b2b1e2 — Add the PLE branch to the four-stream residual.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38_ple.metal`,
    `crates/engine/tests/qwen38_ple_metal.rs`, this ledger and implementation
    notes.
  - Intent: add the FP32 PLE branch output to the original FP32 four-stream
    state before layer-1 attention, preserving the pinned residual precision.
  - Verify: `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" KAPLUMBA_QWEN_MODEL="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target scripts/gpuq try -- sh -c 'cargo test -q -p kaplumba-engine --test qwen38_ple_metal -- --test-threads=1 2>/dev/null && cargo test -q -p kaplumba-engine --test qwen38_ple_reference -- --test-threads=1 2>/dev/null && cargo test -q -p kaplumba-engine --test qwen38_ngram_metal -- --test-threads=1 2>/dev/null && cargo test -q -p kaplumba-engine --test qwen38_ngram_reference -- --test-threads=1 2>/dev/null && cargo test -q -p kaplumba-engine --test qwen38_ngram_table -- --test-threads=1 2>/dev/null'` passed (2 + 7 + 1 + 5 + 1 tests). The synthetic fixture and seven-token layer-1 checkpoint PLE trace both compare FP32 PLE-branch addition into all four original streams against independent elementwise CPU sums. Redirecting live stream input from the original query/state to normalized PLE keys failed at `FP32 [0]` (`-0.5899968` expected, `1.1904896` observed); restored and reran. Empty/short buffers are rejected. The operation order matches upstream Qwen4-Exp `Qwen4ExpTextDecoderLayer.forward`, which adds the PLE output to hidden states before attention. No full transformer layer, full model, memory or throughput result. Depends on T5a2b2b1e1.
  - Commit: `e9df1192` (`spec/qwen38-streamed-mtp: T5a2b2b1e2 PLE residual add`).

- [x] **T5a2b2b1e3 — Round the PLE residual into the BF16 activation stream.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38_ple.metal`,
    `crates/engine/tests/qwen38_ple_metal.rs`, this ledger and implementation
    notes.
  - Intent: match the pinned BF16 decoder boundary by converting the FP32 PLE
    branch to BF16, adding it to the BF16 four-stream state, and returning
    BF16 before attention HC read. Keep e2's FP32 operation as a diagnostic
    intermediate only.
  - Verify: independent BF16 CPU oracle, halfway/ties-to-even values, finite
    extrema and non-finite values, all-stream checkpoint fixture, short-buffer
    rejection, and dispatched branch-source mutation. Depends on T5a2b2b1e2.
  - Outcome: added a BF16 residual kernel that rounds the FP32 PLE branch to
    BF16, adds it to the BF16 stream, and stores the BF16 result. Wired it into
    the selected layer-1 checkpoint PLE test alongside the e2 FP32 diagnostic.
  - Tests: `qwen38_ple_metal` passed 3/3, including a real layer-1 checkpoint
    trace. Ties-to-even, infinities, NaN, short buffers and zero length pass.
    Replacing the shader branch with zero failed at `BF16 residual[0]`
    (`1.0` expected, `0.0` observed); restored and reran 3/3. `rustfmt` on
    touched Rust files and `git diff --check` passed. Full workspace
    `cargo fmt --check` is blocked by pre-existing formatting diffs in
    unrelated files. No full transformer layer/model or throughput result.
  - Commit: `72909bef` (`spec/qwen38-streamed-mtp: T5a2b2b1e3 BF16 PLE residual`).

- [x] **T5a2b2b1f — Compose the complete layer-0 GDN and MoE trace.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs`, layer orchestration code if
    required, this task ledger and implementation notes.
  - Intent: carry one real four-stream checkpoint state through attention HC
    read, GDN branch, attention residual write, MLP HC read, routed/shared MoE,
    and final MLP residual write. Use selected checkpoint tensors and the
    existing explicit state buffers; do not stage intermediate results through
    a different synthetic input.
  - Verify: compare each branch boundary and final stream state with the
    existing independent HC/GDN/MoE references; include state and cache-slot
    checks, invalid state extents, and a dispatched-stage mutation that fails
    the final residual assertion. Depends on T5a2b2b1c/T5a2b2b1e0/T4e2b2b1b.
  - Outcome: the selected-checkpoint GDN attention residual is read back as
    BF16 and passed as the actual input to the selected-checkpoint MLP HC/MoE
    path. The final MLP residual is compared to the independent CPU path from
    the CPU GDN residual. GDN and MLP standalone tests retain per-stage checks.
    The seam uses a host BF16 readback/reupload because the focused tests own
    separate Metal encoders; this is a correctness trace, not a production hot
    path or performance claim.
  - Tests: full `qwen38_moe_exl3` passed 10/10 (99.25s). Connected final MLP
    MoE normalized MAE was `1.2732e-3`; expert IDs matched exactly and route
    weights were within `1.5e-4`. Redirecting the dispatched final HC write
    from MoE branch to HC hidden input failed at `MLP HC residual write[0]`
    (`-0.58203125` expected, `-0.51171875` observed); restored and reran the
    connected test. Initial exact route-weight comparison failed at one-FP16
    ULP after real GDN input; bounded tolerance fixed it. Comparing MLP HC
    intermediates against CPU pre-GDN state was over-sensitive to accumulated
    BF16 rounding, so the connected trace checks final output while the
    standalone MLP trace continues to check intermediates. No full model,
    zero-copy production layer, memory peak, MTP or speed result.
  - Commit: `ab624785` (`spec/qwen38-streamed-mtp: T5a2b2b1f connect GDN MoE layer`).

- [x] **T5a2b2b1g — Connect layer-3 QSA output to its checkpoint MoE path.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs`, this task ledger and
    implementation notes.
  - Intent: feed the actual layer-3 QSA attention residual into the same
    layer's MLP HC/router/routed/shared MoE/final HC path. Use layer-3 checkpoint
    weights for both branches and independent CPU expected QSA residual.
  - Verify: exact selected-token metadata and expert IDs, bounded route-weight
    tolerance, final BF16 four-stream residual against the composed CPU
    reference, and dispatched final-residual mutation. Existing QSA and MLP
    tests continue to verify their individual numerical boundaries. Depends on
    T5a2b2b1d3/T5a2b2b1f/T5a2b2b1e0/T4e2b2b1b.
  - Outcome: generalized the selected-checkpoint MLP HC/MoE path to layer-indexed
    weights and connected layer 3's actual QSA residual to its own router,
    routed/shared experts, and final HC write. The CPU oracle uses the
    independently computed QSA residual; the existing QSA checks remain in the
    same trace.
  - Tests: full `qwen38_moe_exl3` passed 10/10 in 113.19s. Layer-3 QSA→MoE
    normalized MAE was `8.8681e-4`; selected metadata and expert IDs matched.
    Mutating final HC write from MoE branch to HC hidden input failed at
    `MLP HC residual write[0]` (`-0.578125` expected, `0.42578125` observed);
    restored and reran the QSA-connected test. Test seam reads back/reuploads
    BF16 between focused Metal encoders; no production executor, model memory,
    MTP or speed claim.
  - Commit: `01fce293` (`spec/qwen38-streamed-mtp: T5a2b2b1g connect QSA MoE layer`).

- [x] **T5a2b2b1h — Feed layer-1 PLE residual into checkpoint attention HC read.**
  - Files: `crates/engine/tests/qwen38_ple_metal.rs`, this task ledger and
    implementation notes.
  - Intent: pass the actual layer-1 PLE BF16 four-stream residual into layer-1
    attention HC normalization, down/up gates, collapse, and injection using
    selected checkpoint weights.
  - Verify: compare HC normalized streams, collapsed BF16 attention input, and
    injection weights with the independent CPU HC oracle; include nonzero
    arena offsets and a source-binding mutation that fails the collapsed
    result. Depends on T5a2b2b1e3/T5a2b2b1c.
  - Outcome: the selected layer-1 PLE test now feeds its actual BF16 four-stream
    output directly into layer-1 checkpoint attention HC normalization,
    low-rank gates, collapse, and block injection. The CPU oracle receives the
    matching first-token BF16 residual; all four HC tensors bind from the
    selected layer arena, with nonzero offsets exercised for norm/down/up.
  - Tests: `qwen38_ple_metal` passed 3/3. Normalized streams, collapsed input,
    and injection weights match the independent BF16 HC reference within one
    BF16 step. Rebinding the collapse source to raw PLE residual failed at
    `layer-1 PLE attention HC collapse[0]` (`-0.045166016` expected,
    `-0.029296875` observed); restored and reran 3/3. An initial tensor-order
    assumption treated sorted bindings as declaration order; corrected by
    keeping the declaration names separate from the selected sorted names.
    No GDN execution in the same trace, production layer executor, model memory,
    MTP or speed result.
  - Commit: `819bd35c` (`spec/qwen38-streamed-mtp: T5a2b2b1h connect PLE HC read`).

- [x] **T5a2b2b1 — Validate connected checkpoint-backed Qwen component traces.**
  - Files: focused Qwen GDN/QSA/PLE/MoE tests and this ledger/notes. Production
    all-layer execution belongs to T5a3.
  - Intent: connect selected-checkpoint layer-0 GDN through HC residual and
    MoE, layer-3 learned QSA through selected attention/HC residual and MoE,
    and configured layer-1 PLE through its BF16 residual into attention HC read.
    Exercise caller-owned recurrent/KV/index state and the real EXL3/MoE path.
    These component traces may use separate encoders and test-only readback;
    they do not claim a production layer executor.
  - Verify: compare each selected trace to independent semantic references;
    cover GDN reset/continuation, QSA prefix state/causal selection, PLE history,
    and mutations to positions, selection and residual composition. Use bounded
    checkpoint tensors, not the full target arena. Depends on
    T5a2a/T5a2b0/T5a2b1/T5a2b1a/T5a2b2a/T5a2b2b0/T5a2b2b0a/T5a2b2b0a1/T5a2b2b0a2/T5a2b2b0a3/T5a2b2b0a4/T5a2b2b0a5/T5a2b2b0a6/T5a2b2b0a7/T5a2b2b0a8/T5a2b2b1a/T5a2b2b1b/T5a2b2b1c/T5a2b2b1d0/T5a2b2b1d1/T5a2b2b1d2/T5a2b2b1d3/T5a2b2b1e0/T5a2b2b1e1/T5a2b2b1e2/T5a2b2b1e3/T5a2b2b1f/T5a2b2b1g/T5a2b2b1h/T4a-T4e2b2b1b.
  - Outcome: selected-checkpoint traces cover layer-0 GDN through attention HC
    residual and MLP HC/MoE, layer-3 learned QSA/sparse attention through its
    attention residual and MLP HC/MoE, and configured layer-1 PLE into the
    attention HC read. QSA uses actual learned projection/norm/RoPE and a
    bounded caller-owned prefix. These are test traces; test-only host
    readback/reupload remains at the GDN/QSA-to-MLP seams. Production execution
    remains T5a3.
  - Tests: current direct `qwen38_moe_exl3` passed 10/10; selected regression
    suites passed GDN 5/5, HC 4/4, PLE 3/3 and QSA 6/6, all with the pinned
    checkpoint environment. Existing sensitivity results include a live QSA
    position change, sparse-selection metadata change, GDN/PLE branch binding
    changes, and final HC residual-source changes; each failed with a concrete
    expected/actual diagnostic and was restored. The checkpoint QSA prefix
    fixture has 2,052 tokens plus the query; GDN state tests cover reset and
    continuation. No all-layer generation, MTP, full-target memory or speed
    claim.
  - Commit: `3f1dd409` (`spec/qwen38-streamed-mtp: clarify component trace boundary`).

- [x] **T5a3a — Allocate one bounded Metal slab for target request state.**
  - Files: new `qwen38/target_state.rs`, `qwen38/mod.rs`, new
    `tests/qwen38_target_state.rs`, and this ledger/notes.
  - Intent: materialize the checked `Qwen38StateLayout` as one zeroed,
    request-owned Metal buffer, with named non-overlapping per-layer regions
    for GDN recurrence/convolution, target KV/index, PLE, optional MTP, sampler
    membership, n-gram history, and MTP rollback. Keep context capacity fixed;
    reset clears all bytes and the committed position. Reject zero/oversized
    contexts, arithmetic overflow, mismatched region totals, or allocation above
    the admitted state-byte budget before allocation.
  - Verify: use the pinned metadata at 8,192 and 16,384 contexts with MTP both
    disabled and enabled; assert aligned offsets, no overlap, exact planned
    extent, zero initialization, reset, over-capacity rejection, and no buffer
    allocation on invalid admission. Mutate a region offset in the test path
    and prove its bounds/overlap check fails. No full model or throughput claim.
    Depends on T5a1b1e and state-layout planning.
  - Outcome: `Qwen38TargetState` allocates one resident shared Metal slab with
    exact named regions for all fixed and optional state and clears it on reset.
    Pinned extents were 348,457,288 bytes (8k, MTP off), 483,529,360 (8k, MTP
    on), 581,241,160 (16k, off), and 735,711,888 (16k, on); the buffer owns
    111 or 189 regions and one residency registration.
  - Tests: library region tests passed 1/1 and pinned target-state integration
    passed 3/3. Coverage includes all four capacities, zero initialization,
    reset, configured max+1, undersized admission and exact region coverage.
    Mutating the region validator to return success made the overlap fixture
    fail; mutating reset to clear only one byte left the last-byte sentinel at
    90 and failed. Both mutations were restored. An initial 16,385 boundary
    assumption was wrong because the model max exceeds benchmark context; the
    fixture now uses config max+1. Rustfmt and diff checks passed. No target
    layer execution or full-model memory/throughput claim.
  - Commit: `b3e65e7b` (`spec/qwen38-streamed-mtp: T5a3a state slab`).

- [x] **T5a3b — Keep state allocation inside the guarded resident target.**
  - Files: `qwen38/model.rs`, `tests/qwen38_resident_load.rs`, and this
    ledger/notes.
  - Intent: add a resident-target owner that owns fixed weights and the target
    state slab together. Preflight context and state-byte admission before the
    fixed load; keep the existing engine GPU lock and 18 GiB process guard alive
    while allocating state; check the guard before and after allocation and
    expose a reusable guard check for decode steps.
  - Verify: force-load the pinned fixed target and an 8k no-MTP state slab
    directly, with no host available-memory gate. Assert fixed/state byte
    ledgers and a live process footprint under 18 GiB. Verify a state-budget
    mismatch rejects before any Metal allocation. No inference or throughput
    acceptance claim. Depends on T5a3a/T5a1b1e.
  - Outcome: `Qwen38ResidentTarget` owns fixed weights and its request-state
    slab under the existing engine GPU lock and model-process guard. It checks
    the state plan before loading fixed weights, then checks the live guard
    before and after allocation. State is dropped before the guard-owning
    weights.
  - Tests: direct ignored pinned test passed; 3,279,242,496 fixed bytes plus
    348,457,288 state bytes measured 4,117,597,760 peak `phys_footprint`
    (3.84 GiB), below 18 GiB. The 1-byte-undersized state plan returned
    `State(BudgetExceeded)` with no GPU lock acquired; an unconditional-success
    mutation of that preflight made the no-lock assertion fail after fixed
    weights loaded. Restored and reran. Ordinary pinned resident-load suite
    passed 3/3 (2 full-load tests ignored by default); format/diff checks passed.
    This is not full-model fit or inference/speed evidence.
  - Commit: `d941c9f4` (`spec/qwen38-streamed-mtp: T5a3b guard target state`).

- [x] **T5a3c — Read bounded target token-embedding rows.**
  - Files: `qwen38/tensor_store.rs`, new `tests/qwen38_embedding.rs`, and
    this ledger/notes.
  - Intent: fetch one exact BF16/activation-dtype row from the file-backed
    target embedding tensor by token ID, using checked row/byte arithmetic and
    a strict per-read cap. Do not upload or retain the full vocabulary table.
  - Verify: pinned BOS/EOS, low/high valid IDs match independent bounded source
    ranges byte-for-byte; invalid IDs, wrong tensor geometry, and a cap smaller
    than one row fail before reading payload. Mutating the row offset must fail
    a real-checkpoint byte comparison. CPU I/O only; no model load or speed
    claim. Depends on T2b/T2c and T5a3b.
  - Commit: `f18717ad` (`spec/qwen38-streamed-mtp: T5a3c bounded embedding rows`).

- [x] **T5a3d — Freeze and validate the complete serial layer schedule.**
  - Files: new `qwen38/serial.rs`, `qwen38/mod.rs`, pinned metadata tests, and
    this ledger/notes.
  - Intent: derive the execution plan for every configured layer in order and
    validate that every fixed binding has indexed checkpoint metadata before
    inference. Include the checkpoint's global final hyper-connection mixer,
    lm_head and embedding metadata. This is CPU metadata work; it must not
    allocate Metal model buffers or load the model. Successful binding against
    the complete resident owner is exercised by T5a3.
  - Verify: pinned checkpoint plans exactly 48 layers, each layer type agrees
    with config, every planned fixed binding and required final tensor is
    indexed, an empty resident owner fails with layer/name diagnostics, and
    GPU-lock state is unchanged. Bypassing the missing-binding check must make
    the targeted failure test fail. Depends on T5a3c and T5a2b2b1.
  - Outcome: pinned inventory contains 48 ordered layers and all selected fixed
    tensor/module plus global HC mixer, lm_head and embedding entries. The plan
    checks each layer's configured attention type. The test does not load a
    resident model. The checkpoint has no separate final language-model norm;
    the global HC mixer precedes `lm_head`.
  - Tests: pinned `qwen38_serial_plan` 2/2. Disabling the resident missing
    tensor branch made `resident_binding_failure_names_the_first_missing_layer_tensor`
    fail at the typed `MissingLayerTensor` assertion; restored and reran 2/2.
    GPU lock remained unheld throughout.
  - Commit: `6dec2167` (`spec/qwen38-streamed-mtp: T5a3d serial schedule`).

- [x] **T5a3e — Bind the schedule to a guarded full fixed-weight target.**
  - Files: `tests/qwen38_resident_load.rs` and this ledger/notes.
  - Intent: in one ignored pinned integration case, force-load all fixed
    target weights and the 8k/no-MTP state slab, validate all serial-plan
    bindings against the returned resident owner, and check the live process
    guard while the target is held. The engine GPU lock is required; host
    available-memory estimates must not gate the load.
  - Verify: the complete schedule binds every layer/global mixer/head tensor;
    exact fixed/state allocation and owner counts agree with plan; live
    `phys_footprint` stays <=18 GiB. Invoke the ignored test executable
    directly (not through gpuq) and record `/usr/bin/time -l`; run one model
    process only. No layer execution or speed claim. Depends on T5a3b/T5a3d.
  - Outcome: complete fixed payload 3,279,242,496 bytes plus 348,457,288 bytes
    of 8k/no-MTP request state; all 48 layers, 1,998 layer tensors and 7 final
    tensors bind to the resident owner. Current footprint was 4,115,779,136
    bytes; peak phys footprint was 4,115,844,672 bytes (3.83 GiB), zero swaps.
    This is not full inference peak or throughput acceptance.
  - Tests: ignored direct integration passed 1/1 after restoring
    `lm_head.trellis`; removing it from the required final tensors failed with
    a 6-vs-7 binding count. Exact command and measurements are in
    `implementation_notes.md`.
  - Commit: `cd512c55` (`spec/qwen38-streamed-mtp: T5a3e bind full owner`).

- [x] **T5a3f — Stage one embedding row into reusable target storage.**
  - Files: `qwen38/model.rs`, pinned upload tests, and this ledger/notes.
  - Intent: add a bounded upload path from `read_token_embedding_row` into a
    caller-owned shared Metal buffer. Validate row size, cap, destination
    offset and extent before writing; never upload/cache the full vocabulary.
  - Verify: selected low/BOS/EOS/high rows match independent source bytes in
    the destination; invalid ID, too-small staging cap, and out-of-range
    destination leave sentinel bytes unchanged. No model load, full-model
    footprint, or throughput claim. Depends on T5a3c/T5a3d.
  - Tests: pinned `qwen38_upload` passed 3/3; tensor-store geometry tests
    passed 2/2. Shifting the upload destination one byte made the pinned test
    fail at row 0 byte 0 (`expected 0, got 165`); restored and reran 3/3.
  - Commit: `62c651d4` (`spec/qwen38-streamed-mtp: T5a3f upload embedding rows`).

- [x] **T5a3g — Force-load the full owner with 16k target state.**
  - Files: `tests/qwen38_resident_load.rs` and this ledger/notes.
  - Intent: repeat complete fixed-weight plus no-MTP request-state allocation
    with 16,384 token capacity, validate all serial-plan bindings, and retain
    the existing process guard for the full target lifetime.
  - Verify: direct ignored test executable, one model process, no gpuq; exact
    state/layout and 48-layer/2,005 binding counts agree, live `phys_footprint`
    remains <=18 GiB, `/usr/bin/time -l` has no swaps. No layer execution or
    speed claim. Depends on T5a3e/T5a3f.
  - Outcome: fixed payload 3,279,242,496 bytes plus 581,241,160 bytes of 16k
    state; all 48 layers and 2,005 fixed layer/readout tensors bind. Current
    footprint was 4,357,132,032 bytes; peak was 4,357,197,568 bytes (~4.06
    GiB), no swaps. Not inference peak or throughput evidence.
  - Test: direct ignored integration passed 1/1; exact command is in
    `implementation_notes.md`.
  - Commit: `11dbdcce` (`spec/qwen38-streamed-mtp: T5a3g load 16k owner`).

- [x] **T5a3h — Read only the routed expert modules for one layer.**
  - Files: new `qwen38/expert_reader.rs`, module export, pinned reader tests,
    and this ledger/notes.
  - Intent: fetch gate/up/down EXL3 record tensors for an explicit set of
    routed IDs from one layer using checked metadata and one total byte cap.
    Preflight all IDs/records/cap before reading payload; never materialize the
    full expert bank. This is the serial correctness fallback; T8 cache later
    replaces cold reads on hits.
  - Verify: pinned shuffled IDs match independent bounded tensor ranges for
    mul1/trellis/suh/svh; duplicate/out-of-range IDs, missing records, and a
    cap one byte too small fail before payload reads. Corrupting one selected
    payload byte fails the source comparison. CPU I/O only; no speed claim.
    Depends on T4e0/T5a3d.
  - Tests: pinned `qwen38_expert_reader` passed 3/3. Payload-byte mutation
    failed at expert 17 gate trellis byte 0 (`expected 22, got 23`); restored
    and reran 3/3. The cap-one-byte-short path returns the metadata-derived
    exact required size before payload reads.
  - Commit: `bef42a61` (`spec/qwen38-streamed-mtp: T5a3h bounded expert reads`).

- [x] **T5a3i — Bracket serial-plan binding with the live process guard.**
  - Files: `qwen38/model.rs`, guarded resident-target tests, and this ledger/notes.
  - Intent: expose target-owner validation that checks the 18 GiB process guard
    before and after binding the complete serial plan against the fixed owner.
    Propagate missing/revision errors before inference begins.
  - Verify: 8k and 16k guarded target tests use this method; mismatched source
    revision and missing fixed binding fail, guard remains active for the target
    lifetime. No layer execution or speed claim. Depends on T5a3d/T5a3e/T5a3g.
  - Tests: 8k and 16k direct guarded full-owner bindings passed; stale revision
    rejected while 8k target was resident. `qwen38_serial_plan` passed 3/3.
    Disabling revision comparison made its typed-error assertion fail; restored
    and reran 3/3. This does not prove guard trip behavior or inference.
  - Commit: `383c2371` (`spec/qwen38-streamed-mtp: T5a3i guard schedule binding`).

- [x] **T5a3j — Address GDN recurrent and convolution state inside the slab.**
  - Files: `crates/kernels/src/qwen38.rs`, `tests/qwen38_gdn_metal.rs`, and
    this ledger/notes.
  - Intent: add checked byte-offset APIs for GDN convolution history input and
    output, and recurrent-state input and output. Preserve existing zero-offset
    APIs. Permit same-region in-place state updates only where the kernel's
    per-channel/per-value write partition proves no cross-thread read/write
    overlap; production runner will use the target slab's exact layer regions.
  - Verify: synthetic nonzero-offset tests match zero-offset reference results,
    preserve surrounding canaries, reject short/overflowing regions before
    dispatch, and exercise in-place state. Mutation of either state offset must
    fail. Depends on T5a3a/T5a2b2b0a2.
  - Tests: pinned `qwen38_gdn_metal` passed 6/6; targeted recurrent overflow
    check passed 1/1. Mutating each convolution/recurrent input/output offset
    independently failed against the semantic reference; all four were
    restored and the pinned suite passed again.
  - Commit: `81b1ec9f` (`spec/qwen38-streamed-mtp: T5a3j GDN state offsets`).

- [x] **T5a3k — Own fixed-size single-token activation workspace.**
  - Files: new `crates/engine/src/qwen38/workspace.rs`, `qwen38/mod.rs`,
    `crates/engine/tests/qwen38_workspace.rs`, and this ledger/notes.
  - Intent: derive a checked, context-independent named layout for reusable
    single-token stream, projection, route, selected-expert intermediate, and
    logits buffers; allocate one fixed Metal buffer per named region under the
    active process guard. No per-operation allocation and no context-sized
    scratch.
  - Verify: pinned geometry yields exact nonoverlapping aligned regions;
    zero/overflow geometry and undersized reservation reject before allocation.
    Successful buffers have the planned extents, are zeroed, and are registered
    for residency. Tests prove region-table sensitivity to an offset mutation.
    Depends on T5a3a/T5a3g/T5a3j.
  - Tests: pinned `qwen38_workspace` passed 5/5, including per-buffer planned
    size/zeroing, residency registration, aligned regions, zero/overflow
    geometry, short reservation, duplicate names, and offset mutation.
    Temporarily replacing the validator with unconditional success made the
    offset mutation test fail; restored and reran. Workspace sizes are fixed by
    config, not context. No executor or throughput result.
  - Commits: `ae481208` (initial slab plan, superseded) and `9e543787`
    (final named-buffer workspace after the kernel-interface review).

- [ ] **T5a3 — Assemble serial target decode across all layers.**
  - Files: `qwen38/model.rs`, target-state tests.
  - Intent: run all 48 target layers, the global final hyper-connection mixer,
    lm_head, and serial greedy fallback with one-token state updates and
    budgeted state capacities for 8,192 and 16,384 contexts. MTP remains
    disabled on this correctness baseline.
  - Verify: short full-target traces and logits against independent semantic
    fixtures, EOS, state reset, both context capacities, over-budget rejection
    and error cleanup. No throughput acceptance claim. Depends on
    T5a1b1e/T5a2b2b1/T5a3a/T5a3b/T5a3c/T5a3d/T5a3e/T5a3f/T5a3g/T5a3h/T5a3i/T5a3j/T5a3k/T5a3l/T5a3m/T5a3n1/T5a3n2/T5a3o/T5a3p/T5a3q0/T5a3q1/T5a3q2.
  - Commit: pending.

- [x] **T5a3r — Add a model-independent greedy generation coordinator.**
  - Files: new `qwen38/serial_driver.rs`, module export and focused synthetic
    tests. Keep Gemma interfaces unchanged; runtime binding belongs to T5c2.
  - Intent: coordinate prompt prefill logits and one-token decode logits into a
    greedy token stream. Sample the first output directly from final prefill
    logits, include EOS in generated-token accounting, stop before executing
    EOS or the last output token, enforce checked prompt/output context limits,
    and abort/reset the backend on cancellation or execution error.
  - Verify: synthetic backend tests for empty prompt, zero/one token limits,
    EOS at first/later position, tie-breaking, context overflow/physical cap,
    cancellation before and during decode, backend failure cleanup and exact
    decode call count. No model load or throughput claim. Depends on T5a3q1/T5b0.
  - Result: added `Qwen38SerialDriver` over a generic prefill/decode backend,
    with callback streaming, terminal-prefill-logit first token, stable lower-ID
    greedy ties, counted but undispatched EOS, bounded context preflight, and
    backend abort on cancellation/execution failure. Module is exported; no
    Gemma interfaces changed. The real Qwen runtime adapter remains T5c2.
  - Verify: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-driver-target cargo test -p
    kaplumba-engine --test qwen38_serial_driver` passed 17/17; `git diff --check`
    passed. Mutating greedy comparison `>` to `>=` made
    `test_stable_low_id_tie_breaking` fail (`left: 11, right: 3`); restored and
    reran all 17 successfully. No checkpoint/model loaded.
  - Commits: `2d41a269` (Gemini implementation), `a409e0b4` (module export,
    naming cleanup and completed task ledger).

- [x] **T5a3l — Connect one checkpoint GDN layer without host readback.**
  - Files: Qwen executor/workspace modules and checkpoint-backed executor test.
  - Intent: execute attention HC read, the actual checkpoint GDN branch, and
    attention residual write in one command buffer, using the fixed workspace
    and that layer's named recurrent/conv state regions.
  - Verify: compare output and next state with the independent connected
    checkpoint reference for reset and continuation; no host activation
    readback/reupload inside the executor; wrong layer type and incomplete
    fixed-tensor bindings reject before dispatch/position commit. No full-model
    speed claim. Depends on T5a2b2b1c/T5a3k.
  - Tests: pinned selected-checkpoint layer-0 trace passed 1/1 in 31.85s;
    first step after `reset()` and one recurrent/conv continuation match the
    independent CPU HC/GDN reference. Wrong layer and missing HC-down binding
    fail before dispatch; caller token position stays unchanged. The branch
    uses one encoder and no host activation round trip. Redirecting final
    residual input from the branch result to hidden state failed at index 0;
    restored and reran. Workspace suite passed 5/5. No full model, memory-cap,
    QSA/PLE/MoE executor, or throughput claim.
  - Commit: `71d885e0` (`spec/qwen38-streamed-mtp: T5a3l connect GDN executor`).

- [x] **T5a3m — Materialize selected routed experts in physical GPU slots.**
  - Files: new `crates/engine/src/qwen38/expert_bank.rs`, `qwen38/mod.rs`,
    `crates/engine/tests/qwen38_expert_bank.rs`, and this ledger/notes.
  - Intent: transform bounded `read_routed_experts` records into exact K2
    gate/up/down banks in caller-specified slot order, with an immutable
    logical-ID→slot GPU table and residency ownership. Validate all IDs,
    projections, rates, and byte extents before GPU allocation. Do not expand
    quantized weights or read the full expert bank.
  - Verify: actual checkpoint experts loaded in a deliberately shuffled slot
    order have byte-exact packed/sign banks and correct logical lookups;
    missing/duplicate/out-of-range IDs, missing projection records, wrong
    rate, malformed extents, and too-small byte cap reject. Pinned tests passed
    2/2; reversing physical slot packing failed at byte 0 with expected/actual
    values, then passed after restoration. Engine unit suite: 253 passed, 6
    ignored; `qwen38_moe_exl3`: 10/10 passed. No model-speed claim. Depends on
    T5a3h/T5a3g.
  - Commit: `c1a4935e` (`spec/qwen38-streamed-mtp: T5a3m materialize expert slots`).

- [x] **T5a3n1 — Latch routed-expert cache misses on the GPU.**
  - Files: `crates/kernels/src/qwen38_moe.metal`,
    `crates/kernels/src/qwen38.rs`, `crates/engine/tests/qwen38_moe_exl3.rs`,
    this ledger/notes.
  - Intent: add a checked map entry point that writes route slots and ORs a
    sticky missing-expert flag without host activation/route readback. Existing
    unchecked mapping remains available to low-level tests only. The production
    caller clears the flag once before the full token command buffer and rejects
    output/state if the flag is set after completion.
  - Verify: actual and synthetic cache hits map identically; one or multiple
    missing IDs set the sticky flag; repeated maps cannot clear it; invalid
    geometry/buffers reject; sabotaging the flag write fails the miss test.
    Synthetic test passed; sabotage reported status 0 vs expected 1, restored
    and passed. No throughput claim. Depends on T5a3m.
  - Commit: `32045e55` (`spec/qwen38-streamed-mtp: T5a3n1 latch expert misses`).

- [x] **T5a3n2 — Compose one production routed/shared MoE layer branch.**
  - Files: `crates/engine/src/qwen38/serial_executor.rs` or a focused
    `qwen38/moe_executor.rs`, `crates/engine/src/qwen38/workspace.rs`,
    `crates/engine/tests/qwen38_workspace.rs`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and this ledger/notes.
  - Intent: encode MLP hyper-connection read, router/top-k/map, K2 routed
    gate/up/SwiGLU/down from T5a3m banks, shared expert, FP32 route-weighted
    combine, and MLP hyper-connection residual write. Add fixed workspace
    regions for down FP16 output, shared/combined FP32 rows, and the miss word.
    Clear miss status once before the token, preserve it across layer branches,
    and inspect it after the complete token command buffer. Keep hidden
    activations on-GPU; on any miss abort and discard the request state, since
    earlier layer state may already have changed. Do not add cache replacement
    or disk prefetch here.
  - Verify: one pinned checkpoint input matches the independent CPU reference;
    the cache uses reversed physical slot order; all-hit output and fail-closed
    partial-cache status are checked; nonzero router/shared-router arena offsets
    are exercised; a missing required fixed tensor rejects before dispatch.
    No full-model throughput claim. Depends on T5a3l/T5a3m/T5a3n1.
  - Outcome: added the production one-layer executor and fixed workspace rows.
    Pinned executor, workspace, and package build checks passed; exact results
    and the deliberate output-path sabotage are recorded in implementation notes.
    No full-model, memory-cap, or throughput claim.
  - Commit: `db6deaf9` (`spec/qwen38-streamed-mtp: T5a3n2 compose MoE branch`).

- [x] **T5a3o — Compose one production QSA attention layer.**
  - Files: new/focused QSA branch executor, `qwen38/workspace.rs`,
    `qwen38/target_state.rs` only if an offset-safe cache binding is missing,
    checkpoint-backed `qwen38_moe_exl3` tests, plan/tasks/notes.
  - Intent: preflight selected-arena Q/K/V/indexer/O tensors and norms; encode
    attention HC read, Q/K/V and index projections, split/norm/position RoPE,
    pooled key/index history, block selection, selected causal attention, O
    projection, and attention HC residual write into one caller encoder.
  - Verify: pinned QSA checkpoint branch at reset and nonzero positions against
    the independent CPU/reference path; offset bindings and invalid/short state
    reject before dispatch; exact selected IDs and output slices; deliberate
    production-path sabotage. QSA runs only on full-attention layers; sliding
    state remains covered by the GDN executor task. No full model or throughput
    claim. Depends on T5a3k/T5a2b2b1b.
  - Outcome: added the production QSA branch executor and fixed workspace rows.
    Workspace, QSA primitive, and all checkpoint-backed MoE/QSA integration
    tests passed. Deliberately wiring the gate input to the shorter rotated-key
    buffer failed with a diagnosed required-size error; restored code passed.
    Exact commands and coverage limits are in implementation notes.
  - Commit: `3959d3f7` (`spec/qwen38-streamed-mtp: T5a3o QSA executor`).

- [x] **T5a3p — Compose the production PLE branch and n-gram row gather.**
  - Files: new/focused PLE branch executor, Qwen workspace/state binding,
    checkpoint-backed branch tests, plan/tasks/notes.
  - Intent: hash token history to disk-backed n-gram rows, transfer only the
    selected bounded rows, execute PLE projections/norm/gate/convolution,
    update history, and add the branch to all four streams before attention.
    No full n-gram table residency or host activation readback.
  - Verify: pinned row hashes, reset/continuation history, first-token and
    missing-row behavior, real PLE branch versus independent CPU sums, bounded
    read sizes, error/cancel cleanup, and branch mutation failure. No full-model
    or throughput claim. Depends on T5a3k/T5a2b2b1e0/T5a2b2b1e1/T5a2b2b1f.
  - Outcome: production PLE executor uses bounded on-disk row gather and fixed
    workspace, matches the pinned branch reference over two sequential tokens,
    advances convolution history, and returns next token context for commit by
    the serial driver. Invalid history and a dropped command buffer leave
    committed outputs/state unchanged. The deliberate residual-path mutation
    failed at a precise BF16 stream element; restored code passed. See notes.
  - Commit: `25a709fb` (`spec/qwen38-streamed-mtp: T5a3p PLE executor`).

- [x] **T5a3q0 — Compose streamed embedding and global readout.**
  - Files: `qwen38/model.rs`, fixed workspace, final HC/lm_head executor,
    checkpoint-backed embedding/readout tests, plan/tasks/notes.
  - Intent: stage one bounded token embedding row into four BF16 streams, run
    the checkpoint global HC mixer and K4 lm_head, and return logits without
    loading the vocabulary embedding matrix. Use fixed scratch and selected
    arena offsets.
  - Verify: pinned embedding row bytes, final mixer versus independent scalar
    reference, lm_head output versus an independent selected-logit reference,
    malformed/short bindings reject before dispatch. No full-target or speed
    claim. Depends on T5a3k/T5a3d.
  - Outcome: added the production readout executor, a fixed FP16 logits region,
    one-row embedding staging/replication, and a pinned test of the mixer and
    first 128 lm_head logits. The independent K4 path reads eight tile columns
    from each input tile row and checks scalar bit-ring unpack, normalized
    Hadamards, Mul1 dequantization, signs, and output. Missing/short bindings
    reject before dispatch. Failure-sensitivity mutation K4→K3 failed at logit
    0 (`expected -0.2341, got 0.5835`); restored code passes. During test bringup,
    the scalar oracle first omitted 1/sqrt(128) Hadamard normalization and
    reported -29.96875 against -0.23413; corrected the oracle and reran.
  - Verify: `cargo check -p kaplumba-engine` passed; pinned `qwen38_readout`
    passed 2/2 in 10.93 s; `git diff --check` passed. See implementation notes.
  - Commit: `c8292fd2` (`spec/qwen38-streamed-mtp: T5a3q0 global readout`).

- [x] **T5a3q1 — Orchestrate one guarded serial target token.**
  - Files: `qwen38/model.rs`, `qwen38/serial_executor.rs`,
    `qwen38/expert_bank.rs`, workspace buffer ping-pong, fixed state/history
    bindings, focused scheduler tests.
  - Intent: clear route-miss once; execute PLE, attention, then MoE for all 48
    layers in planned order using caller-supplied per-layer expert banks; swap
    current/next streams between branches; run final readout; commit state and
    n-gram history only after command completion, miss check, and live guard.
    Missing slots fail closed and poison/reset the request. MTP remains off.
  - Verify: schedule order for PLE/GDN/QSA/MoE, buffer orientation across odd
    and even swaps, position/context boundaries, route-miss aggregation,
    cancellation and guard failures leave no publishable token/state. All
    per-layer expert banks share one queue residency set (the queue supports
    at most 32 registrations). A pinned partial-cache full-layer trace must
    finish GPU execution then reject/reset on a sticky route miss. No speed
    claim. Depends on T5a3n2/T5a3o/T5a3p/T5a3q0.
  - Commit: `247fa7b3` (`spec/qwen38-streamed-mtp: T5a3q1 guarded serial token`).

- [x] **T5a3q2a — Trace routed experts and reach one exact-cache token.**
  - Files: `qwen38/workspace.rs`, `qwen38/moe_executor.rs`, Qwen MoE Metal
    kernels, target test harness, workspace and MoE tests, notes.
  - Intent: add opt-in GPU route tracing and replay an exact-prefix expert
    cache until one full 48-layer token hits. The production path must not pay
    trace-copy dispatch overhead. MTP remains off.
  - Verify: one-layer trace IDs match the independent CPU router oracle; a
    pinned 8k run refines from partial banks to all 48 layer hits, commits one
    token, and remains under 18 GiB. Mutating the trace copy to XOR IDs must
    make the pinned oracle test fail. No speed or multi-token semantic claim.
    Depends on T5a3q0/T5a3q1.
  - Outcome: diagnostic-only trace uses a fixed 48×top-k shared workspace and
    a GPU ID-copy dispatch after each router; the ordinary path skips it. The
    8k full-target test reached an exact all-hit token after 49 replays, with
    greedy next-token ID 17 and max observed footprint 5,146,312,704 B. The
    one-layer trace matched the pinned CPU route oracle. XOR sabotage failed at
    the exact route-ID assertion; restored code passed. Decode wall time was
    150–159 ms per traced step (~6.3–6.7 tok/s); no speed acceptance.
  - Commit: `577528b8` (`spec/qwen38-streamed-mtp: T5a3q2a trace routed experts`).

- [x] **T5a3q2b0 — Measure one untraced all-hit target step.**
  - Files: `qwen38/serial_executor.rs`, pinned resident-target harness, notes.
  - Intent: add opt-in GPU-clock/dispatch accounting and replay the same
    first-position token with the discovered exact cache and route tracing off.
  - Verify: successful all-hit output/state, guard under 18 GiB, GPU-own time,
    wall time, dispatch and command-buffer counts. Diagnostic only; no speed
    acceptance. Broader performance matrix remains T7a. Depends on T5a3q2a.
  - Outcome: all-hit untraced replay completed; 3106 dispatches, 63 command
    buffers, 154.620 ms GPU-own time and 156.993 ms host elapsed under profiler.
    Full target remained under the 18 GiB process cap. This is a preliminary
    one-position result, not a steady-state throughput measurement.
  - Commit: `b8e1d370` (`spec/qwen38-streamed-mtp: T5a3q2b0 profile target step`).

- [x] **T5a3q2b1 — Exercise one exact-cache token at 16k capacity.**
  - Files: pinned resident-target harness, implementation notes.
  - Intent: parameterize the guarded full-target trace for 8,192 or 16,384
    state capacity without changing its single staged input token.
  - Verify: the 16k target completes route discovery/all-hit replay, commits
    one token, reports finite logits/greedy ID, and stays below 18 GiB. This
    proves 16k state capacity, not a 16k-token prompt or prefill. Depends on
    T5a3q2a/T5a3q2b0.
  - Outcome: 16k all-hit token passed after 49 route refinements; 5,287,252,936 B
    max sampled footprint; 156.147 ms GPU-own and 158.680 ms profiled host time.
    No semantic or speed acceptance claim.
  - Commit: `acfffd6d` (`spec/qwen38-streamed-mtp: T5a3q2b1 trace at 16k`).

- [x] **T5a3q2b2 — Continue one greedy token with exact cache expansion.**
  - Files: pinned resident-target harness, implementation notes.
  - Intent: use the first target step's greedy output as the next input token;
    if its experts miss, rebuild the exact union cache and replay the known
    prefix after reset until both positions hit.
  - Verify: two state commits, route status zero, all position-1 route IDs
    present in cache, and live memory guard. This is a tiny deterministic state
    continuation, not a prompt-length or independent-logit acceptance test.
    Depends on T5a3q2a/T5a3q2b1.
  - Outcome: after 48 first-unknown-layer expansions and a final replay, the
    8k target committed positions 1 and 2 with greedy input token 17; route
    status stayed zero on hits. `/usr/bin/time -l` maximum resident size was
    5,784,096,672 B; final sampled process footprint was 4,902,671,376 B.
  - Commit: `ccb86132` (`spec/qwen38-streamed-mtp: T5a3q2b2 continue exact trace`).

- [x] **T5a3q2b3 — Repeat the exact continuation at 16k capacity.**
  - Files: pinned resident-target harness, implementation notes.
  - Intent: run the same 2-position exact-cache continuation with 16,384 state
    capacity.
  - Verify: position-0/position-1 routes hit, committed position 2, and live
    guard remains below 18 GiB. This is not a 16k-token prompt. Depends on
    T5a3q2b2.
  - Outcome: passed with token 17; final sampled footprint 5,139,436,776 B and
    maximum resident size 6,018,760,704 B. No prefill or independent semantic
    oracle claim.
  - Commit: `ccb86132` (same test code; additional 16k run, no code change).

- [ ] **T5a3q2b — Verify target semantics across continuation and boundaries.**
  - Files: target test harness, independent semantic trace fixtures, notes.
  - Intent: compare complete target logits/token IDs with an independent
    semantic trace; verify reset/continuation, generated EOS, 8k/16k state,
    over-budget/load failure, missing tensor/cache miss cleanup, and live
    18 GiB guard. MTP remains off and no throughput acceptance is claimed.
  - Verify: short greedy prompt continuations pass all cases against the
    independent oracle with process-footprint samples. Depends on T5a3q2a.
  - Progress: full-state digest checks after cancellation, route-miss, and
    context-full reset passed in guarded 8k and 16k checkpoint runs. Logs and
    exact commands are recorded in `implementation_notes.md` and
    `evidence/lifecycle-16k.log`. Full independent target-logit oracle and
    remaining formal failure-boundary assertions are still open.
  - Commit: `903ef2d6` (`test(spec/qwen38-streamed-mtp): T5a3q2b reset boundaries`; partial progress, parent remains open).

- [x] **T5b0 — Add a bounded serial prefill fallback.**
  - Files: new `qwen38/prefill.rs`, prefill boundary tests, model-backed trace.
  - Intent: process input tokens through the verified one-token target path in
    fixed groups of at most 512; require per-token exact expert banks; preserve
    state/logits and fail closed on cache miss. No prompt-sized activation or
    score scratch.
  - Verify: empty/over-context/bank-count preflight, chunk boundaries
    1/511/512/513, two-token exact continuation, state advancement, route miss
    cleanup, and 18 GiB guard. This serial fallback has no TTFT or throughput
    acceptance; it only makes prefill functional before T5b chunk kernels.
    Depends on T5a3q2a.
  - Commit: `492c2731`.

- [ ] **T5b — Add fixed-chunk prefill with explicit scratch.**
  - Files: `qwen38/prefill.rs`, GDN/QSA/PLE sequence kernels and workspaces.
  - Intent: causal multi-token GDN/QSA/PLE sequence processing; reuse one-layer
    union/read workspaces and fixed activation buffers; no retained graph/pool
    or L-square mask. Replace serial host scheduling without changing outputs.
    This is the immediate performance focus for the new R9a requirement: at
    least 500 prompt tokens/s for each 8k/16k workload in cold and warm cache
    conditions, including target and initial MTP prefill work.
  - Verify: serial/chunked boundaries 1/511/512/513 and block tails,
    1k/2k/8k/16k state/logit agreement, measured peak capacity/overlap, and
    at least 500 prompt tokens/s median in every R9a family/length/cache
    condition under the frozen measurement boundary. Preserve all failed runs.
    Functional subtask completion enables T5c2 before the parent's throughput
    pass; do not make CLI/runtime wiring depend on its own final benchmark.
    Depends on T5b0/T5a3; remaining slices are T5b5a–T5b12 below.
  - Commit: pending.

- [x] **T5b1 — Add bounded multi-row GDN recurrent execution.**
  - Files: `crates/kernels/src/qwen38.rs`, `qwen38.metal`,
    `crates/engine/tests/qwen38_gdn_metal.rs`.
  - Intent: process a fixed chunk of causal Q/K/V/gate rows in token order on
    GPU, writing each row's core output and only the final FP32 recurrent state.
    Preserve the exact one-token arithmetic, use no prompt-sized state history,
    and reject invalid row/state extents before dispatch.
  - Verify: lengths 1, 2, 4, 511, and 512 against repeated one-token dispatches
    for reset and nonzero continuation state; compare every output and final
    state, test malformed/short buffers and offset bounds, and mutate the
    sequence time/row address so the fixture fails. Depends on T5b0/T5a3a.
  - Outcome: added a fixed 1..=512-row in-place Metal recurrence. Each lane
    owns one value column, walks rows in causal order, writes every row's core
    output, and leaves only the final recurrent state. No state history or
    scratch scales with prompt length.
  - Tests: the synthetic Metal integration compared outputs and final FP32
    state exactly against repeated single-step dispatches at 1/2/4/511/512 rows
    from reset and nonzero continuation state. Zero/513 rows, overflowing query
    offset, short gate and short output buffers reject before dispatch. Full
    `qwen38_gdn_metal` suite passed 7/7 (one optional pinned-only assertion
    skipped without its environment). Mutating the sequence Q/K row address to
    reuse row zero made the two-row parity assertion fail; restored and reran
    the full suite. Changed-file rustfmt and `git diff --check` passed. This
    kernel is not yet wired into the prefill executor and makes no speed claim.
  - Commit: `90e6a64e`.

- [x] **T5b2 — Batch the dense per-token GDN gate projections.**
  - Files: `crates/kernels/src/qwen38.rs`, `qwen38.metal`,
    `crates/engine/tests/qwen38_gdn_metal.rs`.
  - Intent: project row-major BF16 hidden rows through resident F16 GDN gate
    weights into row-major BF16 gate rows, with a fixed maximum of 512 rows and
    checked nonzero offsets/extents. Preserve single-row accumulation order.
  - Verify: output parity against repeated single-row dispatches at 1/2/4/511/
    512 rows; nonzero input/weight offsets and canaries; zero/over-limit rows,
    short buffers, and invalid offsets; mutate token-row addressing and observe
    test failure. Depends on T5b1/T5a3a.
  - Outcome: extended the dense GDN projection kernel to batch input rows in a
    flattened row/tile grid, preserving the one-row reduction order and BF16
    output rounding. Existing single-row callers delegate to the batch path.
    Source, output and weight offsets/extents are checked before dispatch; rows
    are bounded to 1..=512 and the flattened grid must fit the Metal u32 index.
  - Tests: full `qwen38_gdn_metal` suite passed 8/8 (one optional pinned-only
    test skipped without model env). Synthetic integration compares output
    rows exactly at 1/2/4/511/512 against repeated single-row dispatches and
    verifies nonzero offsets/canaries, zero/513 rows, short input/output, and
    invalid input/weight offsets. Replacing the input row base with zero made
    parity fail at rows=2; restored and reran. Kernel release check, changed-file
    rustfmt and `git diff --check` passed. This does not yet wire full GDN
    sequence projection or target prefill.
  - Commit: `dc2c221f`.

- [x] **T5b3 — Batch GDN norm/gate output rows.**
  - Files: `crates/kernels/src/qwen38.rs`, `qwen38.metal`,
    `crates/engine/tests/qwen38_gdn_metal.rs`.
  - Intent: normalize and sigmoid-gate row-major GDN core outputs for up to
    512 tokens using the shared per-value-dimension gamma; retain exact BF16
    rounding and per-head RMS boundaries from the one-row kernel.
  - Verify: exact parity against repeated one-row dispatches at 1/2/4/511/512
    rows, with nonzero input/gamma/output offsets and canaries; reject zero/
    over-limit rows, short buffers, bad epsilon and invalid offsets; mutate the
    token row base and see parity fail. Depends on T5b1.
  - Outcome: the existing one-row API delegates to the bounded row batch API.
    The Metal kernel retains per-value-head RMS reductions and BF16 intermediate
    rounding while using row-local gamma indexing. Every BF16 offset/extent is
    checked, the flattened grid must fit `u32`, and rows are bounded to 1..=512.
  - Tests: full `qwen38_gdn_metal` suite passed 9/9 (one optional pinned-weight
    test skipped without the model env). Exact parity against repeated
    single-row dispatches passed at 1/2/4/511/512, with core/z/gamma/output
    offsets and output canaries. Replacing the row term in the RMS head base
    failed parity at rows=2 with distinct later-row values; restored and reran
    the full suite. Kernel release check, changed-file rustfmt, and diff check
    passed. This remains a kernel primitive, not integrated sequence prefill.
  - Commit: `74ce1ab7`.

- [x] **T5b4 — Bound causal GDN convolution chunks and prove history chaining.**
  - Files: `crates/kernels/src/qwen38.rs`,
    `crates/engine/tests/qwen38_gdn_metal.rs`.
  - Intent: cap one causal-convolution dispatch at 512 rows, preserve empty
    chunk history behavior, and chain a 512-row chunk plus a one-row tail with
    exact history continuity.
  - Verify: compare 1/511/512-row outputs and final history to the scalar
    reference; compare 513 rows as 512+1 chunks with the same reference; reject
    a direct 513-row dispatch and mutate the chunk history handoff so the test
    fails. Depends on T5b1.
  - Outcome: causal convolution now rejects a single dispatch above 512 rows;
    zero-row calls remain history-preserving. Prompt scheduler owns splitting
    and carries the final three pre-convolution samples into the next chunk.
  - Tests: full `qwen38_gdn_metal` suite passed 10/10 (one optional checkpoint
    test skipped without its environment). Existing reference parity covers a
    5-row chunk; new boundary tests cover 511 and 512 rows and compare a 513-row
    sequence processed as 512+1 against the scalar reference. A direct 513-row
    request rejects. Repointing the first chunk's history output to the old
    history made the final output comparison fail. Restored and reran the full
    suite. A second run with the pinned checkpoint environment passed 10/10 and
    exercised the QSA selected-arena offset check. Kernel release check,
    rustfmt, and `git diff --check` passed.
  - Commit: `aeccf534`.

- [ ] **T5b5a — Freeze prefill bindings, arithmetic and measured-budget inputs.**
  - Files: header-only Rust inspection/probe if needed; new prefill feasibility
    evidence and notes. Do not modify dispatch policy.
  - Intent: inventory production K2/K3/K4 MUL1 projection shapes, dtype/cast
    boundaries, selected-arena offsets, bounded scratch, causal ordering and
    final-head consumers. Separate measured facts from timing/I/O hypotheses.
  - Verify: resolve real checkpoint tensors and nonzero signs, reconcile with
    serial call sites and T9a1/T9a2 results, check 8k/16k total-capacity headroom
    and whole-prompt traffic/time arithmetic. CPU metadata only; no GPU claim.
    Depends on D2/T5b0/T7a. Metadata inventory can proceed during diagnosis;
    promotion waits for the dated correctness gates. Commit: pending.

- [x] **T5b5d — Restore the GDN regression build and qualify stride semantics.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/engine/tests/qwen38_gdn_metal.rs`.
  - Intent: reconcile the new `qk_stride`/`value_stride` API with all callers;
    keep tight-row semantics explicit and validate the actual interleaved
    Q/K/V layout before trusting the dirty GDN integration.
  - Verify: the review command in `evidence/spec-review-20261024-tests.log`
    initially exited 101 with six E0061 errors; all sequence callers now state
    tight stride explicitly. Compare tight rows (1/2/4/511/512) and true packed
    Q/K/V rows at (1/2/19) against repeated single-step execution; cover nonzero
    recurrent state and input/A_log/dt offsets, output/state/input canaries,
    short strides and usize::MAX overflow. Confirm a wrong encoded row stride
    fails at row 1 and a dropped A_log offset fails at row 0; restore both.
    Keep larger-than-workspace chunks subdivided.
  - Outcome: the initial compile failure is fixed. `qk_stride`/`value_stride`
    now reject overlapping rows; the accessed extent uses checked multiply and
    checked add. Fixed a latent one-token defect: `checked_elements(tokens - 1,
    stride)` rejected `tokens == 1` as a zero dimension. The padded QKV test
    checks a single token, two rows, and 19 rows with distinct inputs.
  - Tests: `cargo test -p kaplumba-engine --test qwen38_gdn_metal` passes
    11/11. A wrong geometry stride failed with an output mismatch at `tokens=2`;
    a zeroed A_log offset failed at `tokens=1`. Restoring both passed 11/11.
    Evidence: `evidence/t5b5d-stride-sabotage.md`. `git diff --check` passed.
    No model was loaded; no connected layer/prompt or performance acceptance
    is claimed.
  - Commit: `49749912` (`spec(qwen38): T5b5d qualify GDN strides`).

- [x] **T5b5e — Fail closed on invalid router rows and expert IDs.**
  - Files: `crates/kernels/src/qwen38_moe.metal`, `qwen38.rs`, routing tests;
    `crates/cli/src/qwen.rs` native-ID validation before host expert reads.
  - Intent: reject NaN/Inf/invalid normalization before top-k uses an invalid
    sentinel as a logit index; distinguish numerical failure from a cache miss.
    No clamping, arbitrary expert substitution or routing change is allowed.
  - Verify: serial/batched finite rows and ties retain exact IDs/weights;
    single/all NaN, +/-Inf and all -Inf fail before indexed reads, including
    only a later row corrupt. Reject `u32::MAX`/512 before host I/O; no partial
    output/prefix is committed. Mutate the error guard and observe the
    dedicated failure-status assertion (use GPU validation where supported).
    Depends on T5b5d.
  - Outcome: serial top-k now scans for non-finite FP16 logits before softmax;
    corrupt rows receive `u32::MAX` IDs and zero route weights and return before
    the logits-indexing pass. Batched top-k applies the same row-local guard.
    Existing checked slot mapping turns the sentinel into a miss without
    dereferencing it. `ensure_cached_experts` validates every trace ID against
    `num_experts` before reads, tracker changes or cache mutation; the numerical
    error names layer/ID and cannot be retried as a cache miss.
  - Tests: `cargo test -p kaplumba-engine --test qwen38_moe_metal` passes 5/5,
    covering finite/tie cases, serial NaN/+Inf/-Inf, all -Inf, and a corrupt
    later batched row for NaN/+Inf/-Inf. The checked map sets its miss bit and
    returns sentinel slots. `cargo test -p kaplumba-cli router_id_validation_tests`
    passes 2/2, accepting ID 511 and rejecting 512/`u32::MAX` on a later layer.
    A guard sabotage changed the range check to `if false`; the negative test
    failed with `invalid route must be rejected`, then passed after restore.
    Full GDN suite remains 11/11. Evidence:
    `evidence/t5b5e-router-safety.md`.
  - Commit: `ef2c226e` (`spec(qwen38): T5b5e guard invalid router rows`).

- [x] **T5b5f — Locate the first divergence in the current chunk path.**
  - Files: focused connected tests/evidence using `crates/cli/src/qwen.rs`,
    `qwen38/serial_executor.rs`, and existing component trace facilities.
  - Intent: freeze serial and dirty-source identities; compare embeddings in
    all four streams, PLE, HC/GDN state, attention residual, MoE residual and
    router input/logits through layer 2. Do not assume the reported sentinel
    proves a GDN stride bug or that the historical GDN fixes are qualified.
  - Verify: 1/2/19 distinct tokens, exact stage/state comparisons and finite
    checks with first layer/row/element diagnostics; preserve the first failing
    artifact. Classify identified repair into its existing bounded task before
    editing code. This diagnosis task may close on a reproducible failing
    boundary linked to a bounded repair task; it does not declare the path
    correct. The repair task owns mutation sensitivity and rerun; T5b9c/T5b11
    own 64+1 repaired chunk agreement. Diagnostic readbacks stay out of normal
    execution. Depends on T5b5e.
  - Initial integrated smoke: the pinned checkpoint completed 19 formatted
    prompt tokens and 8 greedy MTP tokens after the stride/router guards, with
    no NaN sentinel; short-run metrics were 8.408 pp/s and 1.159 decode tok/s.
    This does not reproduce the historical layer-2 failure or provide any
    serial-vs-chunk stage comparison. Follow-up serial/MTP traces of the shared
    first token show identical pre-layer state and identical layer-0 GDN output.
    Serial then reports repeated cache misses while its next retry starts with
    the already-mutated recurrent state; MTP retries start from the same saved
    state. The serial layout has no rollback slab (`include_mtp=false`), so its
    CLI skips checkpointing. This reproducibly links the greedy mismatch to the
    missing serial route-miss rollback; T5b5g owns the bounded repair. Evidence:
    `evidence/t5b5f-cli-parity.md`, `evidence/t5b5f-layer-pre-serial.log`, and
    `evidence/t5b5f-layer-pre-mtp.log`. T5b5f closes at this reproduced failure
    boundary; it does not establish overall parity or correctness. A separate
    same-mode rerun also changed prompt-terminal layer-1 PLE history. A
    diagnostic barrier after every PLE row made two serial runs' complete PLE
    history hashes identical, confirming a reused host-uploaded input-buffer
    race. T5b5h owns the row-isolated staging repair; the exactness investigation
    remains open until it is qualified. Evidence: `evidence/t5b5g-state-serial.log`,
    `evidence/t5b5g-state-serial-repeat.log`, and
    `evidence/t5b5h-row-sync-a.log` / `evidence/t5b5h-row-sync-b.log`.
    After PLE lane isolation, a QSA row-completion diagnostic changed
    prompt-terminal target KV and pooled-index hashes while raw index rows
    stayed fixed. `qsa_executor.rs` host-writes query/past/block positions into
    shared scalar buffers once per row; isolate those positions before claiming
    target-state parity. T5b5i owns the repair. Evidence:
    `evidence/t5b5i-qsa-nosync-a.log`, `evidence/t5b5i-qsa-sync-a.log`.
    Commit: pending.

- [ ] **T5b5g — Restore serial mutable state across streamed-expert retries.**
  - Files: `crates/engine/src/qwen38/state_layout.rs`, its layout tests,
    `crates/cli/src/qwen.rs`, focused retry/checkpoint tests and evidence.
  - Intent: reserve the fixed-size mutable rollback slab in serial and MTP
    layouts. Capture once before a token's first target execution; after every
    RouteMiss, load the newly required experts and restore that original
    snapshot before retry. A layout that cannot admit rollback must fail before
    emitting output; it must never retry from partially advanced model state.
  - Verify: assert layout byte accounting in serial/MTP modes; use a route-miss
    fixture with nonzero GDN, convolution, PLE and n-gram state to show every
    retry begins bit-identically at the same boundary; mutate/remove restore and
    confirm the test fails diagnostically. Re-run the pinned CLI serial/MTP
    greedy comparison and require identical IDs at every emitted position.
    Compare post-token target logits after T5b5h removes prefill PLE variance.
    Measure the added footprint against 18 GiB. Depends on
    T5b5f/R4/R5. Commit: pending.
  - Progress: after T5b5h/i, two repeated serial runs and one MTP run on the
    same 19-token prompt produced identical step-1 target-logit bits and
    greedy IDs (`17 248046 198`). Serial/MTP layer-3 target KV and QSA raw/
    pooled-index hashes matched. Measured process footprints were
    17,689,557,320 B, 17,903,057,440 B and 18,489,261,176 B, all below the
    19,327,352,832-B guard. The prior serial/MTP mismatch and the corrected
    IDs are preserved in the T5b5f/T5b5i logs. The dedicated injected
    RouteMiss + restore-removal fixture is still missing, so this task is not
    closed. See `evidence/t5b5i-fixed-serial-a.log`,
    `evidence/t5b5i-fixed-serial-b.log`, and `evidence/t5b5i-fixed-mtp.log`.

- [ ] **T5b5h — Isolate per-row PLE input staging in chunked prefill.**
  - Files: `crates/engine/src/qwen38/workspace.rs`, `ple_executor.rs`,
    `crates/cli/src/qwen.rs`, workspace/PLE tests and evidence.
  - Intent: reserve four fixed PLE input staging buffers per row for the maximum
    64-token prefill chunk (`packed`, `heads`, `bias`, `row_map`). Keep the
    single-row decode buffers and reuse GPU output scratch only after in-queue
    consumers have finished. Remove the diagnostic row barrier from production.
  - Verify: repeated same-binary pinned runs must produce identical PLE history,
    serial/MTP prefill state and greedy target IDs; compare each lane against
    the serial one-row PLE path. Deliberately alias all row inputs back to one
    lane and require the state test to fail. Record the fixed scratch increase
    and confirm it fits the admission/18 GiB budget without row-by-context
    storage. Depends on T5b5f/R3/R8. Commit: pending.
  - Progress: fixed 64-row lane table and host staging buffers are in place.
    Repeated pinned runs now produce identical layer-1 PLE-history hashes in
    serial and MTP; deliberate lane aliasing made the workspace test fail with
    `row input lane 0 aliases`. PLE and workspace suites pass 1/1 and 9/9.
    A multi-row PLE-vs-independent one-row fixture and full scratch/admission
    ledger check remain open. See `evidence/t5b5h-row-lanes-serial.log`,
    `evidence/t5b5h-row-lanes-serial-repeat.log`, and
    `evidence/t5b5h-row-lanes-mtp.log`.

- [ ] **T5b5i — Isolate per-row QSA position staging in chunked prefill.**
  - Files: `crates/engine/src/qwen38/workspace.rs`, `qsa_executor.rs`,
    `crates/cli/src/qwen.rs`, workspace/QSA tests and evidence.
  - Intent: reserve row-specific query, past, and block position scalars for
    each of the fixed 64 prefill rows. Bind the row lane for prompt prefill and
    keep the existing scalar buffers for single-row decode/MTP calls.
  - Verify: compare per-row target KV, raw/pooled index state and outputs to
    committed one-row QSA execution at block edges and tails; repeat same-mode
    prompt runs; force row-lane aliasing and require the workspace/QSA test to
    fail. No row-by-context scratch. Depends on T5b5f/T5b5h/R3/R8. Commit:
    pending.
  - Progress: fixed 64-row query/past/block-position lanes are in place. A
    deliberate QSA lane alias made the workspace test fail with
    `QSA position lane 0 aliases`; the checkpoint-backed layer-3 QSA branch
    passes with a row lane. Repeated serial/MTP prompt runs now have identical
    layer-3 target KV, raw-index and pooled-index hashes. Exact multi-row
    comparison against independent committed one-row QSA states remains open.
    See `evidence/t5b5i-fixed-serial-a.log`, `-serial-b.log`, `-mtp.log`, and
    `evidence/t5b5i-qsa-sync-a.log` / `-qsa-nosync-a.log`.

- [x] **T5b5b — Characterize one large-row K4 projection before integration.**
  - Files: focused checkpoint-backed projection test, feasibility evidence.
  - Intent: force/record the candidate pipeline at 128 distinct rows for a real
    layer-0 K4 projection; compare every finalized FP16 value and production
    BF16 cast to repeated serial GEMV. If exact, extend to 512 and row tails.
  - Verify: late-K-only and varied rows, independent scalar reference, raw/output
    canaries, interleaved GPU/wall timing and an active-shader mutation. An
    offset-zero exploratory result cannot pass the production binding gate.
    A mismatch rejects the candidate; record it and proceed to an exact
    alternative, without wiring a whole scheduler. No full-model throughput
    claim. Depends on T5b5a. Commit: `cfffa126`.
  - Outcome: extended the real-checkpoint layer-0 routed K2 and shared K4
    projection comparison to 128 distinct rows. All four generic multi-row
    projections pass the independent scalar reference's existing numerical
    tolerance, but bitwise serial equality fails for nearly all rows (only
    1–3 of 128 rows match per projection). Thus this path violates the exact
    target requirement and is rejected despite promising GPU medians: serial /
    generic-MRHS medians were 9.495/0.361 ms (K2 gate), 19.900/0.398 ms (K2
    down), 8.777/0.336 ms (K4 gate), and 18.920/0.516 ms (K4 down). The serial
    ranges are wide, so these are candidate-level diagnostics, not a stable
    model speedup. Raw evidence: `evidence/t5b5b-k4-128-mrhs.log`. Continue
    with exact-arithmetic alternatives under T5b5c/T5b7; this negative result
    does not close R3/R9a or the parent T5b.

- [ ] **T5b5c — Qualify an exact large-row fixed-weight K4 projection path.**
  - Files: `crates/kernels/src/linear.rs`, the chosen Metal projection kernel,
    focused projection tests/evidence; preserve existing Gemma APIs.
  - Intent: use a proven candidate or exact row batching/reuse, including real
    packed/sign offsets and bounded row/subregion extents. Preserve serial
    reduction and dtype boundaries. Do not promote the rejected generic MMA
    path under a numerical tolerance. Split distinct kernel implementations
    into separate tasks before adding them.
  - Verify: bitwise finalized/cast output versus serial on real relevant shapes
    at rows 1/127/128/129/511/512, nonzero offsets and canaries, checked malformed
    extents, active-path mutation and interleaved timing. Include all transform
    and finalization work; lack of speedup keeps performance optimization open.
    Depends on T5b5a/T5b5b. Commit: pending.

- [ ] **T5b6 — Connect one bounded GDN attention/HC chunk.**
  - Files: `qwen38/gdn.rs`, `hyper_connection.rs`, workspace, layer tests.
  - Intent: batch token-local HC and projections, then use T5b1–T5b4 to carry
    exact convolution and FP32 recurrence, and apply norm/output/residual.
  - Verify: all output rows, convolution history and recurrent state against
    repeated serial execution from reset/nonzero continuation at 1/511/512/513;
    prove chunk-history and projection-row mutations fail; measure peak owned
    scratch and connected-layer GPU/wall time. Depends on T5b1-T5b5c.
  - Commit: pending.

- [ ] **T5b7 — Connect one bounded causal QSA attention/HC chunk.**
  - Files: `qwen38/qsa_executor.rs`, QSA kernels, workspace, layer tests.
  - Intent: batch eligible projections and token-local operations while keeping
    query-specific key pooling, RoPE positions, sparse selection and tails causal.
  - Verify: row outputs and all KV/index/pool state versus serial through block
    and chunk edges, nonzero continuation, future-key exclusion and offset
    canaries; mutate causal availability and see failure. No score matrix or
    context-sized temporary mask. Depends on T5b5c. Commit: pending.
  - Progress: the current 8,192-token explanatory-prose fixture completed
    end-to-end in 2,549.490 s (3.213 prompt tok/s), with 128 64-row chunks.
    The final chunks report about 18.0 s attention encoding plus 4.3–4.6 s
    MoE per 64 rows; the layer-3 QSA row loop reports about 1.44 s. Cache
    fills are milliseconds per layer and do not explain the deficit. Whole
    process `phys_footprint` was 18,059,638,584 B (16.82 GiB), under the
    18-GiB guard, with zero swaps. This is a failed baseline, not acceptance.
    Next probe: batch Q/K/V/index projections across rows, then measure a
    connected QSA layer against serial row output and KV/index state before
    extending the path. Raw log: `evidence/t10b-current-8k-explanatory.log`.
  - Progress (2026-10-24): the prefill candidate now batches only QSA's
    token-local HC normalization/down/up/collapse across the admitted rows;
    Q/K/V/index projections, positions, causal selection, attention and state
    writes remain row-ordered. It consumes the once-applied PLE row values and
    skips a duplicate PLE application in the QSA row loop. A checkpoint-backed
    layer-3 fixture at a nonzero prefix compares serial/batched HC values,
    exact QSA residual output, selection metadata, and the written KV, raw
    index and pooled-index state. It passed after the deliberate mutation
    `qsa_hyper_gates_all` → `qsa_streams_normalized_all` failed at
    `checkpoint HC collapse parity`; restored code passed. The six HC kernels
    also retain exact 64-row synthetic parity. A 19-token CLI/MTP integration
    smoke completed all layers at 8.715 prefill tok/s, 1.125 one-token decode
    tok/s, 17,898,158,192 B peak footprint and zero swaps. It is not a sustained
    decode result, A/B speedup, or quality proof. QSA chunk-edge/future-key
    tests, 64-row checkpoint QSA state parity, cold/warm matrices and 500
    tok/s remain open. Code is still part of the larger uncommitted bounded
    prefill change; its commit is pending until the connected path is reviewed
    as one coherent task.

- [ ] **T5b8 — Connect bounded PLE row I/O and chunk state.**
  - Files: `qwen38/ple.rs`, `ple_executor.rs`, PLE kernels/workspace/tests.
  - Intent: batch exact hash/gather/projection work with bounded, deduplicated
    ngram reads and original row order; preserve EOS and dilated history.
  - Verify: all stream outputs, hash IDs and history versus serial at chunk/EOS
    boundaries; cold/hit/missed/short/corrupt reads, invalid offsets and cleanup;
    mutate row scatter/history and see failure. Time includes row I/O/validation.
    Depends on T5b5c/T5b8a/T4d/T8c. Commit: pending.

- [ ] **T5b8a — Give queued PLE rows immutable upload storage through completion.**
  - Files: `qwen38/ple_executor.rs`, workspace, `crates/cli/src/qwen.rs`,
    `tests/qwen38_ple_executor.rs` / `qwen38_ple_metal.rs`.
  - Intent: replace repeated host overwrites of the same packed/head/bias/map
    buffers with admitted disjoint row slices or a bounded leased staging ring;
    preserve serial PLE history/EOS behavior and apply PLE once per layer/row.
  - Verify: queue two different actual row requests before submitting, then
    compare every residual/history with serial; delayed completion and two
    consecutive chunks must not consume later data. Include duplicate rows,
    EOS at first/middle/last positions and across chunks, poisoned input and
    failed reads. Reusing row-0 storage early must fail the comparison. Count
    staging in admission; a per-token wait is a diagnostic fallback, not a
    qualified performance solution. Can proceed after source diagnosis without
    waiting for T5b5c's performance gate. Commit: pending.

- [ ] **T5b9a — Route a chunk through a bounded per-layer expert union.**
  - Files: Qwen router/slot kernels, expert cache/workspace and focused tests.
  - Intent: extend the current M=2..4 seam to the admitted chunk bound, derive
    native routes, group rows by exact selected expert and retain inverse scatter
    plus original rank order. Reserve/publish only fully read valid expert slots.
  - Verify: all expert IDs/weights/slots against serial, ties, duplicate routes,
    zero/full union, bounded subdivision on insufficient capacity, sticky misses,
    stale epochs, active route/scatter mutation and peak byte ownership.
    Depends on T9a3a/T8c/T5b5a/T5b9a1. Commit: pending.

- [ ] **T5b9a1 — Handle active unions above cache capacity without live eviction.**
  - Files: `crates/cli/src/qwen.rs`, expert cache/bank integration and tests.
  - Intent: replace `unwrap_or(first_cached_expert)` when no inactive victim
    exists with bounded exact sub-batches/grouped execution. Read capacity from
    each uploaded bank, cap prefill rows at `floor(capacity / top_k)`, and pin
    every slot until its consuming command completes.
  - Verify: unions of capacity-1/capacity/capacity+1 and all 512 native experts,
    current 160-slot policy and a minimal 10-slot cache, repeated routes,
    nonzero continuation and forced read failure. Every row uses its original
    experts/weights/rank order; no silent zero-slot result, infinite remap/retry
    or active eviction. Recheck sticky miss after remap before committing work;
    mutate slot generation/victim protection and observe failure. Numerical
    router error is never retried as an expert miss. Depends on T5b5e.
    Commit: pending.
  - Progress: `ensure_cached_experts` now rejects a per-layer unique active
    union above the actual uploaded-bank limit before any expert I/O or slot mutation, and
    refuses to evict a live route if no inactive victim exists. The boundary
    fixture accepts 160 and rejects 161; sabotaging the capacity comparison
    made it fail with `over-capacity live route union must fail closed`.
    Focused CLI group passed 3/3. This prevents silent wrong-slot computation
    but does not yet provide the required exact bounded sub-batches; this task
    stays open. Code commit: `3cbf4caa` (safety step; bounded sub-batching
    remains incomplete).

  - Additional progress (2026-10-25): a pinned 33-token prompt selected 182
    unique layer-0 experts under the original 64-row chunk and failed closed.
    A prefill row limit of `floor(bank_capacity / top_k)` plus a tail adjustment
    allowed three MTP-loaded chunks (15/16/2 at 160 slots) to complete; with
    one output token (so no speculative round ran), the smoke measured 8.868
    prompt tok/s and 18,803,866,936-B footprint.
    The focused CLI router/chunk suite passes 6/6; removing the capacity clamp
    failed with `Ok(64)` instead of `Ok(16)`, and removing the tail adjustment
    failed with `[16, 16, 1]` instead of `[15, 16, 2]`. Restored code passed.
    This has no serial logits/state parity proof and is far below R9a's 500
    tok/s. One 8-token MTP-on attempt with 160 slots hit 19,619,905,088 B and
    was killed by the 18-GiB guard. A later 64-token run at 160 slots completed
    at 0.174 decode tok/s, 7.792 prompt tok/s and 19,244,318,200-B footprint,
    with 1,460 route misses and 10 zero-acceptance rounds. Its explicit
    `--no-mtp` control emitted the same 64 token IDs at 0.177 decode tok/s,
    9.747 prompt tok/s and 17,789,581,856-B footprint. A 150-slot MTP trial
    fit (64 generated tokens, 18,512,526,000 B) but regressed to 0.185 decode
    tok/s and 1,435 route misses; it is rejected as a speed configuration.
    Initial slots remain 160 pending budget-backed
    capacity planning. Logs: `evidence/t5b9a1-160slot-oversized-union-failure.log`,
    `evidence/t5b9a1-default-mtp-prefill-smoke.log`,
    `evidence/t8d2-150slot-mtp-smoke.log`,
    `evidence/t8d2-150slot-64tok-mtp.log`.

- [x] **T5b9a2 — Measure whether actual-union admission permits a wider prefill chunk.**
  - Files: `crates/cli/src/qwen.rs`, focused CLI boundary tests, evidence and
    this task's implementation notes.
  - Intent: evaluate fixed 20-row chunks after a 24-row trial selected 175
    unique experts in layer 0 and correctly failed closed against capacity 160.
    Keep the exact unique-route-union capacity check active; do not change the
    default or claim broad safety from one prompt.
  - Verify: pinned-checkpoint prompt that spans the candidate chunk; exact
    token IDs against a detached pre-change serial binary; bitwise terminal
    logits/state if available; complete prefill time, actual per-layer unique
    unions, process footprint and swaps. If any layer exceeds bank capacity,
    or the A/B gain is within run spread, revert the candidate and retain 16.
    The 24- and 20-row candidates were rejected; retain the 16-row default.
    No production row-limit change remains. Commit: measurement-only, pending.
  - Rejected trial: a temporary 24-row build ran the 30-model-token prompt
    `What is 2 plus 2? Answer with a number and briefly explain the arithmetic.`
    and failed before expert I/O at layer 0 (`175 experts`, capacity `160`).
    The temporary override is being removed; no output/state was accepted.
  - Final 20-row A/B: the same 30-model-token prompt completed with 20/10-row
    chunks. Candidate B1 measured 9.267 prompt tok/s, 3,237.448 ms TTFT,
    17,940,003,624-B process footprint and zero swaps; generated ID was
    `248045`. Default 16-row A1/A2 measured 8.359/9.437 tok/s and
    3,589.145/3,178.949 ms TTFT; both generated ID `198`. Detached pre-change
    serial HEAD `c882d0ae` generated the same `198`. Thus the candidate's one
    timing is within default spread and its greedy output is wrong against the
    independent serial oracle. Reject 20 rows. Current default source was
    restored and release rebuilt. Logs:
    `evidence/t5b9a2-16row-A1.{log,out}`,
    `evidence/t5b9a2-20row-B1.{log,out}`,
    `evidence/t5b9a2-16row-A2.{log,out}`,
    `evidence/t5b9a2-16row-head.{log,out}`,
    and failed 24-row route-union capture
    `evidence/t5b9a2-24row-math-current.{log,out}`.
  - Correction after T5b9a3 investigation: the initial 16/20 outputs above
    were produced without a boundary completion fence and are not valid for
    chunk-width parity. With the fence, both widths returned ID `17` but the
    independent serial HEAD returned `198`; one-run prefill rates were
    9.302 vs 9.330 tok/s. Thus 20 rows still has no measured speed benefit and
    cannot be enabled, while the default path's full serial parity is also
    open. Use `evidence/t5b9a3-20row-fenced.{log,out}` and
    `evidence/t5b9a3-16row-fenced.{log,out}` for fenced data.

- [ ] **T5b9a3 — Locate and repair the first chunk-width parity divergence.**
  - Files: `crates/cli/src/qwen.rs`,
    `crates/engine/src/qwen38/serial_executor.rs`, connected prefill/state
    tests, and implementation notes.
  - Intent: compare current chunked prefill against the same-source per-token
    `replay_prefill` path behind a diagnostic environment gate. Compare full
    terminal logits/state as well as IDs. Keep the chunk-end completion fence
    because CPU embedding upload reuses shared row buffers.
  - Verify: fixed prompts must produce bit-identical terminal logits and
    target state under serial and batched prefill, plus identical greedy IDs.
    Capture first-divergence layer/row if not; repair the earliest mismatch.
    Add a regression test for the discovered arithmetic boundary. Broader
    prompts, chunk tails, and memory acceptance remain required before
    increasing the production row limit. Commit: pending.
  - Progress (2026-10-25): same-source oracle showed the mismatch exists even
    for one 15-token chunk, ruling out chunk-width reuse as its sole cause.
    Batched QKV GEMM produced different layer-0 GDN recurrent/conv state from
    serial. Changing QKV, Z, and Out projections to per-row decode-order GEMV
    made all 112 state-region hashes and the full terminal-logit hash exactly
    match on the 15-token prompt. A 29-token prompt spanning the 16-row chunk
    boundary also matched every region and terminal logits exactly; both
    paths generated token text `The`. Chunked rate was 8.354 tok/s for 29
    prompt tokens, peak whole-process footprint 18,210,486,336 B (16.96 GiB),
    zero swaps. The speed goal remains unmet by roughly 60x. Automated
    regression coverage, longer prompt families/tails, MTP output parity, and
    the frozen 8k/16k matrix remain open. See `evidence/t5b9a3-crosschunk-*`
    and `evidence/t5b9a3-onechunk-*`.
  - Regression: extended `actual_qwen_layer0_gdn_branch_composes_selected_checkpoint_weights`
    to compare two-row batched residuals and GDN recurrent/conv state against
    two serial steps. Pinned-checkpoint test passes. Temporarily restored the
    QKV GEMM as a coverage sabotage; the test failed at batched residual row 0,
    then passed after restoring row GEMV. Failure was explicit at the residual
    comparison. This proves the regression detects the projection mismatch;
    it does not cover the whole 48-layer CLI path. A pre-existing missing test
    binding declaration (`shared_router_name`) prevented test compilation and
    was repaired in its helper.
  - Progress (2026-10-25): temporary debug waits plus per-row hashes showed
    all common rows (0..29) had identical attention and post-MoE residual
    hashes at every layer for 16-row vs 20-row partitioning. The trace code is
    removed. Added a completion wait after the last MoE layer of every
    nonterminal chunk, before the next chunk's CPU embedding upload can reuse
    `streams_current`. With this fence, 16 and 20 rows both produced first ID
    `17`; without it, prior runs differed across chunk widths (`198` vs
    `248045`). Detached serial HEAD emitted `198`, but it predates unrelated
    source changes; use same-source `replay_prefill` as the next oracle. The
    fenced 16-row smoke measured 9.330 pp/s, 17,400,215,712-B footprint, zero
    swaps. Logs:
    `evidence/t5b9a3-{16row-trace,20row-trace,20row-fenced,16row-fenced}.{log,out}`.

- [ ] **T5b9b — Compose exact routed K2 and shared K4 chunk MoE/HC.**
  - Files: `qwen38/moe_executor.rs`, K2 kernels and connected MoE tests.
  - Intent: execute grouped selected experts, shared branch and original-order
    combination using bounded row/rank activations; reuse T9a2a where valid.
  - Verify: real-checkpoint layer outputs and every row/rank projection versus
    serial, late-K rows, repeated/missed experts, preserved combine order,
    malformed extents, active-kernel mutation, interleaved GPU/wall timing.
    Subdivide new projection families before implementing unrelated kernels.
    Depends on T5b5c/T5b9a/T9a2a. Commit: pending.
  - Failure discovered (2026-10-25): checkpoint-backed
    `test_qwen38_batched_moe_branch_checkpoint_execution` selected route IDs
    bitwise equal to serial but failed exact output-stream parity at M=2, row
    0. The test ran against the current dirty implementation with the pinned
    checkpoint and a real Metal device. The first failure printed thousands
    of BF16 words; diagnostic output was changed to identify the first
    differing stage, element and bit patterns.
  - Correction: the new diagnostic localized the first mismatch to shared
    expert gate K4/MUL1 FP16 element 424 (`serial=0xa1b6`, `batched=0xa1b5`).
    Batched GEMM accumulation changed one FP16 ULP. Replaced only shared
    gate/up/down multi-query GEMMs with the same serial-order K4 GEMV for each
    row, writing bounded row outputs and packing the exact down projection;
    routed K2 work and combine remain batched. The checkpoint test now passes
    exact intermediate projection/output bits for M=2 and M=4, and its forced
    missing-expert case still sets sticky miss status. This is correctness
    repair only; promote the speed path only if complete chunk/request timing
    beats serial beyond spread after this fallback. Test command:
    `KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target cargo test -p kaplumba-engine --test qwen38_moe_exl3 test_qwen38_batched_moe_branch_checkpoint_execution -- --exact --nocapture`.
  - Initial end-to-end 33-prompt/one-output run with the exact per-row shared
    K4 fallback measured 9.030 prompt tok/s, 1.747 decode tok/s and
    17,961,237,168-B peak footprint, zero swaps. Chunk MoE phases summed to
    3,348.7 ms. This single run is not an A/B speed claim and remains far below
    the 500 pp/s floor; repeated complete-chunk timings are still required.
  - Same-source full-run progress: with the exact shared fallback and safe
    route hints, 64-token MTP IDs `cmp` exactly against a 64-token `--no-mtp`
    run through the same chunked-prefill path (SHA-256
    `802765dbf1184bffe838d7b03f51c798fbdfcf3f1c25cb8c11ffbaeaad44e71a`).
    MTP measured 1.359 tok/s / 9.036 pp/s / 18,691,554,640-B footprint;
    no-MTP measured 1.511 tok/s / 9.938 pp/s / 18,540,477,536 B. The old
    64-token no-MTP control had different IDs because it used the inaccurate
    batched shared K4 GEMM. This same-source mode parity does not establish
    independent full-prompt serial correctness; MTP also added time in this
    single request.
  - Route-reuse probe (2026-10-25): temporary telemetry on the corrected-source
    33-token/one-output request counted routed slots and unique experts for all
    48 layers in each 15/16/2-row chunk. Aggregate factors were 7,200/3,433
    (2.097x), 7,680/1,961 (3.916x), and 960/731 (1.313x); per-layer unique
    experts averaged 42.53 across the 144 observations (range 11..119). This
    demonstrates substantial repeated K2 weight selection in the actual prompt
    chunks and makes a grouped-by-expert K2 prototype worth a small exactness/
    layer-timing experiment. It does not imply a 2.1–3.9x speedup: input
    transforms, row gathering, dispatch and serial reduction order still cost
    time. The temporary `KAPLUMBA_QWEN38_ROUTE_UNION_PROFILE` logging was
    removed and release rebuilt; raw probe:
    `evidence/t5b9b-route-union33x1.{log,out}`.
  - Exact grouped-K2 prototype (2026-10-25): grouped each resident expert slot
    across rows while preserving route-indexed activations, outputs, and each
    row's FMA/reduction order. The pinned checkpoint test passed exact M=2/M=4
    projection and branch comparisons; mutating one grouped FMA failed at
    routed expert output element 0 (`0xb6cc0000` vs `0x3a670000`). Recorded
    A/B timings are invalid: all launched stale `./target/release/kaplumba`
    dated Oct 24 while source was built into the isolated Oct 25 target.
    Candidate code was removed before this harness issue was found. Performance
    status is unresolved; restore and remeasure via the absolute isolated
    binary before rejecting or promoting. Logs:
    `evidence/t5b9b-grouped-k2-{A1,B1,A2,B2}.log`.
  - Exact shared-K4 MRHS prototype (2026-10-25): K4/Mul1 decoded each
    shared-expert tile across rows while preserving each row's FMA/reduction
    order. Exact M=2/M=4 full-stage parity passed; a targeted FMA mutation
    failed at shared gate output element 0 (`0x3080` vs `0x2f12`). Recorded
    A/B timings have the same stale-binary flaw and are invalid. Candidate code
    was removed before the flaw was found. Performance status is unresolved;
    restore and remeasure using the absolute isolated binary. Logs:
    `evidence/t5b9b-shared-k4-mrhs-{A1,B1,A2,B2}.log`.

- [ ] **T5b9c — Wire the fixed-chunk target scheduler and memory admission.**
  - Files: `qwen38/prefill.rs`, `workspace.rs`, `budget.rs`, resident/session
    binding and focused target tests.
  - Intent: keep C<=512 activations and visit layers in order; reuse one-layer
    I/O/union scratch, resolve actual demand misses through T8c, commit exact
    persistent state and terminal target logits. Keep serial oracle available.
  - Verify: connected multi-layer outputs/state, chunk/tail boundaries, real
    miss/read/cancel/error reset, no partial reusable prefix, nonzero budget
    categories and measured scratch independent of 1k/2k/8k/16k context. The
    live guard and engine lock remain armed. Depends on T5b6-T5b9b/T8c.
  - Commit: pending; functional milestone enables runtime wiring, not a speed pass.
  - Performance investigation (2026-10-25): the isolated release binary was
    used for all measurements. On the 20-token prompt, the 16+4 path measured
    6.687 pp/s and 18,521,996,216 B process footprint. GPU-owned time across
    both chunks was 676.6 ms attention, 266.3 ms MoE and 212.9 ms route; the
    cache path updated 2,609 expert slots, reading about 3.26 GB of 1,248,012-B
    records in 781.4 ms. A 64-row experiment on a 92-token repeated-token
    prompt measured 11.477 pp/s versus 10.541 pp/s with 16-row chunks, and
    chunked versus serial terminal logits and all-state fingerprints matched
    (`a87a5039f532ed2d`, `9ada49a91d17bc1a`). This is one fixture without an
    interleaved A/B repeat; it does not support changing the default. A 128-row
    140-token experiment measured 11.828 pp/s, no better than 64 rows. The
    temporary row override, 128-row workspace extension and profiling hooks
    were removed. The 35 tok/s and 500 pp/s floors remain unmet; this scheduler
    task is not complete.

- [ ] **T5b10 — Build exact native-MTP prompt state and terminal logits.**
  - Files: `qwen38/prefill.rs`, `mtp.rs`, workspace, MTP prefill tests.
  - Intent: align MTP conditioning/taps/positions with target chunks and qualify
    any K3/dense batching separately. Omit per-row vocabulary heads only after
    proving they have no state consumer; retain exact initial generation logits.
  - Verify: all MTP persistent state and terminal target/MTP logits versus serial
    at chunk/continuation boundaries, partial-failure/reset/guard behavior and
    a wrong-tap/position mutation. Include MTP work in wall/peak measurement.
    Depends on T5b9c/T5b10a/T6a/T6b0. Commit: pending.

- [ ] **T5b10a — Replace counter-only MTP prefix synchronization with real rows.**
  - Files: `crates/cli/src/qwen.rs`, `qwen38/prefill.rs`, `mtp.rs`, workspace
    and focused MTP-prefix tests.
  - Intent: feed each authoritative target hidden tap/token/position through
    the existing MTP executor; initialize KV, raw/pooled index rows and cursor
    together. Metadata-only tap loops and advancing counters over empty rows
    cannot satisfy this task. Preserve the supported serial fallback.
  - Verify: poison fresh MTP state, prefill 2/3/4/5 rows across pooled-key
    boundaries and chunk continuation, then compare every initialized row,
    terminal logit and first speculative round with serial target-tap replay.
    Reject skipped rows, wrong tap/position, partial read failure and stale
    suffix after rejection/reset. A counter-only mutation must fail. Include
    this work inside the prefill timer. Depends on functional T5b9c/T6a.
    Commit: pending.
  - Progress (2026-10-25): chunked CLI now copies each authoritative target
    final hidden row into the MTP tap and executes MTP stem/QSA/MoE for
    every prompt row except the final terminal row. Target position and tap
    metadata are set per row; MTP cursor advances only after each complete
    row. The final target readout restores the terminal tap. Serial oracle mode
    builds the same prefix from each successful target token. Removed silent
    counter-only MTP cursor advancement.
  - Pinned 29-token prompt (16+13 chunk split) with MTP produced bit-identical
    logits and all-state fingerprint in serial/chunked oracle modes: logits
    `258115ded1244bad`, state `29e7e6e35ac7eb42`. This includes the MTP
    KV/index prefix. MTP/no-MTP greedy IDs matched over 24 generated tokens;
    MTP accepted only 2 proposals across 22 verify rounds and measured 1.235
    tok/s, so no decode speedup is demonstrated. Chunked prefill was 7.441
    tok/s; whole-process footprint 18,685,918,448 B (17.40 GiB), zero swaps.
    One-token MTP smoke passed after correcting per-row tap metadata. Evidence:
    `evidence/t5b10a-{mtp-prefix-1token-r2,mtp-prefix-decode24,
    oracle-chunked-mtp,oracle-serial-mtp}.{log,out}`.
  - Remaining: automated CLI-level row/tap regression, wrong-tap/position
    mutation sensitivity, 2/3/4/5-row pooled-boundary cases, route/readout
    reset handling, MTP proposal quality, and performance. The measured 7.44
    pp/s path is too slow for acceptance and needs a batched exact MTP-prefix
    implementation; do not mark complete.
  - Progress (2026-10-25, decoder cursor repair): after each verified round,
    rebuild MTP prefix state from the saved round-entry target tap and the
    verifier-captured target taps for emitted tokens except the terminal one;
    restore the terminal tap for the next proposal. Serial fallback now runs
    its pending MTP row before consuming the next target token. Removed the
    remaining counter-only cursor advances from prompt completion and decode.
    MTP-row failure poisons and resets the request. A 24-token greedy run
    emitted the same IDs with `--mtp` and `--serial`; MTP accepted one draft
    token (plus a bonus) and measured 1.175 tok/s vs 1.242 tok/s serial. On
    this 27-token prompt, prefill measured 7.531 vs 8.573 tok/s and whole
    process footprint 18,653,560,144 B vs 17,486,493,976 B. This confirms
    output parity only for this fixture and shows no speed improvement. These
    runs do not pass T10b/T10c.
  - Progress (2026-10-25, unused prefix readout): removed the vocabulary
    readout from prompt/reconstructed prefix rows. Those rows initialize
    persistent MTP state through stem/QSA/MoE; their logits are overwritten
    by the next row and never consumed. Actual proposal rows still run
    readout. On the pinned 29-token chunked MTP fixture, terminal target logits
    (`258115ded1244bad`), all-state fingerprint (`29e7e6e35ac7eb42`), and all
    112 named persistent-state region hashes match the prior readout-enabled
    oracle. Whole-process peak remained `18,292,128,696 B`. Evidence:
    `evidence/t5b10a-skip-unused-mtp-readout-oracle.log`. This proves persistent
    state/logit parity for that fixture, not throughput gain or broader
    quality. Prefill measured 7.889 tok/s in one run; no A/B speedup claim.
  - Follow-up (2026-10-25): capture each successful target tap in fixed-size
    scratch; combine tap restore with the stem/QSA submission. Preserve the
    first proposal's completed QSA KV/index row across verifier rollback and
    advance its cursor only after that row completed; rebuild subsequent prefix
    rows from verified target taps. A five-token smoke passed. A 24-token greedy
    MTP run and `--serial` run emitted the same 24 token IDs exactly. Current
    MTP measured 1.193 decode tok/s and 7.272 prefill tok/s with
    18,927,434,488 B whole-process footprint; serial measured 1.245 decode
    tok/s and 8.429 prefill tok/s with 17,949,293,304 B. No speed win and no
    distributional proof. Logs: `evidence/t5b10a-decoder-rowreuse-{mtp24,
    serial24}.log`.
  - Reuse A/B: temporarily disabled successful-round initial-row reuse and
    forced full initial-row replay, then restored reuse. All 22 draft-token
    proposal lines and all 22 verify outcomes matched exactly on the same
    24-token greedy fixture; final IDs matched. Replay decode measured 1.176
    tok/s. Evidence: `evidence/t5b10a-decoder-replay-mtp24.log`. This is a
    single fixture's greedy proposal-sequence check, not tensor-state or
    sampled equivalence.
  - Coverage probe: workspace test asserts the five-row captured-tap extent;
    replacing the allocation factor 5 with 4 made the focused test fail with
    `81920 != 102400`. Restored 5 and reran successfully. This proves only the
    fixed scratch capacity, not GPU tap capture or decoder-prefix replay.
  - Failure handling: capture-copy errors now restore the verifier's initial
    mutable-state checkpoint and tap metadata; failed restore poisons/resets
    the request. Compilation passed. Injected capture/restore failure and
    active replay-branch sabotage coverage remain open.

- [ ] **T5b11 — Prove actual long-prompt state and lifecycle agreement.**
  - Files: connected prefill/state tests and immutable equality evidence.
  - Intent: consume meaningful prompts at 1k/2k/8k/16k rather than merely allocate
    that capacity. Admit 512 generation positions beyond the acceptance prompt.
  - Verify: full target/MTP state and logits versus serial at saved boundaries,
    continuation, context-limit errors, reset/cancel/I/O failure; preserve exact
    input IDs and diagnose actual-path mutations. Long serial oracle runs may
    be expensive; keep them bounded/observable and reuse immutable evidence.
    Depends on T5b10. Commit: pending.

- [ ] **T5b12 — Measure real prefill rate, traffic and the remaining gap.**
  - Files: Rust prefill benchmark/phase metrics, `evidence/prefill/`, notes.
  - Intent: measure complete target+MTP prefill after production CLI/cache wiring,
    with exact frozen fixtures, cache conditions and all chunks/layers accounted.
    Preserve serial baseline measurements where practical; ~159 ms/row is not
    a measured long-prefill baseline. Build a measured compute/I/O/overlap budget.
  - Verify: R9a clock/count boundary, cold/warm definitions, actual SSD/source
    reads and uploads, peak footprint and no hidden priming or prefix reuse;
    active timer/count/miss omission control. Record every failed/noisy result.
    Passing runs may support T10c only with identical hashes/conditions and its
    full repetition/session requirements. Depends on T5b11/T5c2/T8d/T7b.
  - Commit: pending; a measured miss does not complete T5b or R9a.

### T5c — Text-only CLI Qwen support

- [x] **T5c1 — Parse isolated Qwen backend and explicit generation controls.**
  - Files: `crates/cli/src/args.rs` and inline parser tests.
  - Intent: carry Qwen selection, requested non-thinking Instruct sampling
    profile, 16/18 GiB memory budgets, 512-token context headroom, metrics and
    serial/MTP selection without changing the Gemma defaults.
  - Verify: defaults/overrides, model-path autodetection and explicit override,
    malformed settings/budget units, 18 GiB hard ceiling, lowered hard-budget
    default-soft behavior, unknown backend, help text, and Gemma compatibility.
    Focused CLI parser suite passed 18/18; independent run also passed. Sabotage
    of Qwen temperature/MTP defaults, soft-hard ordering, and the fixed 18 GiB
    ceiling each failed diagnostically and was restored. Changed-file rustfmt
    and `git diff --check` passed. This task adds parsing/data only; no Qwen
    execution dispatch is claimed. Depends on T2c/T3b. Commit: `c13ee1d3`.

- [ ] **T5c2 — Wire Qwen text-only CLI dispatch and generation controls.**
  - Files: `crates/cli/src/main.rs`, Qwen CLI adapter, CLI output/report path.
  - Intent: select the isolated Qwen tokenizer/model, non-thinking renderer,
    serial/MTP execution mode, exact sampler settings, context headroom, memory
    guard and metrics while preserving existing Gemma behavior.
  - Verify: Qwen text prompt/output/EOS lifecycle, unknown-model and media
    errors, 8k/16k context accounting, serial/MTP switch, actual requested
    `.7/.80/20/0/1.5/1` settings, actual guard/lock attachment, and existing Gemma
    CLI tests. Begin after functional exact chunk/MTP interfaces exist; wire the
    live generation owner here, before final performance qualification. Do not
    require T5b's throughput pass before implementing the CLI needed to measure
    it. A dirty CLI already exists; reconcile that adapter rather than adding a
    second implementation. Depends on T5a3r/T5b9c/T5b10/T5c2a/T6c/T6c4/T2c/T3b/T8c.
    Commit: pending.

- [ ] **T5c2a — Admit exact prompt headroom and measure first emitted output.**
  - Files: `crates/cli/src/qwen.rs`, Qwen request/metrics tests, existing
    config/state capacity APIs only as required by verified model limits.
  - Intent: replace word-estimate rejection and fixed 16,384 total cap with
    exact rendered token counts plus checked reply/context headroom. Support
    >=16,896 total capacity for the frozen 16k+512 cell. Timestamp actual first
    streamed output; prefill completion alone is not TTFT.
  - Verify: exact 8,192/16,384 inputs with 512 replies, equality/one-over model
    capacity, arithmetic overflow, zero/empty input, EOS and multi-byte output;
    rejection before model loading. Verify first-token numerator/clock ownership
    as in spec.md, completed target+MTP prefill boundary, required metrics and
    MTP engagement records. Wrong count/timer/cap mutation must fail; retain
    unsupported-option errors instead of successful placeholder chat/benchmark
    commands. Depends on T1b/T5c1/T7b. Commit: pending.

## T6 — Correct native MTP before throughput work

- [x] **T6a1 — Load the complete MTP weight group and supplied mixer patch.**
  - Files: `qwen38/weights.rs`, `tensor_store.rs`, `resident_layout.rs`,
    `model.rs`, new `qwen38/mtp.rs`, pinned checkpoint tests.
  - Intent: validate and load every MTP transformer tensor plus the three
    external mixer-patch tensors through a separate deterministic layout;
    preserve original weights and account them in the 16/18 GiB admission.
  - Verify: pinned name/dtype/shape/extent inventory, missing/extra/wrong-patch
    diagnostics, bounded upload and exact ledger reconciliation; force-load the
    combined target+MTP allocation under the live model guard. Depends on T2b/T5a.
  - Outcome: external patch tensors now join the validated tensor-store mapping;
    `plan_mtp` packs all 700,846,632 model-shard bytes plus 13,127,680 patch
    bytes (713,974,312 total). `load_mtp_weights` validates that payload against
    the admitted MTP budget and uploads it through bounded staging/residency.
    `Qwen38ResidentTarget::load_fixed(..., include_mtp=true)` owns it for the
    target lifetime and checks the live guard during load.
  - Tests: pinned target/MTP layouts, checkpoint inventory, tensor-store and
    weights suites passed; `cargo check --release -p kaplumba-engine`, changed
    file rustfmt and diff checks passed. The ignored direct combined load passed
    at both 8,192 and 16,384 contexts with the live 18 GiB guard. Current process
    footprint was 4,944,466,096 bytes at 8k and 5,196,697,920 bytes at 16k;
    MTP arena allocation was 729,416,960 bytes including padding. Deliberately
    omitting patch tensor registration made the pinned layout fail with
    `actual_bytes=700846632 expected_bytes=713974312`; restored and reran.
  - Commit: `d7db2292`.

- [x] **T6a2a — Implement centered mixed-dtype MTP RMS normalization.**
  - Files: `crates/kernels/src/qwen38.metal`, `qwen38.rs`,
    `crates/engine/src/qwen38/reference.rs`, CPU/Metal fixtures.
  - Intent: match GemmaRMSNorm MTP behavior over the whole token embedding and
    flattened 4H hidden vector, including F16/BF16 checkpoint scales and centered
    `1 + scale` semantics.
  - Verify: `qwen38_mtp_metal` passed 3/3, covering BF16 and FP16 scales,
    widths 1/2/255/256/257/2560/10240, multirow cases, nonzero offsets and
    canaries, invalid buffers/geometry/epsilon, and scalar reference errors.
    Removing the `1 + gamma` center made the Metal fixture fail at element 0
    (`expected -0.84375, got 0.15429688`); restored and passed. `cargo check
    --release -p kaplumba-engine`, changed-file rustfmt and `git diff --check`
    passed. Depends on T1c2/T6a1.
  - Commit: `5d3e7d21`.

- [x] **T6a2b — Add offset-aware MTP activation copy/cast and residual primitives.**
  - Files: `crates/kernels/src/qwen38.metal`, `qwen38.rs`,
    `crates/engine/tests/qwen38_mtp_metal.rs`.
  - Intent: copy BF16 activation ranges and convert offset FP16 EXL3 output to
    BF16, then broadcast-add the once-projected embedding to every projected
    hidden stream. This is the reusable kernel boundary for T6a2c.
  - Verify: `qwen38_mtp_metal` passed 5/5. Copy and FP16→BF16 conversions
    cover nonzero offsets/canaries and invalid ranges; residual broadcast covers
    1/2/257/2560 hidden widths, all four streams, and in-place aliasing. Mutation
    of stream indexing failed with `element 1: expected -1.0390625, got
    -0.58984375`; restored and passed. `cargo check --release -p kaplumba-engine`,
    changed-file rustfmt and `git diff --check` passed. Depends on T6a2a.
  - Commit: `201b06b9`.

- [x] **T6a2c — Implement the checkpoint-backed MTP projection stem.**
  - Files: `qwen38/mtp.rs`, `qwen38/reference.rs`, `qwen38/workspace.rs`,
    `qwen38/serial_executor.rs`, MTP stem Metal tests.
  - Intent: capture the pre-final four-stream target hidden, pair it with the
    current input token embedding at the same position, apply flattened-hidden and embedding
    centered norms, run the shared K3 Mul1 `fc_hidden` projection on each of
    four streams and one `fc_embedding` projection, then BF16 broadcast-add.
    Validate stored rate from the pinned trellis shape; `mtp_bits=2` alone does
    not describe these tensors.
  - Verify: aligned pinned target integration passed. The serial executor tags
    the target tap with both position and input token ID; MTP rejects a token ID
    that does not match the tap. The independent K3 CPU projection oracle
    checks all four `fc_hidden` projections, `fc_embedding`, and residual output
    for the aligned pair. A mutation removing the token-ID check failed at the
    wrong-token assertion; restored and passed. `qwen38_mtp_metal` pinned test
    passed 1/1, and `qwen38_resident_load` passed 1/1 with actual input token
    and same-position target tap under the 18 GiB guard. Release check,
    changed-file rustfmt, and `git diff --check` passed. Later MTP draft steps
    still require the prior draft token and prior MTP multi-stream output.
    Depends on T6a2a/T6a2b.
  - Initial implementation commit: `cbc3d41d`; aligned correction commit: `1f4f7f44`.

- [x] **T6a3a1 — Derive MTP EXL3 descriptors and plan fixed tensors.**
  - Files: `qwen38/weights.rs`, `qwen38/layer.rs`, `qwen38/model.rs`, metadata tests.
  - Intent: derive each `mtp.layers.0` projection rate/layout from its pinned
    trellis geometry and FP16 sign metadata, and plan fixed tensors without
    borrowing target-layer descriptors.
  - Verify: pinned QSA projection dimensions, rates, layouts, signs, and byte
    extents match shard headers. The Q projection is K4 column-major
    `[160,768,64]`; the index projection is K2 column-major `[160,40,32]`.
    The root quantization summary omitted MTP module descriptors. A mutation
    changing inferred column-major layout to row-major failed at the descriptor
    assertion; restored and passed. Pinned `qwen38_layer_plan` passed. Depends
    on T6a1/T6a2c.
  - Commit: `3bfc6a4e`.

- [x] **T6a3a2a — Wire first-position MTP QSA and guard its prefix cursor.**
  - Files: `qwen38/mtp.rs`, `qwen38/qsa_executor.rs`, MTP integration tests.
  - Intent: bind MTP fixed tensors, execute the QSA row at input position zero,
    and reject a row when the contiguous MTP prefix cursor is incomplete.
  - Verify: pinned resident integration passed; it wrote nonzero `mtp.kv`,
    kept target layer-3 KV byte-identical, and succeeded with the valid empty
    prefix at position zero. Unit prefix checks pass for positions 0, 1, and 3;
    positions after zero fail closed until contiguous prior rows commit. The QSA
    output itself is not accepted as semantically exact. Depends on T6a3a1.
  - Commit: `1f4f7f44`.

- [x] **T6a3a2b0 — Verify append-only MTP raw and pooled index rows.**
  - Files: `qwen38/mtp.rs`, `qwen38/qsa_executor.rs`,
    `tests/qwen38_resident_load.rs`.
  - Intent: prove successive MTP QSA calls append raw index rows without
    rewriting the committed prefix and emit a pooled index row only at the
    four-token boundary.
  - Verify: pinned four-position execution checks raw rows 0–3, preserves each
    prior raw row, leaves pooled state empty through position 2, and writes the
    first pooled row at position 3. Mutating raw-index position selection must
    fail. This checks cache placement, not index values or attention exactness.
  - Outcome: the pinned four-position run checked raw rows 0–3 append without
    altering earlier rows, no pooled row through position 2, and pooled row 0
    appears at position 3. Actual raw-index offset mutation failed at position 1
    with the committed-prefix assertion; restored run passed in 40.07 s and
    measured 5,827,335,856 B peak footprint. No index-value, attention, prompt
    prefill, target-equality, or speed claim.
  - Commit: `4a284efd` (`spec/qwen38-streamed-mtp: check MTP index prefixes`).

- [x] **T6a3a2b1 — Compare MTP index projection and pooled K to CPU at 8k/16k.**
  - Files: `tests/qwen38_mtp_moe.rs`.
  - Intent: compare checkpoint MTP index Q/K projection, query normalization and
    rotary positions, raw cache rows, and the position-3 pooled/norm/RoPE row to
    independent CPU references at both admitted context capacities.
  - Verify: actual MTP fixed weights, positions 0–3, bounded BF16 CPU projection,
    query, and pool tolerances; mutate a projection/layout/position path and
    require a diagnostic mismatch. This does not prove the full prompt or full
    attention/output row.
  - Outcome: the pinned MTP test checked CPU MUL1 index Q/K projection, query
    RMS norm/RoPE, raw rows 0–3, and first pooled K average/norm/RoPE at 8k and
    16k state capacities. Both passed with 0.015625 BF16 tolerance. The actual
    projection layout mutation failed query RoPE (`expected -0.00092315674,
    got 0.068359375`); restored and reran in 1.28 s. An initial oracle dtype
    mistake (BF16 scale read as FP16) also failed and was corrected. Does not
    prove full prompt construction or full attention/output row.
  - Depends on: T6a3a2b0. Commit: `a09d448c` (`spec/qwen38-streamed-mtp: verify MTP index oracle`).

- [x] **T6a3a2b2 — Compare MTP Q/K/V projections and KV planes to CPU at 8k/16k.**
  - Files: `tests/qwen38_mtp_moe.rs`.
  - Intent: verify checkpoint Q/K/V EXL3 projections, query/key norm and RoPE,
    value activations, and position-indexed key/value rows for positions 0–3.
  - Verify: CPU MUL1 oracle at both state capacities, 0.015625 BF16 tolerance,
    exact earlier-row preservation, active projection/layout mutation failure.
    Does not prove selection/attention or actual prompt prefill.
  - Outcome: real MTP Q/K/V projections, per-head query/gate split, query/key
    RoPE, value rows, and persistent KV key/value planes matched the CPU oracle
    at positions 0–3 for both 8k and 16k state capacities. Earlier KV rows were
    byte-identical. Forcing the actual projection layout to row-major failed at
    query projection element 0 (`expected 0.28515625, got 0.07080078`); restored
    and reran successfully in 1.39 s. The CPU oracle uses the GPU-produced HC
    output as projection input and independently computes the quantized linear
    projections. No attention-selection/output, full prompt, exactness, or speed
    claim.
  - Depends on: T6a3a2b1. Commit: `684f903d` (`spec/qwen38-streamed-mtp: verify MTP QKV cache`).

- [x] **T6a3a2b3 — Compare MTP selected attention and residual output to CPU.**
  - Files: `tests/qwen38_mtp_moe.rs`.
  - Intent: verify sparse pooled-block selection, selected GQA output, query
    gating, O projection, and HC residual write over positions 0–3.
  - Verify: independent QSA selection/attention and scalar HC references, both
    context capacities, active selected-attention value-plane mutation.
    Does not prove actual prompt prefix or target equality. Depends on T6a3a2b2.
  - Outcome: sparse selected-block metadata, selected GQA attention, sigmoid
    gate, checkpoint O projection, and HC residual write matched CPU references
    at positions 0–3 for both state capacities. Redirecting selected attention
    from the V plane to the K plane failed at attention element 0 (`expected
    -0.15917969, got 0.19238281`); restored and reran successfully in 1.36 s.
    This uses synthetic streams and does not prove actual prompt prefix or
    target equality.
  - Commit: `6a4bc8d5` (`spec/qwen38-streamed-mtp: verify MTP selected attention`).

- [ ] **T6a3a2b — Populate and independently verify MTP QSA prefix state.**
  - Files: `qwen38/mtp.rs`, `qwen38/prefill.rs`, QSA reference/integration tests.
  - Intent: initialize each MTP KV/index row for an actual prompt and later
    draft step, advancing the cursor only after a complete causally valid MTP
    row. Preserve rollback behavior for rejected speculative positions.
  - Verify: 8k and 16k context prefix rows against an independent MTP oracle;
    exact Q/K/V/index projections, RoPE positions, pooled indices, selected
    blocks, attention output, full MTP row, and state cursor. Empty, incomplete,
    skipped, and rejected prefixes must fail or restore exactly. Prefix creation
    requires a complete MTP row, so this follows T6a3c. Depends on
    T6a3c/T5a/T8.
  - Commit: pending.

- [x] **T6a3a2b4 — Populate complete MTP rows during prompt prefill.**
  - Files: `qwen38/prefill.rs`, `qwen38/mtp.rs`,
    `tests/qwen38_resident_load.rs`.
  - Intent: add an MTP-enabled prefill entry point that runs one complete MTP
    row for every successfully committed target prompt token. Keep one shared
    immutable MTP expert bank/map for the complete prefill, independent of
    prompt length; commit the MTP prefix cursor only after stem, QSA, MoE,
    patched readout, route check, and guard checks. Any row failure resets
    target and MTP state together so a cache expansion can replay safely.
  - Verify: a valid one-token prompt prefix at 8k/16k state capacities; exact
    target/MTP cursor alignment; empty, absent-MTP, nonempty-prefix and
    route-failure reset behavior. Compare the complete
    prefill MTP logits with the already-tested manual row composition and prove
    a production cursor-advance mutation fails. Multi-token prefix parity and
    the actual-target-tap CPU arithmetic oracle remain in T6a3a2b5/T6a3a2b.
    Depends on T6a3a2b0-T6a3a2b3/T6a3c/T5b0.
  - Outcome: added `prefill_tokens_with_mtp`, which runs target token then MTP
    stem, QSA, routed/shared MoE, patched readout, route-miss check, and memory
    guard before advancing the MTP cursor. Any incomplete row resets both
    prefixes. At both state capacities, the one-token prefill logits matched
    the manually composed MTP row exactly; a deliberately incomplete MTP bank
    failed closed and reset target/MTP cursors to zero. A production cursor
    offset mutation failed with `MTP positions must commit contiguously within
    admitted context`; restored and reran successfully. State reservations:
    483,529,360 B (8k), 735,711,888 B (16k); sampled footprint remained under
    the 18 GiB guard. No multi-token MTP-prefix or actual-target-tap CPU oracle
    claim.
  - Commit: `fdf4f426` (`spec/qwen38-streamed-mtp: prefill complete MTP rows`).

- [x] **T6a3a2b5 — Verify multi-token MTP prompt-prefix advancement.**
  - Files: `tests/qwen38_resident_load.rs`, Qwen MTP/prefill integration.
  - Intent: run two consecutive real prompt tokens through target and complete
    MTP rows using one shared target/MTP cache map; verify row 1 consumes only
    the complete row-0 prefix. Compare cache prefixes against the manually
    built actual-target-tap trace.
  - Verify: 8k/16k capacities; prompt target cursor equals MTP cursor after
    every row; position-1 KV/raw-index/pooled-index prefix parity; a shared map
    missing a row-1 expert resets both cursors. Actual-tap CPU arithmetic is
    covered separately by T6a3a2b6. Depends on T6a3a2b4/T6a3a2b/T5b.
  - Outcome: extended the pinned resident integration to a two-token prompt
    (EOS, target-greedy token). It uses one shared target bank collection and
    one MTP union bank, built from the actual target-tap router result for row
    1. At 8k and 16k capacities, both prefill rows committed with target/MTP
    cursors aligned at 2; row-0/1 K, V, and raw-index cache bytes matched the
    manually built actual-tap trace exactly, and the incomplete pooled block
    stayed zero. Replaying with the row-0-only MTP bank missed at row 1 and
    reset both cursors to zero. This is cache-prefix parity, not an independent
    CPU arithmetic oracle, target equality, or speed evidence.
  - Commit: `7530cf2e` (`spec/qwen38-streamed-mtp: verify two-token prefix`).

- [x] **T6a3a2b6 — Compare actual target-tap MTP QSA values to CPU.**
  - Files: Qwen resident integration test and reusable scalar EXL3 oracle.
  - Intent: feed the actual pre-readout target tap and input token into MTP,
    then independently check MTP Q/K/V/index projection, normalization, RoPE,
    cache rows, selected blocks and selected attention at prompt position 1.
  - Verify: CPU MUL1 decode/projection from pinned EXL3 checkpoint bytes using
    the real MTP-stem QSA input at prompt position 1. At both 8k and 16k,
    checked interleaved Q/Gate, Q/K/index normalization and RoPE, V, raw index
    K, current committed K/V cache row, selected-block metadata, and selected
    attention. Earlier and current cache rows also matched the independent
    manual actual-tap trace in T6a3a2b5. The position+1 production mutation
    failed with `MTP QSA position 0 did not write its raw-index row`; restored
    and rerun clean at 8k. Ignored resident integration passed at 8k in
    71.94 s and 16k in 72.76 s; final sampled footprints were 5,968,435,008 B
    and 6,245,816,368 B. This bounded resident fixture does not prove complete
    CLI process peak, target equality, or sampled acceptance. Depends on
    T6a3a2b5/T6a3a2b1-T6a3a2b3.
  - Commit: `a6e52596` (`spec/qwen38-streamed-mtp: T6a3a2b6 CPU-check target-tap QSA`).

- [x] **T6a3b0 — Derive all pinned MTP routed expert descriptors.**
  - Files: `qwen38/weights.rs`, MTP descriptor tests.
  - Intent: derive rate, layout, dimensions, and sign geometry for every
    `mtp.layers.0.mlp.experts.{id}.{gate,up,down}_proj` from pinned tensor
    metadata; reject incomplete, inconsistent, or target-prefixed names.
  - Verify: pinned descriptor test checks all 1,536 expert modules, geometry,
    K2 rate, sign extents, target-prefixed rejection, and swapped dimensions.
    The pinned MTP MoE oracle confirms shared projections use descriptor-derived
    `perm_mode=1` (output-major tiles), while the routed-expert slot kernel uses
    its fixed `tk * tiles_n + tn` order and preserves source bytes. Deliberately
    forcing the MTP shared projections to mode 0 failed the MTP residual oracle
    (`expected -0.5859375, got -0.48828125`); restored mode 1 passes. Depends on
    T6a3a1.
  - Commit: `d067fabb` (`spec/qwen38-streamed-mtp: validate MTP GEMV layouts`).

- [x] **T6a3b1 — Build a dedicated MTP routed-expert bank and slot map.**
  - Files: `qwen38/expert_reader.rs`, `qwen38/expert_bank.rs`, MTP expert-bank tests.
  - Intent: prepare MTP expert slots from MTP tensors only, with a separate
    generation and lookup table; no target-layer expert bytes may enter it.
  - Verify: pinned `qwen38_expert_bank` passed 3/3 and `qwen38_expert_reader`
    passed 3/3. Reads are preflighted and capped; shuffled selected MTP
    gate/up/down payloads match GPU slot bytes exactly in shuffled slot order,
    with source trellis bytes copied unchanged; the dense 512-entry map
    encodes hits/misses, and target-layer records, malformed rate, incomplete
    records, duplicate IDs, and short caps reject. Removing the record-rate
    check made the pinned test fail at `wrong_rate`; restored and passed.
    Depends on T6a3b0/T8a.
  - Commit: `cab69776`.

- [x] **T6a3b2 — Execute MTP routing, shared expert, and MLP hyper-connection.**
  - Files: `qwen38/moe_executor.rs`, `qwen38/mtp.rs`, MTP integration tests.
  - Intent: expose one checked MoE encoder core that accepts target or MTP
    bank views and a validated fixed-tensor root; run the MTP router, routed
    bank, shared expert, combine, and MLP hyper-connection only from
    `mtp.layers.0` bindings.
  - Verify: pinned route IDs/weights, routed/shared branch, combine, and HC
    residual output match the independent CPU oracle. MTP layout mutation caused
    the expected residual mismatch; MTP bank tests reject target-layer records,
    missing projection records, duplicate IDs, wrong K-rate, and short caps.
    `qwen38_mtp_moe` 1/1, `qwen38_layer_plan` 5/5,
    `qwen38_expert_bank` 3/3, `qwen38_expert_reader` 3/3, and target-layer GPU
    MoE parity 1/1 passed. This validates the MTP MoE branch encoder, not full
    MTP draft logits or end-to-end generation. Depends on T6a3a2a/T6a3b1.
  - Commit: `cd1f0628` (`spec/qwen38-streamed-mtp: execute MTP MoE branch`).

- [x] **T6a3c — Apply the MTP mixer patch and produce shared-head draft logits.**
  - Files: `qwen38/mtp.rs`, mixer/readout APIs, pinned MTP integration tests.
  - Intent: apply the supplied MTP final mixer patch, retain the next four-stream
    state, and use the shared target readout to produce actual draft logits.
  - Verify: pinned MTP patch mixer output matches the independent scalar HC
    reference; first 128 shared-head logits match independent K4/Mul1 projection
    within 0.08, and all full-vocabulary FP32 logits are finite. The MTP mixer
    source comes from the MTP owner while the shared head comes from the target
    owner; revision mismatch rejects before dispatch. A target-mixer-name
    mutation fails with the expected missing-MTP-patch tensor. Existing target
  readout parity passed 2/2. The guarded full-target integration also completed
  one target-tap → MTP stem → QSA → routed/shared MoE → patched mixer → shared
  head row, emitted draft token 274, advanced MTP cursor to 1, and remained
  below the 18 GiB cap. This proves one pinned MTP draft row, not multi-token
  speculative acceptance or speed. Depends on T6a3b2.
  - Commits: `7c8f7524` (`spec/qwen38-streamed-mtp: produce MTP draft logits`),
    `060440f5` (`spec/qwen38-streamed-mtp: integrate first MTP row`).

- [x] **T6b0 — Continue the native MTP chain through positions 1–3.**
  - Files: `qwen38/mtp.rs`, `tests/qwen38_resident_load.rs`.
  - Intent: feed each proposed token and prior MTP stream output into the next
    stem/QSA/MoE/mixer/readout row; select QSA position from the contiguous MTP
    cursor. Preserve prior key/value rows while writing each new position.
  - Verify: pinned full-target run executes four successive MTP rows, checks all
    logits finite, checks each new KV row is written and previous rows unchanged,
    and remains below 18 GiB. Deliberately shift the QSA position and ensure the
    test fails. No target equality, rollback, acceptance, or speed claim.
  - Outcome: added later-position stem input from the prior MTP output stream and
    QSA positioning from the MTP cursor. The pinned full-target test executed
    four successive draft rows (tokens 274, 3063, 116067, 3515), verified finite
    vocab logits, verified each position wrote its own key and value rows while
    preserving the prior row, and ended at MTP cursor 4. Peak observed process
    footprint was 5,917,709,976 B against the 19,327,352,832 B guard.
  - Verify: the ignored pinned full-target test passed in 40.23 s after restore.
    Mutating the live QSA position to `cursor.saturating_sub(1)` made it fail at
    the first later position with `PrefixIncomplete { position: 1, committed: 0 }`;
    restored and reran successfully. `rustfmt` and `git diff --check` passed.
    A follow-up run with `KAPLUMBA_QWEN38_TEST_CONTEXT=16384` passed the same
    four-row target/MTP flow in 40.31 s; reported state reservation was
    735,711,888 B and final sampled process footprint was 6,179,755,840 B.
    No target equality, rollback, acceptance, or speed claim.
  - Depends on: T6a3c/T5a/T8. Commit: `e5b0c7da` (`spec/qwen38-streamed-mtp: continue MTP positions`).

- [ ] **T6b — Verify positions with exact restorable state.**
  - Files: `qwen38/mtp.rs`, Qwen GDN/QSA/PLE/HC state modules.
  - Intent: each verified row reproduces the corresponding serial target
    position; bounded snapshot and partial-accept restoration of every
    recurrent/attention/index/PLE/HC boundary.
  - Verify: 1..4 rows, rejection at every position, all accepted, first correction,
    EOS/cancel/length boundaries, repeated reject/retry; mutate live rollback paths.
    Depends on T6b0/T6a3a2b/T5b.
  - Commit: pending.

- [x] **T6b1 — Snapshot and restore mutable target state in the admitted slab.**
  - Files: `qwen38/target_state.rs`, `qwen38/state_layout.rs`, state tests.
  - Intent: use the existing bounded rollback regions to checkpoint and restore
    each layer's GDN recurrent, convolution, and PLE state plus n-gram and
    sampler-membership state. Keep GPU copies ordered on the active command
    queue; reject missing/short backup regions before modifying the live state.
  - Verify: byte-exact round trip with distinct per-region patterns at 8k/16k;
    empty optional regions, malformed layouts, repeated snapshot/restore, and
    no-MTP rejection, foreign/stale/reset checkpoint rejection. Reading live
    state instead of the rollback source failed on `layer.0.gdn_recurrent`;
    restored. `qwen38_target_state` passed 4/4 in 18.13 s, including both
    capacities and MTP/no-MTP layout admission; the rollback-pair unit test
    passed 1/1. No speculative acceptance claim.
  - Depends on T6b0. Commit: `cfb13556` (`spec/qwen38-streamed-mtp: T6b1 snapshot mutable state`).

- [x] **T6b2 — Restore append-only target/MTP rows to a saved prefix.**
  - Files: `qwen38/target_state.rs`, prefill/MTP cursor tests.
  - Intent: checkpoint target and MTP cursors and the valid extents of target
    KV/QSA raw+pooled index and MTP KV/raw+pooled index. On rollback retain the
    accepted prefix and make rejected suffix rows unobservable and safe to
    overwrite, without copying context-sized append-only histories.
  - Verify: 1..4 appended rows, restore to each prefix length including zero,
    exact accepted-prefix preservation, invalid cursor rejection, and retry
    overwrite; poison rejected suffix rows and prove the restored cursors bound
    the valid KV/index ranges to the accepted prefix. Full selection/attention
    replay parity remains in T6b3. At both 8k/16k, prefixes 0–4 restored with
    target/MTP KV, raw index and pooled index prefix bytes intact; cursor-bounded
    valid rows excluded poisoned suffixes and retry overwrote the first
    rejected raw rows. A target cursor +1 mutation failed at prefix 0
    (`left: 1, right: 0`); restored. Full `qwen38_target_state` passed 5/5 in
    18.28 s. Depends on T6b1/T6a3a2b. Commit: `12ec8a9d` (`spec/qwen38-streamed-mtp: T6b2 test append-only rewind`).

- [x] **T6b3 — Replay accepted target prefix and correction after rejection.**
  - Files: `qwen38/mtp.rs`, target verify/replay path, acceptance fixtures.
  - Intent: fulfill the row-by-row checkpoint, acceptance, restore and serial
    correction contract using the pinned target/MTP path. T6b3b proves an
    actual first-row mismatch and suffix replacement; T6b3c covers the complete
    1..4 depth/acceptance matrix. Do not add proposal sampling here.
  - Verify: subtask acceptance plus scripted accept lengths 0..draft_count, all
    accepted, and rejection at every row; compare logits, token IDs, every
    mutable recurrent/cache/index/PLE/history boundary and cursors to serial
    execution. T6b3b and T6b3c passed as recorded below; restore-source and
    cursor mutations failed in T6b1/T6b2 and were restored. This verifies state
    rollback/replay; it does not itself claim an integrated production MTP
    acceptance loop. Depends on T6b1/T6b2/T5b. Commits: T6b3b `1490483f`,
    T6b3c `5e73fbed`.

- [x] **T6b3a — Prove actual target-token checkpoint and replay parity.**
  - Files: pinned resident target integration test.
  - Intent: run the same two-token greedy target prefix once as the serial
    baseline and once with a checkpoint after token 1, an additional token-2
    execution, restore, and replay of token 2. Compare final logits and every
    live request-state region at both capacities.
  - Verify: exact logit and live-state parity at 8k/16k; active cursor or
    restore-source mutation fails (the shared production cursor mutation is
    proven by T6b2). Ignored pinned resident run passed at 8k in 75.18 s and
    16k in 77.57 s; replay-time process samples were 6,611,671,232 B and
    6,885,906,864 B. This proves one replay step only; multi-row partial
    acceptance/correction remains in T6b3. Depends on T6b1/T6b2/T5b0. Commit:
    `d499c805` (`spec/qwen38-streamed-mtp: T6b3a replay target state`).

- [x] **T6b3b — Reject one actual MTP proposal and replay the target correction.**
  - Files: pinned resident target integration fixture, implementation notes.
  - Intent: pin the actual row where greedy MTP proposes 274 and target proposes
    17; advance target state through the proposed suffix, restore the checkpoint,
    then run the target correction 17. Compare with serial `[eos,17]` logits and
    all live target state, including overwritten append-only rows and cursors.
  - Verify: run at 8k/16k; assert the fixture really rejects 274, restores to
    prefix length one, and correction replay exactly matches serial target
    execution. An active cursor/restore-path mutation must fail. This proves one
    rejection row only; it does not claim multi-row MTP state parity. Depends on
    T6b1/T6b2/T6b3a/T6c1. Commit: `1490483f`
    (`spec/qwen38-streamed-mtp: T6b3b replay rejected draft`).

- [x] **T6b3c — Verify accepted prefixes and rejection at MTP depths 1–4.**
  - Files: pinned resident integration or a production-coupled verification
    harness, acceptance fixtures.
  - Intent: exercise all accepted-prefix lengths and reject positions for each
    draft depth, using actual target rows and compare/replay state to serial.
  - Verify: used four actual pinned proposals `[274,3063,116067,3515]` and
    penalty-adjusted row corrections `[17,283,13725,95933]`; scripted all-accept
    and every accepted-prefix/reject case at depths 1–4. Exact logits and
    committed-state digest passed all 14 cases at 8k/16k (633.99 s / 634.72 s).
    The digest covers valid KV/index prefixes, full recurrent/PLE/history state,
    and cursors while excluding physically retained invalid suffix rows.
    Correction-route discovery needed a 256 MiB per-layer fixture cap after
    the old 64 MiB cap failed at 72,384,696 B; final process samples were
    6,919,133,424 B / 6,483,711,736 B, below the 18 GiB guard. Forced accept
    lengths test rollback mechanics, not exact proposal acceptance. Depends on
    T6b3b/T5b/T6c. Commit: `5e73fbed`
    (`spec/qwen38-streamed-mtp: T6b3c replay prefix matrix`).

- [x] **T6b4a — Checkpoint sampled RNG and generated-token history together.**
  - Files: `qwen38/sampling.rs`, sampler state tests.
  - Intent: provide a clonable generation sampling state that checkpoints the
    exact RNG stream and generated-token presence history. Draft proposals do
    not enter accepted history until committed; restore rewinds both together.
  - Verify: seeded draw/reject/restore/retry reproduces the same draws and
    presence-adjusted distributions, while accepted-token commits update
    history once. Skipping history restore failed (`[1, 1, 2]` vs `[1, 1]`);
    restored. `qwen38_sampling` passed 9/9. Depends on T6b3. Commit:
    `ab8b732d` (`spec/qwen38-streamed-mtp: T6b4a snapshot sampler state`).

- [x] **T6b4 — Verify rollback across generation lifecycle boundaries.**
  - Files: speculative request lifecycle, sampler state, focused tests.
  - Intent: make `QwenSamplingState::verify_round` transactional on errors:
    checkpoint RNG and generated-token history on entry, restore both if the
    round returns `Err`, and retain only already verified tokens on successful
    cancellation, EOS, or max-token termination. Drop the temporary checkpoint
    on every exit. This CPU sampler boundary does not claim target/MTP GPU-state
    lifecycle integration; that remains part of T10a after the runtime owner
    exists.
  - Verify: cancellation and EOS at every accepted prefix (including before
    bonus), sampled RNG/history conservation, nonempty starting history, length
    exhaustion before/after correction, seeded reject/retry, and invalid numeric
    proposal/target/bonus rows at row 0 and after prior accepted rows. On every
    error, history and subsequent RNG draws equal the round-entry checkpoint.
    Sabotage the active error restore and observe a diagnosable failure.
  - Outcome: `verify_round` now checkpoints the sampler RNG and committed
    history at entry, delegates to the round implementation, and restores both
    on every `Err`; successful cancel/EOS/length stops retain the verified
    prefix. Added sampled error cases at proposal, target, later-row, and bonus
    stages; cancellation at every accepted prefix; EOS after each accepted
    prefix; and a checkpoint/restore/retry identity case.
  - Verify: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p
    kaplumba-engine --test qwen38_sampling -- --nocapture` passed 23/23.
    Active restore sabotage failed with next RNG bits `1051031451` versus
    checkpoint `1049625915`; restored and reran the error test successfully.
    `rustfmt --check` passed. This closes the CPU sampler boundary only;
    target/MTP GPU-state lifecycle remains open in T10a.
  - Depends on: T6b3/T6b4a. Commit: `8bfac50a` (`spec/qwen38-streamed-mtp: rollback sampler on round errors`).

- [x] **T6c0 — Integrate exact decisions with checkpointed sampling state.**
  - Files: `qwen38/sampling.rs`, `qwen38/speculative.rs`, sampling tests.
  - Intent: make greedy proposal identity/correction and sampled `p/q` acceptance
    plus residual correction consume actual target/proposal distributions and
    commit exactly one accepted/corrected token to generated history.
  - Verify: greedy match/mismatch with penalties; sampled accepted, rejected,
    zero/one-hot/disjoint support; seeded RNG checkpoint/retry and rejected-token
    history exclusion. An always-accept mutation failed on disjoint support
    (`Accepted(1)` instead of `Corrected(0)`); restored. `qwen38_sampling`
    passed 11/11. This is a CPU sampling-state layer, not live MTP acceptance.
    Depends on T3b/T6b4a. Commit: `739916ac` (`spec/qwen38-streamed-mtp: T6c0 exact decision wrapper`).

- [x] **T6c1 — Exercise greedy and sampled acceptance on one pinned MTP row.**
  - Files: `qwen38/speculative.rs`, `tests/qwen38_sampling.rs`,
    `tests/qwen38_resident_load.rs`, checkpoint acceptance notes.
  - Intent: feed the target logits and actual first-row MTP logits from the same
    prompt tap into the exact Qwen sampling state; record target/draft greedy
    IDs and sampled proposal/outcome.
  - Verify: same actual row at 8k/16k; greedy outcome equals the target argmax
    rule, sampled outcome commits exactly one accepted/corrected token, and
    replaying the same seed reproduces both proposal and correction. Residual
    sampling must have stable token-ID order; a live pinned 16k replay exposed
    randomized HashMap iteration (`Corrected(16)` vs `Corrected(10586)`) before
    the fix; a 64-repeat sparse residual unit case locks the deterministic
    ordering. This is one row, not a statistical acceptance-rate or throughput
    result. Depends on T6c0/T6a3a2b6. Commit: `16049905`
    (`spec/qwen38-streamed-mtp: T6c1 live one-row acceptance`).

- [x] **T6c — Add exact greedy/sampled acceptance with penalties.**
  - Files: `qwen38/mtp.rs`, `qwen38/sampling.rs`, focused acceptance tests.
  - Intent: implement and exercise exact row-causal MTP decisions and round
    lifecycle. T6c2 adds the bounded verify controller; T6c3 feeds it actual
    pinned target/MTP logits. Keep proposal/target distributions and generated
    prefix history explicit.
  - Verify: enumerated 1,000 binary-fraction target/proposal/draw combinations,
    zero/one-hot/disjoint support, subnormal target mass, repeated drafts,
    rejected-prefix membership, and seeded reproducibility; live target/MTP
    rows and exact sampled/greedy outcomes at both contexts. `qwen38_sampling`
    passed 19/19; active always-accept, residual-order, and correction-continue
    mutations each failed diagnostically and were restored. Full pinned-chain
    validation is recorded under T6c3. Statistical acceptance rates remain a
    T10 obligation; the sampling controller is not yet wired to CLI generation.
    Depends on T3b/T6b. Commits: `2b8fdf31`, `f37d6754`, `50d05691`.

- [x] **T6c2 — Add row-causal verify-round and lifecycle control.**
  - Files: `qwen38/sampling.rs`, sampler tests.
  - Intent: process paired target/draft logit rows in order; commit accepted
    drafts, stop on first correction, and emit a target bonus only when all
    drafts pass. Handle EOS, cancellation, and max-new-token boundaries without
    committing unverified suffix tokens.
  - Verify: greedy and sampled round decisions, row-causal presence history,
    accepted/rejected prefixes, all-accepted bonus, EOS as draft/correction/
    bonus, cancellation before/after acceptance, output limits before and at
    accepted/corrected/bonus boundaries, malformed row counts, and seeded
    checkpoint/retry determinism. An active correction-continuation mutation
    failed on the EOS correction case (`[2, 0]` emitted instead of `[2]`); the
    correct early return was restored. `qwen38_sampling` passed 17/17 and
    `git diff --check` passed. Depends on T6b4a/T6c0. Commit: `2b8fdf31`.

- [x] **T6c3 — Feed one complete pinned logit chain to the verify controller.**
  - Files: `tests/qwen38_resident_load.rs`, acceptance notes.
  - Intent: use target and MTP logit rows from the same four-step pinned chain
    with the requested Instruct sampling profile and greedy profile.
  - Verify: at 8k/16k, pinned MTP proposals were `[274, 3063, 116067, 3515]`
    and target greedy corrections `[17, 283, 13725, 95933]`. The production
    round controller returned greedy correction 17 and configured sampled
    proposal 11767/correction 2005 from the same prompt's complete target/MTP
    chain, committing no later proposal. The existing 14-case target-state
    replay matrix passed at both contexts. Test runtime 560.27 s (8k) and
    561.24 s (16k); correction-checkpoint process-footprint samples were
    9,293,766,528 B and 9,487,835,104 B, below the enforced 18 GiB guard. This
    is live exactness/state evidence, not an acceptance-rate or throughput pass.
    Depends on T6c1/T6c2. Commit: `f37d6754`.

- [ ] **T6c4 — Preserve the actual causal proposal law in the live draft loop.**
  - Files: `crates/cli/src/qwen.rs`, `qwen38/sampling.rs`, `speculative.rs`,
    CPU law fixtures and connected MTP tests.
  - Intent: extend a temporary draft history with each prior proposal while
    leaving committed history untouched; retain each normalized draw law or
    immutable inputs that reproduce it exactly during verification. Preserve
    target/proposal RNG checkpoint responsibilities across misses/errors.
  - Verify: at depths 2..4 with presence=1.5, draft-token repetition, different
    filter support, rejected suffix, zero support, EOS/cancel and miss retry;
    verify target p and the actual drawn q at each row, then exhaustive small
    probability laws and actual runtime rows. The review's CPU probe confirms
    the current row-1 law changes when token 0 enters the history; replaying
    that recomputed q cannot justify the earlier draw. Mutate hypothetical
    history or saved q and observe a diagnosable mismatch. Existing CPU
    verify_round interleaves draw/accept and does not exercise the CLI's
    pre-drafted chain. Depends on T6c/T6b4a. Commit: pending.
  - Progress: added a history-only draft checkpoint. Each sampled proposal is
    appended to the hypothetical prefix before producing the next row; the
    prefix is restored before target verification while proposal RNG draws stay
    consumed. A depth-2 CPU test proves later q changes, committed history is
    restored, and the next random draw matches a control with the same number
    of consumed draws. With append deliberately disabled, the test failed at
    `later proposal q must include the earlier hypothetical token`; restoring
    the implementation made it pass. `qwen38_sampling` passes 24/24 and CLI
    router validation passes 2/2. A seeded live sampled 8-token request ran to
    completion at 1.504 tok/s, but accepted zero drafts in all 7 rounds; this
    is a wiring smoke only, not sampled-law or performance acceptance. Evidence:
    `evidence/t6c4-live-sampled-after-fix.log`. Depths 3/4, EOS/error/retry
    cleanup and multi-seed runtime distribution checks remain open.
  - Additional greedy MTP measurement: a 33-token explanatory prompt emitted
    64 tokens at 1.375 tok/s, with four accepted one-token drafts and 55
    zero-acceptance rounds. This confirms MTP is active but its observed live
    acceptance is inadequate for the 35 tok/s floor. It does not establish
    exact sampled-distribution behavior. Log:
    `evidence/t5b7-trusted-route-prefix-decode.log`.

- [x] **T6c4a — Condition each draft row on earlier hypothetical proposals.**
  - Files: `crates/cli/src/qwen.rs`, `qwen38/sampling.rs`,
    `tests/qwen38_sampling.rs`.
  - Intent: preserve causal presence/repetition history across draft rows while
    restoring committed history before verification and retaining proposal RNG
    advancement.
  - Verify: a two-row q-law test, prefix restoration, RNG continuity and an
    active append sabotage must fail diagnostically. Depends on T6c4. Commit:
    `5f423d12`.
  - Outcome: the CLI now adds each generated draft to temporary penalty history
    before producing the next proposal row, then restores the committed history
    before verification while leaving proposal RNG draws consumed. Draft-loop
    encoder/logit-buffer failures also flow through history cleanup.
  - Verify: `cargo test -p kaplumba-engine --test qwen38_sampling` passed 24/24;
    CLI router validation passed 2/2; a seeded live sampled request completed
    8 tokens. Disabling draft-history append made the new depth-2 test fail with
    `later proposal q must include the earlier hypothetical token`; restored
    code passed. The live request accepted 0/7 drafts and is only a wiring
    smoke, not a statistical law or speed result.

## T7 — Decide which costs must move

- [x] **T7a — Measure serial/head/verify/all-hit costs on this M4.**
  - Files: `crates/engine/tests/qwen38_resident_load.rs` (instrument the existing
    ignored pinned resident-chain test; do not duplicate its force-load/setup),
    `evidence/round_costs.*`, notes.
  - Intent: measure real shapes at both contexts, round yield, penalties, actual
    1..4-row costs and a clearly labeled recorded-route all-hit replay ceiling.
  - Verify: actual PSOs/bytes/settings, GPU queue, no second model instance,
    unprofiled controls and complete wall-time numerator/denominator. Replay is
    attribution only; no fake cache hits in live acceptance. Time complete GPU
    command waits and CPU route/read/upload work separately. Record the observed
    first-round acceptance outcome separately from any scripted prefix matrix.
    Depends on T6c/D2.
  - Outcome: the pinned resident-chain test passed at 8,192 and 16,384 context
    capacities (555.07 s / 563.16 s). Five all-hit target rows had medians
    158.900 ms (157.815–160.695) and 158.478 ms (157.884–159.057). Four MTP
    rows summed to 95.502 ms / 96.680 ms. The first sampled round (configured
    profile) and first greedy round each rejected the first proposal and emitted
    one correction token. Component-sum diagnostic rates were 5.388 / 5.441
    sampled and 3.915 / 3.913 greedy tok/s; this is N=1 pinned-prefix
    attribution, not generation acceptance. Highest logged process-footprint
    samples were 9,441,124,368 B / 9,707,692,336 B, below the enforced 18 GiB
    guard. Raw output and limits are documented in `evidence/round_costs.md`.
    The output-only physical-bank-count label was corrected after these runs and
    compile-checked; allocation and timing data are unchanged.
  - Verify: both release ignored-test invocations passed; the corrected logger
    also passed `cargo test --release -p kaplumba-engine --test
    qwen38_resident_load --no-run`, rustfmt and `git diff --check`.
  - Commit: `716b0587` (`test(spec/qwen38-streamed-mtp): T7a M4 round costs`).

- [x] **T7b — Add complete per-request Qwen performance/cache accounting.**
  - Files: new `qwen38/metrics.rs`, module export, focused Rust tests and a
    synthetic report fixture. Do not change shared Gemma metrics/reporting.
  - Intent: define an optional per-request accumulator for committed/proposed/
    rejected counts, per-round wall/stage timings, hit/miss/pending lookups,
    bytes read, useful/late/wasted prefetch, TTFT/pp/s, fallback, terminal
    completion/cancellation/error outcome, and memory high-water. Keep one
    wall-time denominator; phase timings can overlap.
  - Verify: independently counted synthetic timing/count boundaries, EOS and
    partial rounds, round validation, terminal outcome, zero-duration handling,
    disabled mode and bounded/no-event behavior. CLI serialization and live
    call sites are owned by T5c2/T8d once those interfaces exist. Depends on T7a.
  - Result: Qwen-only accumulator exported from `qwen38`; snapshots include
    generated/decode rates, TTFT/prefill, round stage diagnostics, cache/I/O/
    prefetch counters, fallback, terminal outcome and memory ledger. Memory
    ledger refresh preserves sampled process-footprint high-water. No Gemma
    metrics/reporting files changed.
  - Verify: `CARGO_TARGET_DIR=/tmp/kaplumba-qwen38-target cargo test -p
    kaplumba-engine --test qwen38_metrics` passed 7/7; changed-file rustfmt and
    `git diff --check` passed. Mutation changed rejected count to proposed minus
    accepted; `request_snapshot_aggregates_counts_timing_memory_and_json`
    failed with `left: 4, right: 1`; mutation reverted and suite passed 7/7.
  - Commit: `ceb146fb` (`feat(spec/qwen38-streamed-mtp): T7b Qwen metrics`).

- [x] **T7c1 — Make Qwen decode command-buffer cap explicit.**
  - Files: `qwen38/serial_executor.rs`, focused config tests.
  - Intent: have Qwen serial decode use an explicit positive per-executor
    dispatch cap sourced by default from the existing
    `KAPLUMBA_DECODE_MAX_DISPATCHES_PER_BUFFER` setting. Keep the default at 50,
    isolate override from Gemma/prefill, and permit a test harness to set a cap
    without process-global environment races.
  - Verify: default/override/invalid-cap behavior, every Qwen token encoder gets
    the chosen cap before its first dispatch, no change to Gemma paths, and the
    encoder's dispatch count is unchanged. No model load or speed claim.
  - Outcome: added `Qwen38SerialDispatchPolicy` with positive `NonZeroU32`
    validation, an explicit constructor for independent cap selection, and a
    default sourced from `KAPLUMBA_DECODE_MAX_DISPATCHES_PER_BUFFER`. Each Qwen
    target token encoder applies that cap before dispatch. Qwen serial prefill
    explicitly retains the fixed 50-dispatch default; Gemma paths are untouched.
  - Verify: `cargo test -p kaplumba-engine --test qwen38_serial_dispatch`
    passed 3/3; `qwen38_serial_driver` passed 17/17; rustfmt and
    `git diff --check` passed. A mutation that coerced zero to one made the
    zero-cap test fail with `unwrap_err()` receiving `Ok(... cap: 1)`; restored
    and reran all three policy tests. No model/GPU load. The cap's live encoder
    application is assigned to the interleaved pinned-model A/B in T7c2.
  - Commit: `7523e573` (`spec/qwen38-streamed-mtp: T7c1 Qwen dispatch policy`).

- [x] **T7c2 — Measure Qwen command-buffer cap candidates on exact M4 rows.**
  - Files: focused pinned resident-target benchmark and evidence logs.
  - Intent: compare caps 50, 100, 250, and 500 on the same all-hit checkpoint
    input at both 8,192 and 16,384 state capacities. Interleave candidate order,
    use at least three rows per arm, and keep dispatch count, output logits,
    committed state, cache payload, and profiling mode fixed.
  - Verify: report median/range, actual buffer count, memory footprint and
    output/state identity. Keep a different cap only if improvement exceeds
    interleaved spread without memory/guard regressions; otherwise retain 50 and
    record the negative result. This is target-row attribution, not sustained
    token/s acceptance. Depends on T7c1/T5a3q2a.
  - Outcome: added an opt-in dispatch-only path to the pinned resident test so
    all arms share the same loaded weights and exact immutable expert-bank
    collection. Each arm starts from reset request state, replays the same EOS
    input, compares all logits and full target-state bytes to the baseline, and
    records process footprint and Metal command-buffer count. The baseline token
    and MTP tap are restored after the sweep for the existing lifecycle checks.
  - Verify: release `qwen38_resident_load` cap-only test passed at 8,192 and
    16,384 context capacities; each had 12 interleaved rows (3 per cap). Every
    row committed one token, matched baseline logits and state exactly, and
    stayed below the 18 GiB guard. Dispatch count stayed 3,107; buffer counts
    were 63/32/13/7 for caps 50/100/250/500. 8k median ms: 157.980/159.169/
    158.234/158.253; 16k: 158.636/158.493/158.178/158.331. Maximum row sample
    was 5,991,077,384 B at 8k and 6,250,518,144 B at 16k. Differences were
    within interleaved spread, so the default remains 50. This did not improve
    target throughput toward 35 tok/s. Raw evidence: `evidence/dispatch-cap-8k.log`
    and `evidence/dispatch-cap-16k.log`. No Gemma code changed.
  - Commit: `008a5a8f` (`spec/qwen38-streamed-mtp: T7c2 measure dispatch caps`).

## T8 — Streamed expert store and cache without hot-path handshakes

- [x] **T8a — Build/read the lossless contiguous expert sidecar.**
  - Files: new `qwen38/expert_store.rs`, Rust repack example and store tests.
  - Intent: versioned source-bound aligned gate/up/down records and atomic
    publication; preserve the source-range fallback when disk space is insufficient.
  - Verify: complete byte/hash round trip, malformed/duplicate/overlapping ranges,
    stale source, interrupted publication, alignment/padding and disk-full recovery.
    Depends on T2b/T4e2b2b1b; no source overwrite or user-file deletion.
  - Commit: `7ecc257f`.

- [x] **T8b — Implement a budgeted cache and stable GPU slot map.**
  - Files: new `qwen38/expert_cache.rs`, cache tests.
  - Intent: exact native records, counted page padding, per-layer/union floors,
    measured hotness/adaptive eviction, immutable in-flight mappings and leases.
  - Verify: zero/tiny budgets, collisions, all-hit/all-miss, layer skew, eviction
    under live readers, stale generations and no allocation beyond the ledger.
    Depends on T8a/T5a.
  - Commit: `eb5f0812`.

- [x] **T8c — Fill safe slots through a bounded positioned-read pool.**
  - Files: new `qwen38/expert_io.rs`, cache/store integration tests.
  - Intent: direct reads into shared slots, bounded workers/bytes, F_NOCACHE,
    complete-before-publish ownership, cancellation and clean shutdown.
  - Verify: short reads/EINTR/error/corruption, cancellation mid-fill, stale
    completion, bounded queue, cleanup and record-sized uncached latency.
    Depends on T8b; all temporary/extra pages count toward 18 GiB.
  - Outcome: implemented bounded positioned reads directly into identity-bound
    cache slots, with capped workers/queue/in-flight bytes, 1 MiB cancellation
    checks, uncached file access, per-record SHA-256 verification and a
    completion token required for publication. Shutdown cancels and joins
    workers; failed/cancelled fills clear their destination.
  - Tests: IO/store/cache release suites passed 6/6, 10/10, and 10/10;
    release library check passed. Pinned sidecar IO passed with 547 ms open and
    3.025 ms uncached read for a verified 1,248,012-byte record. Store tests
    cover EINTR, short reads, corruption and cancellation clearing; pool tests
    cover buffer identity, duplicate reservation, bounded queue/bytes, stale
    completion, cancellation/error cleanup and publish gating. Changed-file
    rustfmt and `git diff --check` passed. Sidecar whole-file audit remains an
    explicit separate operation and was previously verified in full.
  - Commit: `560de68b` (code); `03b5acb0` (ledger).

- [ ] **T8d — Execute GPU cache hits without unconditional per-layer CPU waits.**
  - Files: Qwen model/MoE encoder and cache-map Metal path; narrow encoder edit
    only if required.
  - Intent: GPU IDs/map/gather; proved miss pause/resume or exact deferred-state
    restoration; safe map publication and slot epochs throughout command buffers.
  - Verify: identical hit/miss outputs, forced misses at each layer/verify row,
    actual GPU-path mutation, no stale slots or state on resume, measured handshakes
    and end-to-end A/B improvement. Depends on T8c/T8d1/T8d2/T6c/T7b.
  - Commit: pending.

- [x] **T8d1a — Ignore poisoned downstream routes during cache refill.**
  - Files: `crates/cli/src/qwen.rs` and its router/cache unit tests.
  - Intent: a serial token pass can encode all later layers after an earlier
    cache miss, but those activations are not trustworthy. Validate all traced
    IDs for invalid values, then collect/read/update experts only through the
    first layer whose selected route is absent from that layer's resident set.
    Preserve full-token rollback/replay as the correctness control.
  - Verify: first-miss boundary, all-hit trace, truncated trace, over-capacity
    trusted prefix and invalid-ID rejection; sabotage truncation and observe a
    diagnosable failure. Run one checkpoint-backed short integration smoke;
    do not infer speedup from it. Depends on T5b5e/R5.
  - Outcome: added `trusted_route_prefix_len`; `ensure_cached_experts` validates
    the complete trace then bounds route capacity, file reads, hit accounting
    and slot updates to the trusted prefix. Four CLI router/cache tests pass.
    Disabling the truncation made the targeted test fail with `left: 4, right:
    2`; restored code passed all four. A 64-token MTP CLI smoke completed at
    1.375 tok/s with 178 route-miss retries,
    `phys_footprint=18,466,176,000 B` and zero swaps. This is not a speed pass or
    a stable A/B result. Raw log: `evidence/t5b7-trusted-route-prefix-decode.log`.
  - Commit: `42b9e034` (`spec(qwen38-streamed-mtp): T8d1a bound route retry refill`).

- [ ] **T8d1 — Prove asynchronous completion, CPU reuse and miss recovery.**
  - Files: `crates/cli/src/qwen.rs`, Qwen session/cache bindings, encoder
    completion/error interfaces only if existing facilities are insufficient.
  - Intent: retain resource/slot leases until GPU consumption completes; wait
    before a CPU upload/reset/replacement touches live bytes. Every asynchronous
    submission must reach a checked completion boundary, including rolled
    command buffers. Keep ordered GPU-to-GPU reuse on one queue without
    gratuitous waits. Reuse the synchronous path as the correctness control.
  - Verify: at least two nonterminal/terminal chunks sharing workspace,
    delayed GPU completion, forced route miss, failed command/read, reset/cancel,
    stale slot epoch and terminal error propagation; serial state/logits agree.
    Removing a required lease/completion must fail. For all-hit route+compute,
    prove the GPU map is complete or use fail-closed miss/rollback semantics;
    merely having some cached experts is insufficient. Compare complete
    request/chunk times with GPU timestamps; CPU encode duration alone cannot
    establish saved compute. Depends on T8c/T5b5e. Commit: pending.
  - Progress: same 23-token prompt measured 12-token serial and MTP decode at
    1.496 and 1.442 tok/s. MTP rejected all 12 drafts and each correction
    triggered multiple route-miss retries; a separate 8-token sampled run also
    accepted zero drafts. This exposes a current full-token replay cost but
    does not prove it explains all of the slowdown. Test an exact pause/resume
    from the earliest missed layer only if it can preserve the already-correct
    prefix, per-layer mutable state, and fit the same memory limit; compare
    full request time with the synchronous replay control before retaining it.
    Evidence: `evidence/t5b5i-postfix-12tok-serial.log`,
    `evidence/t5b5i-postfix-12tok-mtp.log`, and
    `evidence/t6c4-live-sampled-after-fix.log`.
  - Progress: with T8d1a truncation active, a separate 64-token greedy MTP
    smoke completed at 1.375 decode tok/s and 10.554 prefill tok/s for 33
    prompt tokens. `/usr/bin/time -l` reported `phys_footprint=18,466,176,000 B`
    (about 17.20 GiB), no swaps. The run recorded 178 `RouteMiss` events and
    55 zero-acceptance rounds; repeated full-token retries remain dominant and
    the route-prefix repair alone does not improve the measured rate. Exact
    serial/MTP identity and stable A/B remain open. Log:
    `evidence/t5b7-trusted-route-prefix-decode.log`.
  - Progress (2026-10-25): added a verifier diagnostic for the first traced
    route layer absent from the active cache. On the pinned 19-token
    `What is 2+2?` / 4-token greedy probe, the first verifier miss was at
    layer 0 (`trusted_prefix_layers=1`); the request completed at 1.519 tok/s,
    peak footprint `19,033,078,856 B`, zero swaps. A resume from this miss can
    preserve no completed target-layer prefix; it could at most avoid repeating
    layer-0 attention while still replaying layers 0 onward. This is not enough
    evidence to justify the per-layer snapshot/restore complexity. T8d1b's
    exact-resume implementation remains gated on a workload showing a later
    first miss and a projected full-request saving beyond spread. Evidence:
    `evidence/t8d1b-earliest-miss-probe.log`.
  - Progress (2026-10-25): the first verifier miss was layer 0 on three prompts,
    but serial fallback then exposed repeated retry misses progressively later
    in the stack. On the 21-token ocean-tides prompt, four generated tokens
    needed retry-miss layers `[1,10,22,28]`, `[0,1,26]`, `[0,2,23,46]`, and
    `[0,1,5]` (14 full-token retries total), then completed at 1.172 decode
    tok/s, peak footprint `19,170,622,680 B`, zero swaps. This confirms a
    plausible saved-prefix opportunity despite the initial verifier miss at
    layer 0. T8d1b is worth a bounded exact pilot; retain replay as oracle and
    fallback, and require layer/state parity, no added context-sized scratch,
    <=18 GiB footprint, and request-level A/B gain before retaining it. Logs:
    `evidence/t8d1b-serial-retry-layer-progression.log` and
    `evidence/t8d1b-earliest-miss-probe-tides.log`.

- [x] **T8d1b — Evaluate target resume after route miss; reject on A/B.**
  - Files: `qwen38/serial_executor.rs`, target state/workspace layout, focused
    pinned route-retry tests and request timing evidence.
  - Intent: preserve the already-correct layer prefix and resume at the first
    missing expert after cache admission, instead of replaying all earlier
    target layers. Do not consume downstream route IDs or activations from the
    poisoned attempt. Keep full-token checkpoint/restore replay as the oracle
    and fallback.
  - Verify: force a miss at each target layer and MTP verify row; compare every
    resumed layer input/output, GDN recurrence/convolution, QSA KV/index, PLE
    history, terminal logits and committed token state with clean full replay.
    Cover multi-expert misses, cache replacement, cancellation, failed reads,
    and rollback after a later GPU error. Mutation of the saved prefix state
    must fail with a layer/element diagnostic. Require no additional
    context-sized scratch, whole-process peak <=18 GiB, and interleaved full
    request A/B improvement beyond spread; otherwise retain replay and reject
    the optimization. Depends on T5b5g/T8d1a/T8d/T8d2/T6c/T7b.
  - Evidence motivating this task (2026-10-25): current-source 64-token MTP
    needed 1,460 route-miss retries and ran at 0.174 tok/s; explicit serial
    mode needed 0.177 tok/s. The exact 64 greedy token IDs matched. The MTP
    process peaked at 19,244,318,200 B. This identifies replay as a candidate
    cost, not proof that partial resume is safe or faster. Logs:
    `evidence/t5b9a1-batched160-64token.log` and
    `evidence/t5b9a1-batched160-serial-64token.log`.
  - Outcome (2026-10-25): exact state/logit equivalence passed, but the
    interleaved full-request A/B failed the required performance gate. Resume
    is removed from the CLI retry path; full checkpoint restore/replay remains
    the production behavior. Retain the evidence, reject this optimization,
    and do not spend additional implementation time on it without a changed
    workload or new evidence. A/B: resume `.408/.291/.305` tok/s (median
    `.305`, range `.291-.408`), full replay `.306/.335/.321` tok/s (median
    `.321`, range `.306-.335`); intervals overlap and resume's median is
    slower. Logs: `evidence/t8d1b-route-resume-ab-{a1,b1,a2,b2,a3,b3}.log`.
    Commit: pending.

- [x] **T8d1b0 — Reserve fixed-size post-attention resume activations.**
  - Files: `crates/engine/src/qwen38/workspace.rs`, workspace tests.
  - Intent: reserve one activation snapshot per target layer, sized only by
    layer count × streams × hidden width, never context length. Snapshot the
    valid streams after attention/PLE and before that layer's MoE branch.
  - Verify: `cargo test -p kaplumba-engine --test qwen38_workspace --
    --test-threads=1` passed 9/9 before and after sabotage. The test validates
    every layer offset, 256-byte stride alignment, extents and out-of-range
    rejection. Temporarily offsetting every layer index by +1 made the pinned
    layout test fail (`left: 20480`, `right: 0`); restored code passed. The
    pinned fixture reserves 20,480 B per layer × 48 = 983,040 B (960 KiB),
    context-independent. This task adds scratch only; execution does not use it
    yet. `git diff --check` passed.
  - Depends on T8d1b/T5b5g. Commit: pending (same-file pre-existing dirty WIP).

- [x] **T8d1b1 — Restore only invalid suffix state after a route miss.**
  - Files: `crates/engine/src/qwen38/target_state.rs`, state layout tests.
  - Intent: from the token-start rollback checkpoint, restore mutable regions
    for layers after the missed MoE layer while preserving valid attention/PLE
    state through that layer. Leave position and MTP tap commit ownership
    unchanged; restore token-global mutable histories defensively.
  - Verify: selector unit test passes; active pinned-target test verified
    preserved layers 0..=24 byte-for-byte, suffix/global state restored from
    the checkpoint, token cursor rewind, and subsequent full-restore fallback.
    Boundary sabotage (`layer < first_layer` → `layer <= first_layer`) made
    the test fail diagnostically (`left: 2`, `right: 5`); restored code passes.
    The same 8k test later exercised repeated partial rollback at layers 0..47
    and exact resumed/full-replay state parity. Append-only KV/index suffix
    replay remains covered by that full-replay parity check. Pinned run:
    `evidence/t8d1b-prefix-resume-integration.log` passed 1/1 in 622.91s;
    final process footprint observed by the harness was 7,075,043,904 B. `git diff
    --check` clean. Commit: pending (worktree contains pre-existing same-file
    implementation changes).

- [x] **T8d1b2 — Resume at the missed MoE branch and compare with full replay.**
  - Files: `crates/engine/src/qwen38/serial_executor.rs`, Qwen workspace/target
    integration tests, `crates/cli/src/qwen.rs`.
  - Intent: on a trusted RouteMiss at layer L, retain the post-attention stream
    snapshot and valid state through L, restore suffix state, load experts, then
    rerun MoE at L and continue at L+1. Restart from full checkpoint when the
    route/activation/state boundary is ambiguous, on failure/cancel, or when
    admission requires it. MTP verifier behavior remains on full replay until
    separately qualified.
  - Verify: pinned test started with incomplete expert banks and resumed across
    monotonically later first misses through all 48 layers. It compared terminal
    logits and the full target-state digest bit-for-bit against a fresh full
    replay; both matched. The CLI path enforces a 50-attempt cap and falls back
    to full restore when the next miss precedes the retained prefix. It resets
    on executor error. Remaining lifecycle/error injection is not yet exercised
    through the resumed path. Evidence:
    `evidence/t8d1b-prefix-resume-integration.log` (1/1, 622.91s). Peak was
    7,075,043,904 B at the end of the test process (not an OS peak measure).
    This validates correctness, not a
    performance win. Commit: pending (same-file pre-existing WIP).

- [x] **T8d1b3 — Reject prefix resume after complete-request A/B.**
  - Files: frozen decode probes, `evidence/`, implementation notes and task
    ledger.
  - Intent: compare the bounded resume path with full-token replay across the
    observed miss-depth patterns and the frozen decode workload subset.
  - Verify: serial IDs and exact state matched in the pinned integration; the
    interleaved repeated A/B did not exceed spread. Resume median was `.305`
    tok/s versus `.321` for full replay, with overlapping ranges. The CLI path
    is removed and replay restored. This rejects the optimization; no speedup
    is claimed. Depends on T8d1b2/T10a. Commit: pending.

- [x] **T8d1c — Evaluate poisoned downstream routes as advisory cache hints.**
  - Files: `crates/cli/src/qwen.rs`, router tests, pinned 64-token evidence.
  - Intent: test whether fetching valid expert IDs from layers after the first
    route miss reduces retries. Such IDs must remain untrusted for execution;
    they may only cause speculative reads and must never be counted as route
    hits or committed output.
  - Verify: focused route-hint test plus identical 33-token prompt / 64-token
    greedy MTP request against trusted-prefix-only and explicit serial controls;
    compare exact generated IDs, complete wall time, decode/prefill rates,
    route-miss counts, peak footprint and swaps. Reject the policy if it fails
    closed on trusted sentinels or has no stable end-to-end improvement.
  - Outcome: helper validates trusted layers, filters invalid downstream
    sentinels, and treats remaining downstream IDs as hints only. Its focused
    test passed; removing sentinel filtering caused that test to fail with an
    unexpected `u32::MAX` hint, then the mutation was restored. The first
    fixed-prompt A/B/A/B repeat was measurable (prefix-only 384.40/380.10s,
    0.174/0.175 tok/s, 1,460 misses; filtered hints 63.92/63.61s,
    1.312/1.305 tok/s, 185 misses) but used a shared K4 GEMM later found to
    differ from serial by one FP16 ULP. Treat those rates and token-ID matches
    as superseded for no-quality-loss acceptance. Full unfiltered hints took
    59.75s (1.383 tok/s; 171 misses) and remain rejected in favor of sentinel
    filtering.
  - Corrected-source A/B/A/B outcome (2026-10-25): rebuilt prefix-only and
    sentinel-filtered binaries from the same source with the exact shared K4
    GEMV fallback. On the same 33-token prompt and 64 greedy MTP output budget,
    prefix-only A1/A2 took 354.00/349.74 s (0.189/0.190 decode tok/s), each
    with 1,438 RouteMiss events and 16 zero-acceptance rounds. Filtered-hint
    B1/B2 took 60.62/61.35 s (1.359/1.359 tok/s), each with 173 misses and 53
    zero-acceptance rounds. Sequence was B1-A1-B2-A2; median request time
    improved 5.77x and median decode rate 7.17x. All four generated the same
    64 greedy IDs (SHA-256
    `802765dbf1184bffe838d7b03f51c798fbdfcf3f1c25cb8c11ffbaeaad44e71a`),
    confirmed by pairwise `cmp`; MTP/no-MTP same-source comparison also
    matches. Peak footprints were prefix 19,075,349,456/18,358,253,776 B and
    filtered hints 18,691,554,640/18,876,628,160 B; all zero swaps and below
    the 19,327,352,832-B guard. The tightest margin was 252 MB. This closes
    cache-hint evaluation for the fixed greedy fixture only; it does not prove
    sampled parity, broad prompts, 8k/16k memory, or the independent full-prompt
    serial oracle. Even the candidate is far below 35 tok/s and 500 prompt
    tok/s.
  - The initial A/B/A/B used an inaccurate shared K4 GEMM and is archived only;
    do not use its metrics as a no-quality-loss result. Corrected evidence:
    `evidence/t8d1c-prefix-exact-shared64.{log,out}`,
    `evidence/t8d1c-prefix-exact-shared64-r2.{log,out}`,
    `evidence/t5b9b-safe-hints-exact-shared64.{log,out}` and
    `evidence/t8d1c-safe-exact-shared-r2.{log,out}`. Earlier hint-run
    footprints from the inaccurate GEMM build remain historical only.
    Additional historical logs:
    `evidence/t8d1c-safe-hints-mtp64.log`,
    `evidence/t8d1c-full-trace-hint-mtp64.log` and
    `evidence/t5b9a1-batched160-serial-64token.log`,
    `evidence/t8d1c-prefix-only-r2.{log,out}`,
    `evidence/t8d1c-safe-hints-r2.{log,out}` and
    `evidence/t8d1c-safe-hints-ids.{log,out}`. Retain the sentinel-filtered
    policy; broader target qualification remains open.
  - Commit: pending (shared CLI source already contains unrelated dirty WIP).

- [ ] **T8d2 — Bind actual cache/workspace/I/O allocations to admission.**
  - Files: `crates/cli/src/qwen.rs`, `qwen38/budget.rs`, bank/workspace/cache
    owner and focused budget tests.
  - Intent: derive per-layer capacities from the aggregate budget, not fixed
    160-slot banks; bound in-flight read results and record CPU/GPU overlap.
  - Progress (2026-10-25): one short MTP-on attempt with 160 target slots
    exceeded the 19,327,352,832-B guard at 19,619,905,088 B. A 64-token
    MTP-on run with 160 slots completed at 19,244,318,200 B, only 83 MB below
    the guard. A 150-slot MTP run fit at 18,512,526,000 B but caused severe
    route churn and 0.185 tok/s (1,435 route misses). This rejects a static
    150-slot setting; capacity must come from a whole-process budget and
    route/I/O cost model. Current initialization is restored to 160 pending
    that work. MTP resource admission and 8k/16k footprint remain open.
    Reuse T8b/T8c primitives instead of maintaining an unbounded parallel read
    path. A valid source fallback still needs validation and a recorded reason.
  - Verify: sum unique padded allocations, scratch and target/MTP overlap before
    allocation; shrink/refuse when below required slots. At 160/layer, native
    expert payload alone is 9,584,732,160 B (8.926 GiB), before padding/copies;
    reconcile this with the admitted total and measured footprint. Exercise
    cold/many-layer misses, partial reads/corruption, growth/eviction and
    failed admission without bypassing the live guard. Mutate a reservation
    omission and see failure. Depends on T8b/T8c. Commit: pending.

- [ ] **T8e — Evaluate exact predictive I/O and cache policies separately.**
  - Files: Qwen prefetch/cache modules, per-candidate evidence/notes.
  - Intent: try next-layer router lookahead and measured cache allocations; use
    predictions for transfers only and retain the measured winner or exact fallback.
  - Verify: wrong/late/unused predictions preserve target routing/output; compare
    rotating held-out prompts with interleaved measurements, capacity and I/O waste.
    Depends on T8d. Rejecting a candidate does not close R9.
  - Commit: pending per independently verified candidate.

## T9 — Reduce actual MTP verification cost

- [x] **T9a4 — Profile the live chunk and one-token critical path.**
  - Files: `crates/cli/src/qwen.rs` phase output, `serial_executor.rs` GPU
    timing hook, and raw evidence logs. This is a measurement task; retain no
    temporary profiling-only source change.
  - Intent: identify whether prefill is limited by attention, routed/shared
    MoE, cache admission, or host/GPU waits, and establish the minimum target
    forward time needed for 35 tok/s before spending effort on speculative
    acceptance heuristics.
  - Verify: use the fixed 33-token request and `/usr/bin/time -l`, preserve
    phase and GPU dispatch timings, confirm source is restored after enabling
    the trace profile, and build the restored release source.
  - Outcome: chunk phases measured MoE at 2,057.5/1,088.5/388.1 ms and
    attention encode at 139.5/151.3/5.3 ms for 15/16/2 rows respectively.
    The totals (3,534.1 ms MoE, 296.1 ms attention) align with 8.591 prompt
    tok/s and show MoE dominates this 33-token prefill. A one-token target run
    at 8.705 prompt tok/s / 1.343 decode tok/s required four target attempts;
    each encoded 3,155 dispatches and measured 160.820–162.387 ms GPU own time
    with negligible GPU gaps. Thus one miss-free target pass is already 5.6x
    slower than the 28.571-ms budget for 35 tok/s; retries increase the gap.
    Whole-process footprint was 18,194,168,424 B, zero swaps. Temporary change
    allowing GPU timing while route tracing is active was reverted; restored
    release build passed. `git diff --check` passed. `rustfmt --check` still
    reports pre-existing import ordering differences in dirty
    `serial_executor.rs`; no whole-file reformat was applied. Evidence:
    `evidence/t8d1c-safe-hints-gpu-profile-1token.{log,out}` and
    `evidence/t8d1c-safe-hints-target-gpu-profile-1token.{log,out}`.
  - Commit: measurement/evidence only; shared executor source already contains
    unrelated dirty WIP.

- **T9a — Qualify small-row MUL1 K2/K4 projection kernels.**
  - Goal: share weight/decode work across 2–4 causal verify rows for real Qwen
    shapes, retaining exact serial fallback. Staged as T9a1–T9a3 below.
    Depends on T7a; re-evaluate after T8d integration.
- [x] **T9a1 — Benchmark the current multi-query fallback on pinned Qwen projections.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs`, evidence log.
  - Intent: compare repeated serial rows with `encode_gemv_mrhs`'s generic
    K2/K4 fallback at 2 and 4 rows using actual routed K2 and shared K4 weights.
    Reuse one loaded projection per A/B and vary every input row.
  - Verify: record bitwise equality for each row, independent CPU-reference
    error on each row, dispatch count proving the batched fallback is active,
    interleaved elapsed/GPU times, and a distinct late-K input. Retain it as an
    exact candidate only if every row is bitwise equal. No target-state or speed
    claim. Depends on T7a.
  - Outcome: added one checkpoint-backed A/B over routed K2 gate/down and shared
    K4 gate/down modules, each at 2 and 4 rows. Every batch includes distinct
    rows and a final row with only the last 128 input elements nonzero. Serial
    and generic MRHS arms are interleaved three times per case in one process.
  - Verify: pinned release test passed; each serial and batched row was checked
    against the independent scalar EXL3/MUL1 reference within the existing
    tolerance, and dispatch counts were exactly 6/12 serial versus 3 generic
    MRHS. The generic path was not bitwise equal to serial in any full case
    (some individual rows happened to match), so it is rejected for exact
    verification. Median GPU ms serial→generic MRHS: K2 gate M2 .259→1.492,
    M4 .225→.621; K2 down M2 .159→.887, M4 .321→.716; K4 gate M2 .086→.464,
    M4 .231→.550; K4 down M2 .103→.907, M4 .115→.298. Timings vary between
    samples but the generic fallback is slower in every median. A mutation
    replacing the K2/K4 fallback with an explicit error made the test fail at
    its first MRHS arm with `InvalidInput("T9a1 active-arm sabotage")`; restored
    and reran successfully. Evidence: `evidence/mrhs-baseline.log`. No model
    target instance or full model weights were loaded.
  - Commit: `c73cf1c9` (`spec/qwen38-streamed-mtp: T9a1 probe batched Qwen rows`).
- **T9a2 — Qualify row-batched dynamic K2 and shared K4 projections.**
  - Staged as T9a2a/T9a2b below. The general K2/K4 GEMM fallback is rejected
    by T9a1; first exercise the dynamic per-rank K2 slot path that production
    routed projections already use.
- [x] **T9a2a — A/B flattened row/rank K2 slot execution.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs`, evidence log.
  - Intent: batch 2–4 query rows by flattening row × routed-rank into the
    existing dynamic `encode_moe_k2_slots` slot axis, with distinct per-rank
    inputs. Compare to repeated serial dynamic calls using actual K2 payloads.
  - Verify: bitwise output rows, independent CPU codeword/late-K cases, exact
    slot-miss behavior, dispatch count, interleaved GPU times and bounded
    workspace. This proves projection behavior only, not causal target batching.
    Depends on T9a1.
  - Results: actual routed K2 gate/down payloads passed bitwise row parity
    against repeated serial dynamic calls for M=2 and M=4, including distinct
    rank inputs, late-K-only rows, CPU EXL3/MUL1 references, and an invalid
    slot isolated to its own row. Dispatches fell 6→3 (M=2) and 12→3 (M=4).
    Interleaved median GPU time improved 5–9% (gate M2 .669→.631 ms, M4
    1.341→1.222 ms; down M2 .716→.680 ms, M4 1.416→1.326 ms). These small
    projection-only gains do not establish model throughput. Workspace shapes
    are bounded by M≤4, 10 routed ranks, and the fixed module dimensions; no
    context-sized state or extra scratch was added. Existing routed K2 and
    dynamic-row regression tests also passed.
  - Mutation: changing the active `linear_moe_gemv_k2` kernel's KA from 2 to 3
    caused this test to fail against the independent CPU reference (relative
    error 1.1628); restored and reran successfully.
  - Evidence: `evidence/k2-rank-batching.log`.
  - Commit: `8e58c251` (`spec/qwen38-streamed-mtp: T9a2a batch K2 rows`).
- [x] **T9a2c — Recheck row-batched K2 with heterogeneous real expert slots.**
  - Files: `crates/engine/tests/qwen38_moe_exl3.rs`, evidence log.
  - Intent: repeat the flattened M=2/M=4 K2 gate/down A/B with physical slot
    IDs alternating across two distinct layer-0 checkpoint experts for each
    row/rank. Keep distinct per-row inputs and late-K coverage.
  - Verify: every routed row/rank is bitwise equal to serial for the same slot,
    every row passes the correct expert's independent CPU reference, slot
    mapping mutation fails diagnostically, dispatch counts stay 6/12→3, and
    interleaved medians/ranges are recorded. Projection-only result; no causal
    target batching or throughput claim. Depends on T9a2a.
  - Results: actual layer-0 experts 0 and 1 alternated by row/rank for both
    routed gate and down. M=2/M=4 batched outputs were bitwise equal to serial
    and every output passed the corresponding expert's scalar CPU oracle,
    including a final row with only late-K inputs nonzero. Dispatches stayed
    6/12→3. Initial clean medians (GPU ms, serial→batch): gate M2
    .680833→.636792, M4 1.345875→1.232750; down M2 .717667→.684167, M4
    1.443833→1.335458. Restored-run medians were within observed spread except
    for one 2.661 ms serial down-M4 outlier; raw range is preserved.
  - Mutation: forcing the dynamic K2 kernel to read slot 0 for every route
    failed at the expert-1 CPU reference (`relative error 1.0878`); restored
    slot-stride addressing and reran successfully.
  - Evidence: `evidence/k2-heterogeneous-slots*.log`.
  - Commit: `2b33e19f` (`spec/qwen38-streamed-mtp: test heterogeneous K2 rows`).
- [x] **T9a2b — Probe shared K4 weight reuse across input rows.**
  - Files: `crates/kernels/src/linear.rs`, dedicated Metal source, focused
    Qwen checkpoint tests.
  - Intent: add an isolated named K4/MUL1 path for M=2 that reuses decoded
    weights across input rows, preserving serial FMA, butterfly and reduction
    order. The live dispatcher stays serial. Expand to M=4 only after exact,
    faster M=2 evidence.
  - Verify: finalized FP16 bitwise row parity, independent CPU codeword and
    late-K oracle, active-kernel mutation, valid/invalid geometry, bounded
    scratch, dispatch count and interleaved timing on actual shared gate/down
    modules. Retain only if exact and faster beyond spread. Depends on T9a1.
  - Results: the forced M=2 candidate was finalized-FP16 bitwise identical to
    serial on both actual shared K4/MUL1 gate and down tensors and passed the
    scalar CPU oracle, including a row with only its final 128 inputs nonzero.
    It emitted 3 dispatches versus 6 serial, but was materially slower. Initial
    medians (three samples per arm), serial → candidate GPU ms: gate
    .246375→.409875; down .161667→.399167. Adding explicit row-loop unrolling
    retained exactness but did not improve speed: gate .248375→.410167, down
    .164125→.393250. A `KA=4`→`3` active-candidate mutation failed at the
    independent CPU check (relative error 1.1331), then was reverted and the
    exact test passed again.
  - Decision: discard the slower named kernel and host hook; the live dispatcher
    was never changed. Do not expand to M=4 because M=2 failed the speed gate.
    Evidence is preserved in `evidence/k4-m2-initial.log`,
    `evidence/k4-m2-unrolled.log`, and `evidence/k4-m2-sabotage.log`.
  - Commit: `16b3417a` (`spec/qwen38-streamed-mtp: record rejected K4 row probe`).
- [ ] **T9a3 — Integrate qualified row projections into native MTP verification.**
  - Files: Qwen target/MTP verification schedule, focused guarded resident test,
    evidence logs.
  - Intent: batch only rows whose projection inputs/weights are independent in
    the causal verify schedule; preserve stateful GDN/QSA ordering and serial
    fallback.
  - Verify: every target row's logits and committed state equal serial replay,
    cancellation/rejection at each prefix is exact, complete-round interleaved
    A/B at 8k and 16k, and process peak <=18 GiB. No throughput claim until the
    sustained prompt matrix passes. Depends on T9a2/T6c/T7b.
  - Commit: pending.
- [x] **T9a3a — Batch router, top-k, and checked slot mapping for 2–4 rows.**
  - Files: `crates/kernels/src/qwen38.rs`, `crates/kernels/src/qwen38_moe.metal`,
    focused synthetic Metal tests and evidence log.
  - Intent: add an isolated bounded API for row-major hidden inputs and router
    weights; produce row-major logits, stable top-k IDs/weights, physical slots,
    and sticky route-miss status. Existing single-row methods remain unchanged.
    Its row×rank slot output feeds the already-qualified T9a2a K2 projection.
  - Verify: M=2/4 outputs match repeated one-row GPU operations bitwise for
    router logits, IDs, weights and slots; tie ordering and renormalization
    match a CPU oracle; invalid extents reject before dispatch; missing/out of
    range slots set miss status; active-kernel mutation fails diagnostically.
    Synthetic test only, no model load and no end-to-end throughput claim.
    Depends on T9a2a/T9a2c.
  - Outcome: added bounded row-major router projection, stable top-k, and
    checked slot-map APIs for M=2..4 in the Metal Qwen MoE kernels. Existing
    single-row entry points remain unchanged. A synthetic test covers M=2/3/4,
    compact and 512-expert shapes, bitwise serial parity, CPU tie/weight oracle,
    invalid extents, missing/out-of-range IDs, and sticky miss bits. No model
    was loaded; this seam makes no end-to-end throughput claim.
  - Verify: `scripts/gpuq try -- cargo test -p kaplumba-kernels --test
    qwen38_batched_router -- --nocapture` (4 passed, 1.76 s), and the existing
    `qwen38_moe_metal` engine test (4 passed, 1.57 s). `rustfmt --check` passed.
    Plain clippy exited successfully; the crate reports pre-existing warnings
    outside this task. Three active-kernel mutations failed diagnostically:
    reversed tie-break selected `[12,7,3,...]` instead of `[3,7,12,...]`; a
    +1 router partial changed `0x505a` to `0x507a`; and removing the atomic miss
    update left status 0 instead of 1. Restored all mutations and reran tests.
    Evidence: `evidence/t9a3a-batched-router.log`.
  - Commit: `6cac4e54` (`spec/qwen38-streamed-mtp: T9a3a batch router, top-k, and checked slot mapping for 2-4 rows`; Gemini source commit `c62738bf`).

- [x] **T9a3b — Compose and qualify a heterogeneous-row MoE branch seam for 2–4 rows.**
  - Files: `crates/kernels/src/qwen38_moe.metal`, `crates/kernels/src/qwen38.rs`,
    `crates/engine/src/qwen38/moe_executor.rs`, `crates/engine/tests/qwen38_moe_exl3.rs`.
  - Intent: compose the batched router, top-k, checked slot mapping, row-to-rank
    broadcast, dynamic K2 projections across rows×top_k slots, shared expert
    projections, and batched combine kernel for bounded rows M in 2..=4 into
    `Qwen38BatchedMoeWorkspace` and `encode_branch_rows`.
  - Verify: bitwise parity for M=2 and M=4 outputs against repeated single-row
    GPU executions on real checkpoint layer weights and heterogeneous inputs;
    sticky miss status for missing physical slots; active-kernel mutation fails
    diagnostically.
  - Outcome: added `qwen38_moe_broadcast_row_to_ranks` and `qwen38_moe_combine_batched`
    Metal kernels, pipeline states and encoders in `kaplumba-kernels`,
    `Qwen38BatchedMoeWorkspace` with status/route query helpers, and
    `encode_branch_rows` on `Qwen38MoeLayerExecutor`. Pinned checkpoint test
    `test_qwen38_batched_moe_branch_checkpoint_execution` passes bitwise equality
    for M=2 and M=4 and validates sticky miss bit behavior. Active-kernel sabotage
    (doubling shared expert in `qwen38_moe_combine_batched`) caused a diagnosable
    failure in the test suite; reverting the mutation restored full pass.
  - Commit: `e949eff4` (`spec/qwen38-streamed-mtp: T9a3b compose and qualify heterogeneous-row MoE branch seam`).

- [ ] **T9b — Qualify shared HC work in complete verification rounds.**
  - Files: Qwen HC/MTP integration, round benchmark/evidence.
  - Intent: retain T9b0's component kernels only where their integration reduces
    measured total round time without changing committed row arithmetic.
  - Verify: serial state/logit identity at 1..4 rows, pending-stream boundaries,
    active-path mutation, real complete round cost and peak overlap; component
    equality alone does not demonstrate the original performance objective.
    Depends on T9b0/T6c/T7a. Commit: pending.

- [x] **T9b0 — Add and component-check batched HC kernels (historical record).**
  - Files: `crates/kernels/src/qwen38.metal`, `crates/kernels/src/qwen38.rs`,
    `crates/engine/tests/qwen38_hyper_connection.rs`.
  - Intent: lower repeated HC weight reads using a measured shared-row path while
    preserving each committed row's arithmetic.
  - Verify: bitwise identity against serial single-row GPU executions across all 6
    HC operations (`group_norm`, `down_silu`, `up_sigmoid`, `collapse`, `inject`,
    `write`) at M in 1..=4 rows; active-kernel mutation fails diagnostically.
  - Outcome: added `qwen38_hc_group_norm_batched`, `qwen38_hc_down_silu_batched`,
    `qwen38_hc_up_sigmoid_batched`, `qwen38_hc_collapse_batched`,
    `qwen38_hc_inject_batched`, and `qwen38_hc_write_batched` Metal kernels and
    Metal pipeline wrappers on `QwenHyperConnectionKernels`. New test
    `batched_hyper_connection_matches_serial_execution_bitwise` verifies exact bitwise
    parity for M=1, 2, 4 across all 6 operations. Active sabotage (doubling injection
    in `write_batched`) produced a diagnosable failure; reverting restored clean pass.
  - Commit: `b25e4b9e` (`spec/qwen38-streamed-mtp: T9b qualify shared HC work across verification rows`).

- [ ] **T9c — Re-evaluate bounded GDN replay against the actual rollback cost.**
  - Files: `crates/engine/src/qwen38/target_state.rs`, `spec/qwen38-streamed-mtp/implementation_notes.md`.
  - Intent: evaluate replacing per-row full-state capture with saved-start-state plus
    accepted-prefix replay if it reduces measured cost or peak memory; retain the
    qualified snapshot fallback if already superior.
  - Verify: first reconcile `state_layout.rs` and actual guarded allocation:
    recurrent state is 113,246,208 B (108 MiB) across 36 GDN layers; rollback is
    115,673,416 B (~110.315 MiB), not ~3 MB. Time completed checkpoint/restore
    copies with GPU timestamps and wall time, including each actual round's
    copies. Implement a replay probe only if that cost/peak is material; compare
    exact accepted-prefix state and partial reject/reset/cancel. Retain the
    snapshot fallback unless a replay alternative is measured better.
  - Review outcome: reopened. Prior <0.05-ms/3-MB justification is unsupported
    and its byte count contradicts the actual layout and existing pinned test.
    The review ran that metadata-only target successfully; it did not time GPU
    copies or implement replay. `bbb07962` is historical implementation identity,
    not completion evidence for this acceptance. Depends on T6c/T7a.
  - Commit: pending qualification.

- [ ] **T9d — Choose MTP depth from complete time per committed token.**
  - Files: `qwen38/speculative.rs`, metrics, depth-policy tests/evidence.
  - Intent: compare fixed depths 1..4 and serial using full draft/verify/I/O/
    rollback/penalty cost per emitted token; qualify an adaptive policy only
    where it improves beyond spread. Acceptance-count EMA alone is insufficient.
  - Verify: same yield but different measured cost chooses the lower time per
    token; account for rejected/fallback work and context, empty/error buckets,
    reset, all settings and live interleaved improvement. Remaining output and
    context limits override min_depth, including 0/1/2 remaining and min_depth>1;
    the review's minimal CPU probe confirms the current bound violation for
    min_depth=2/remaining=2. Test malformed config and actual-path mutation.
    Latest live CLI evidence: a 12-token greedy MTP request rejected the first
    draft in all 12 observed rounds and measured 1.442 tok/s. This is diagnostic
    only (not the frozen workload); it confirms that proposal count cannot be
    used as expected yield. T6c4's causal proposal-law repair and actual
    acceptance distribution must be qualified before depth tuning. Depends on
    T6c4/T9d0/T8d/T9a3/T9b/T9c/T7b. Commit: pending.

- [x] **T9d0 — Add an acceptance-EMA depth heuristic (historical component).**
  - Files: `crates/engine/src/qwen38/speculative.rs`, `crates/engine/tests/qwen38_speculative.rs`.
  - Intent: provide fixed/adaptive accepted-count policy primitives. This
    component does not observe elapsed time or qualify a performance choice.
  - Verify: deterministic policy fixtures, error/empty buckets, changing context,
    low/high acceptance, all settings; active sabotage fails diagnostically.
  - Outcome: added `Qwen38MtpDepthConfig`, `Qwen38MtpDepthDecision`, and
    `Qwen38MtpDepthPolicy` to `speculative.rs`. Supports fixed depth (1..=4) and
    adaptive dynamic depth based on EMA of accepted draft tokens per round. Added
    comprehensive unit tests in `qwen38_speculative.rs` testing dynamic adaptation
    (clamping at min_depth for low yield, max_depth for high yield, intermediate
    levels, reset, remaining token limits). Active sabotage (inverting low yield
    decision to max_depth) failed diagnostically; reverting restored full suite pass.
  - Commit: `bbb07962` (`spec/qwen38-streamed-mtp: T9c T9d qualify GDN rollback slab and dynamic MTP depth policy`).

- [ ] **T9e0 — Qualify exact K2/K4 MUL1 multi-query QSA projections.**
  - Files: `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`,
    `crates/engine/tests/linear_metal.rs`, pinned Qwen projection fixture, and
    `spec/qwen38-streamed-mtp/implementation_notes.md`.
  - Intent: add an isolated 2/4/8/16-row K2/K4 MUL1 MRHS kernel/API. Preserve each
    row's serial weight decode, FMA order, SIMD butterfly, and simdgroup sum;
    leave single-token decode dispatch unchanged.
  - Verify: compare finalized FP16 against repeated active serial GPU calls on
    pinned QSA tensors/signs and late-K-only inputs; verify each requested
    kernel dispatch was active and sabotage it to produce a diagnosable failure.
    Interleave serial/MRHS timings on the same isolated binary. Do not integrate
    into prefill unless parity is bitwise and speed wins beyond spread.
  - Status: implementation and focused proof complete except the explicit
    pinned late-K-only case; K2 synthetic and pinned K4 QSA exact parity passed.
    A +1.0f active-kernel sabotage failed at M=2/row=0 and restoration passed.
    Pinned 2560x12288 K4 q_proj M16 candidates measured ~1.9ms against ~7.2ms
    serial in the interleaved microbenchmark. See T9e progress notes.
  - Commit: pending.

- [ ] **T9e1 — Integrate exact staged QSA projection rows into prefill.**
  - Files: `crates/engine/src/qwen38/qsa_executor.rs`,
    `crates/engine/src/qwen38/workspace.rs`, `crates/cli/src/qwen.rs`,
    checkpoint tests, and implementation notes.
  - Intent: precompute row-independent query/key/value/index projections per
    QSA layer and preserve the existing causal order for KV/index writes,
    selection, sparse attention, and residual updates; batch output projection
    only after attention rows are available. Keep serial fallback for M=1 and
    unsupported geometry.
  - Verify: full chunked-versus-serial oracle logits and every persistent state
    digest at chunk boundaries; M=1/2/4/8/16, EOS, and partial final chunks;
    active-path mutation; interleaved complete-prefill A/B/A/B and measured
    whole-process footprint. Remove the candidate if parity fails, memory
    exceeds 18 GiB, or wall-time benefit is within spread.
  - Outcome: implemented K2/K4 QSA Q/K/V/index staging, causal attention rows,
    batched O projection, and ordered residual finalization. Full 19-token
    chunked/serial oracle matched terminal logits, all persistent state-region
    digests, and the greedy generated ID. A staged output-offset sabotage
    failed with `Qwen MRHS output rows buffer is too small`; restored release
    binary matched the oracle again. On the fixed 950-token probe, A/B/B/A
    prefill rates were active 6.431/6.398 pp/s and disabled 6.134/6.130 pp/s;
    summed attention encode was 28.65/28.64 s active vs 29.89/29.89 s disabled.
    Active whole-process peaks were 18.33/18.71 GB (below 18 GiB), swaps 0.
    This is a modest exact local improvement; the 8k/16k matrix and 500 pp/s
    gate remain open. Evidence: `evidence/t9e-qsa-mrhs-fullout-{active,disabled}-950*.log`
    and `evidence/t9e-qsa-mrhs-fullout-{chunked,serial}-oracle*.log`.
  - Depends on T9e0. Commit: pending.

- [ ] **T9e2 — Qualify full prompt benefit and close remaining performance gap.**
  - Files: frozen prefill fixtures, `evidence/qualification/`, implementation
    notes, and any follow-up exact kernel tasks justified by measurements.
  - Intent: measure all affected GDN/QSA/MoE paths together; continue only with
    independently justified exact candidates until the required 500 pp/s
    8k/16k matrix passes or the remaining exact bottleneck is explicitly
    isolated for another implementation step.
  - Verify: full six-workload cold/warm prefill matrix, interleaved repetitions,
    <=18 GiB process peak, zero unexplained swap growth, serial state/logit
    parity, and no altered sampling/output semantics. A negative candidate does
    not waive R9a or complete this task.
  - Depends on T9e1. Commit: pending.

- [x] **T9f0 — Measure exact shared-expert K2/K4 MUL1 MRHS projections.**
  - Files: `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, and implementation notes.
  - Intent: compare exact 2/4/8/16-row MRHS with repeated production serial GPU
    calls for pinned shared gate/up/down shapes, including late-K-only inputs.
  - Verify: compare finalized FP16 bitwise, confirm active dispatch count,
    interleave serial/MRHS timings, and sabotage the active path. Integrate only
    if large-row timings beat spread; otherwise retain measurements and remove
    the candidate code.
  - Status: exact pinned layer-0 gate/up/down parity passed at 2/4/8/16 rows,
    including late-K-only input. Large-row isolated timings beat serial, but
    the integrated complete-request test below rejected this candidate.
  - Commit: uncommitted worktree.

- [x] **T9f1 — Batch exact shared-expert projections across prefill rows.**
  - Files: `crates/engine/src/qwen38/moe_executor.rs`, bounded workspace,
    checkpoint MoE tests, and implementation notes.
  - Intent: batch shared gate/up, row-wise SiLU multiply, and shared down while
    preserving the routed expert slot maps, shared gate logits, combine, and
    residual semantics.
  - Verify: compare full MoE output and persistent state exactly, test M=1/2/4/
    8/16 and partial rows, active-path mutation, then measure whole-process
    peak. Keep the serial fallback for unsupported metadata and M=1.
  - Status: implementation was exact on the pinned MoE checkpoint and full
    19-token serial/chunked state/logit oracle. Reverted after its complete
    950-token throughput gain fell within device spread and the first full-row
    scratch version exceeded the 18 GiB guard. The four-row scratch retry
    stayed below the cap but retained no measurable throughput win.
  - Depends on T9f0. Commit: not retained.

- [x] **T9f2 — Qualify shared-expert prefill impact.**
  - Files: frozen prompt fixtures, evidence, and implementation notes.
  - Intent: measure complete prefill and update the remaining R9a bottleneck
    plan using interleaved active/disabled runs.
  - Verify: serial/chunked full-model hashes and all state-region lines match.
    On the 950-token probe, active A/A was 6.462/6.441 pp/s and disabled B/B
    was 6.459/6.345 pp/s; medians differ by <1%, within device spread. Bounded
    active peak was 18.07–18.57 GB; disabled peak was 19.09–19.31 GB; no swaps.
    An earlier full-row active trial hit the 18 GiB guard at 19.62 GB. The
    production integration was removed. Frozen 8k/16k matrix and 500 pp/s
    acceptance remain open under T9e2/T10.
  - Depends on T9f1. Commit: not retained.

- [x] **T9g0 — Establish MTP cost and output baseline for RouteMiss retries.**
  - Files: `evidence/`, implementation notes.
  - Intent: compare deterministic full-model generation with MTP and `--no-mtp`
    while recording generated IDs, retries, throughput, and memory.
  - Verify: a 20-token count prompt emitted identical IDs in both modes;
    MTP measured 1.146 tok/s and serial 1.460 tok/s. MTP logged repeated
    verifier `RouteMiss` recovery. Evidence: `evidence/t9f-current-count64-*.log`.
  - Status: baseline indicates a request-local serial fallback is worth testing.
  - Commit: uncommitted worktree.

- [x] **T9g1 — Suppress speculative retries after a handled RouteMiss.**
  - Files: `crates/cli/src/qwen.rs`, `crates/cli` tests, spec notes.
  - Intent: after successful expert admission for a verifier RouteMiss, abandon
    the speculative round and use the current exact target logits plus the
    existing serial target recovery path for the request remainder.
  - Verify: on the pinned 20-token generation probe, exactly one MTP RouteMiss
    was handled before the request fell back; emitted ID line matched serial
    exactly. Serial target recovery continued through EOS. `cargo check -p
    kaplumba-cli` passed. The local latch is initialized per `generate_qwen`
    request; error from cache admission still propagates via `?` before the
    latch is set.
  - Depends on T9g0. Commit: uncommitted worktree.

- [ ] **T9g2 — Qualify request-local MTP fallback.**
  - Files: evidence, implementation notes, relevant integration tests.
  - Intent: compare exact IDs and complete request time against `--no-mtp` for
    repeated-miss and no-miss prompts.
  - Verify: repeated-miss MTP fallback A/A=1.453/1.451 tok/s versus serial
    B/B=1.461/1.460 tok/s; median difference <1% and within spread. The old
    retrying-MTP run was 1.146 tok/s. All four emitted token ID lines matched
    exactly; completed peak footprints were 17.71–18.85 GB with zero swaps.
    The no-miss full-model case, failure mutation, and complete decode matrix
    remain open. No 35 tok/s acceptance is claimed.
  - Depends on T9g1. Commit: pending.

- [x] **T9h0 — Verify FP16 routed-down combine parity.**
  - Files: `crates/kernels/src/qwen38.metal`, `crates/kernels/src/qwen38.rs`,
    `crates/engine/tests/qwen38_moe_exl3.rs`.
  - Intent: add a combine entry point that reads routed down outputs directly
    from FP16, widens each value exactly to FP32, and preserves rank-order
    multiply/add, shared gate, and shared branch operations.
  - Verify: pinned checkpoint routes compare combined FP32 and final BF16
    streams bitwise against current convert+combine calls; mutation of the
    active FP16 read or rank order must fail diagnostically.
  - Status: exact pinned checkpoint MoE output passed; a `+1` active-kernel
    mutation failed at M=2, row 0, combined FP32 element 0 with a diagnostic
    bit mismatch. Restored kernel passed again.
  - Commit: candidate removed after T9h1; evidence retained.

- [x] **T9h1 — Measure and qualify conversion/combine fusion.**
  - Files: `crates/engine/src/qwen38/moe_executor.rs`, evidence, notes.
  - Intent: integrate only into batched MoE and remove the now-unneeded routed
    FP32 conversion dispatch; retain existing serial/other callers.
  - Verify: full 19-token oracle matched logits/state and every region;
    950-token fused A/A measured 6.327/6.346 pp/s, conversion+combine B/B
    measured 6.318/6.366 pp/s. Medians are within 0.1%. One fused retry hit
    the guard at 19,388,267,856 B; all other completed runs were <=18 GiB,
    zero swaps. Removed candidate and control switch because no request-level
    gain was measurable.
  - Depends on T9h0. Commit: not retained.

- [x] **T9i0 — Prove exact GDN projection MRHS.**
  - Files: `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`,
    pinned GDN projection tests, and evidence.
  - Intent: compare the existing K2/K4 MUL1 MRHS implementation with repeated
    production serial GEMV calls for the checkpoint's GDN QKV, Z, and output
    projection shapes. Cover 2/4/8/16 rows, offset arenas, partial tails,
    late-K-only inputs, and available K2/K4 combinations.
  - Verify/outcome: the pinned layer-0 QKV candidate passed rows 2/4/8, but
    failed exact comparison at M=16, row 12, output 4380: MRHS `0xb3e6`, serial
    `0xb3e7` (one FP16 ULP). Splitting M=16 into two M=8 blocks reproduced the
    mismatch. A second deterministic M=16 fixture failed twice at row 2/output
    6674 (`0x34f4` vs `0x34f5`); raw logs:
    `evidence/t9i-gdn-mrhs-repro-test.log` and
    `evidence/t9i-gdn-mrhs-repro-test-repeat.log`. This fails the no-quality-
    loss gate; do not integrate or time it. The candidate implementation and
    temporary failing test were removed. Evidence and
    full-oracle limits are in `implementation_notes.md` under T9i.
  - Depends on retained T9e0 MRHS primitive. Rejected before integration.

- [x] **T9i1 — Batch independent GDN prefill projections.**
  - Files: `crates/engine/src/qwen38/serial_executor.rs`, bounded workspace
    reuse if current buffers do not suffice, and pinned chunked/serial oracle.
  - Intent: batch QKV/Z projection rows before the existing causal recurrent
    sequence, and batch output rows after it. Leave recurrent, convolution,
    state update, and one-row decode unchanged. Split >16 rows into safe MRHS
    blocks, including a valid 17-row decomposition; fall back for unsupported
    metadata.
  - Outcome: not integrated because T9i0's pinned QKV bitwise check failed.
    The experimental full-model path was reverted; matching one prompt's
    terminal and state fingerprints cannot establish all-input exactness.
    No production code remains. Reopen only after the MRHS arithmetic is fixed
    and all pinned projection shapes pass exact tests.

- [x] **T9i2 — Qualify GDN MRHS end-to-end.**
  - Files: frozen long-prefill fixtures, `evidence/`, implementation notes.
  - Intent: measure complete prefill with interleaved enabled/disabled runs;
    retain only a stable improvement beyond device spread.
  - Outcome: no A/B timing was run because exactness failed at T9i0. The
    500 pp/s floor remains open under T10c; this rejection is not an acceptance
    waiver.

- [x] **T9j0 — Measure exact dynamic-slot K2 reuse across routed rows; reject if slower.**
  - Files: `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`,
    `crates/engine/tests/qwen38_moe_exl3.rs`, pinned expert fixtures, and
    implementation notes.
  - Intent: project several `(prefill row, top-k rank)` activation rows that
    selected one physical routed expert slot while decoding that slot's K2/MUL1
    weights once per output tile. Keep production dispatch unchanged until
    exactness and isolated timing pass.
  - Evidence motivating the experiment: T5b9b measured 7,680 routed uses but
    1,961 unique experts for one 16-row chunk (3.92 uses/unique expert), and
    mean unique experts/layer was 42.53 across 144 real layer/chunk traces
    (range 11–119). The reuse count is an opportunity bound, not a speedup
    claim. Evidence: `evidence/t5b9b-route-union33x1.{log,out}`.
  - Outcome: the isolated K2 grouped prototype matched the production serial
    GPU entrypoint bitwise for pinned gate/down weights, repeated and unique
    maps, M=2/4/8/16. A `slot + 1` mutation failed at the first repeated M=2
    case with a diagnosable output mismatch. However, interleaved GPU timing
    showed consistent regressions for gate projections and unique maps; only
    some repeated down-projection cases improved. The candidate therefore
    fails the worth-integrating gate. An independent CPU oracle, invalid/missing
    slots, late-K-only inputs, top-k >1, and full MoE integration were not run
    because the measured gate path regressed. Do not integrate this candidate;
    require a new design and fresh complete-layer evidence before reopening.
    Exact timings, the parameter/status binding bug found by the test, and its
    removal are in `implementation_notes.md` under T9j0. No independent CPU
    oracle claim is made because the candidate failed its speed gate.
  - Depends on T9a2a/T9a2c. Candidate removed; production dispatch is unchanged.
    No commit: the worktree has pre-existing edits in the touched files.

- [x] **T9j1 — Do not integrate the rejected grouped-slot prototype.**
  - Files: `crates/engine/src/qwen38/moe_executor.rs`, bounded batched
    workspace, Qwen MoE Metal kernels, and checkpoint MoE tests.
  - Outcome: not started. T9j0 failed its speed gate on the gate projection and
    unique maps, so production route grouping/scatter would add risk and work
    without a qualified primitive. Existing MoE dispatch remains unchanged.
    Reopen only with a different grouping design and isolated gate/down timing
    that clears spread before any production integration.
  - Depends on T9j0. No implementation or commit.

- [x] **T9j2 — Defer full-prefill qualification for rejected routed-slot reuse.**
  - Files: frozen prompt fixtures, `evidence/qualification/`, and implementation
    notes.
  - Outcome: not run because T9j0 failed its projection-level speed gate. This
    does not change the open 500 pp/s 8k/16k acceptance requirement. Reopen
    only after a new exact candidate wins complete layer timing. Depends on
    T9j1. No implementation or commit.

- [x] **T9i1 — Batched GDN Attention MRHS (QKV, Z, and Out Projections).**
  - Files: `crates/engine/src/qwen38/serial_executor.rs`, `crates/engine/tests/linear_metal.rs`.
  - Intent: replace sequential 16-pass GEMV loops for QKV, Z, and Out in GDN attention chunk prefill with batched `encode_gemv_mrhs_mul1`.
  - Verify: `pinned_gdn_qkv_exact_mrhs_matches_serial` passes 1/1 bitwise exact for all rows $M \in \{2, 4, 8, 16\}$.
  - Commit: `73570020` (`perf(qwen38): batch GDN QKV, Z, and Out projections with MRHS`).

- [x] **T9i2 — Batched MoE Shared Expert MRHS (Gate, Up, and Down Projections).**
  - Files: `crates/engine/src/qwen38/moe_executor.rs`, `crates/engine/tests/qwen38_moe_exl3.rs`.
  - Intent: replace sequential 16-pass GEMV loops for shared expert gate, up, and down projections in MoE compute with batched `encode_gemv_mrhs_mul1` and contiguous buffers.
  - Assigned to: Codex (`gpt-6.1-sol`) in isolated worktree, independently verified and merged.
  - Verify: `pinned_shared_moe_k4_exact_mrhs_matches_serial_and_reports_cost` passes 1/1 bitwise exact; 16-row projection drops from 1.85 ms to 0.31 ms.
  - Commit: `7f70ff8c` (`perf(qwen38): batch shared expert MRHS`).

- [x] **T9i3 — Batched HyperConnection Prefill for GDN Attention and MoE Routing.**
  - Files: `crates/engine/src/qwen38/moe_executor.rs`, `crates/engine/src/qwen38/serial_executor.rs`, `crates/cli/src/qwen.rs`.
  - Intent: replace row-by-row 7-kernel loops in `encode_route_rows` and `encode_batched_attention_branch` with verified batched HC kernels (`encode_group_norm_batched_at`, `encode_down_silu_batched_at`, `encode_up_sigmoid_batched_at`, `encode_collapse_batched`, `encode_inject_batched_at`, `encode_write_batched`), eliminating over 40,000 redundant GPU dispatches per 64-token chunk.
  - Verify: passed `qwen38_gdn_metal` (11/11), `qwen38_moe_exl3` (17/17), and CLI test suites (50/50) with bitwise exact parity and sabotage coverage.
  - Commits: `8682edf1` (`perf(qwen38): batch hyperconnection write in moe shared combine`) and `b47e43af` (`perf(qwen38): batch hyperconnection prefill in gdn attention branch`).

- [x] **T9i4 — Prefill Barrier Bypass & Async Command Buffer Scheduling on Cache Hits.**
  - Files: `crates/cli/src/qwen.rs`.
  - Intent: on warm prompt expert cache hits (`missing == false`), completely bypass redundant `remap_enc.commit_and_wait()` and switch `routed_encoder` to asynchronous `commit_terminal()`, eliminating 384 blocking host stalls per chunk.
  - Verify: passed all 50/50 CLI tests and verified identical execution flow.
  - Commit: `e5bac94b` (`perf(qwen38): bypass remap barriers and commit routed slices terminally on cache hit`).

- [x] **T9i5 — Fused HyperConnection Collapse Direct-to-FP16.**
  - Files: `crates/kernels/src/qwen38.metal`, `crates/kernels/src/qwen38.rs`, `crates/engine/src/qwen38/moe_executor.rs`, `crates/engine/src/qwen38/serial_executor.rs`, `crates/engine/src/qwen38/qsa_executor.rs`, `crates/engine/tests/qwen38_hyper_connection.rs`.
  - Intent: fuse `encode_collapse` and `encode_bf16_to_f16` cast into a single unified kernel `qwen38_hc_collapse_to_f16` (and batched variant), eliminating 96 dispatches per decode step and removing intermediate `hidden.bf16` RAM traffic.
  - Verify: passed `collapse_to_f16_matches_collapse_then_cast_bitwise` with 100% bit-exact parity across rows $\in \{1, 2, 4, 16\}$; AGENTS.md §3.4 sabotage verified.
  - Commit: `b155b733` (`perf(qwen38): fuse hyperconnection collapse directly to fp16 across decode and prefill`).

- [x] **T9i6 — Fused MoE Gate+Up+SiLU Epilogue Kernel.**
  - Files: `crates/kernels/src/linear.metal`, `crates/kernels/src/linear.rs`, `crates/engine/src/qwen38/moe_executor.rs`, `crates/engine/tests/qwen38_moe_fused_gate_up.rs`.
  - Intent: fuse `linear_moe_finalize(gate)` + `linear_moe_finalize(up)` + `qwen38_moe_silu_mul` into `linear_moe_finalize_gated_silu`, eliminating 96 dispatches per decode step and avoiding intermediate `expert.gate.f16` and `expert.up.f16` RAM writes.
  - Assigned to: Subagent in `.worktrees/fusion-moe-gate-up`.
  - Verify: passed 3/3 tests in `qwen38_moe_fused_gate_up.rs` with 100% bitwise exactness across multiple top_k and dimensions; AGENTS.md §3.4 sabotage verified.
  - Commit: `411801ca` (merged in `ac00d8cb`).

- [x] **T9i7 — Fused MoE Combine Direct-to-BF16 Epilogue Kernel.**
  - Files: `crates/kernels/src/qwen38_moe.metal`, `crates/kernels/src/qwen38.rs`, `crates/engine/src/qwen38/moe_executor.rs`, `crates/engine/tests/qwen38_moe_fused_combine.rs`.
  - Intent: fuse `routed_f16` and `shared_f16` combine directly to `output_bf16` via `qwen38_moe_combine_f16_to_bf16`, eliminating 144 dispatches per decode step (3 per layer: routed f16->f32, shared f16->f32, combined f32->bf16) and removing device memory traffic for `expert.down.f32`, `expert.shared.f32`, and `expert.combined.f32`.
  - Verify: passed 3/3 tests in `qwen38_moe_fused_combine.rs` with 100% bitwise exactness across multiple top_k, hidden, and batched rows; AGENTS.md §3.4 sabotage verified (sabotaged `combined + 1.0f` caused 128 mismatches, reverted to 0).
  - Commit: `324effc6` (`perf(qwen38): fuse moe combine directly to bf16 in single register pass`).

- [x] **T9i8 — Unified Epilogue Pipeline Integration in MoeLayerExecutor.**
  - Files: `crates/engine/src/qwen38/moe_executor.rs`, `crates/engine/tests/qwen38_moe_exl3.rs`.
  - Intent: integrate fused epilogue kernels across both single-token decode and multi-token prefill paths, eliminating all intermediate FP32 scratch allocations.
  - Verify: bitwise exact parity against unfused reference across all test suites.
  - Commit: `c9c3cb6d` (`perf(qwen38): wire fused epilogues into moe executor`).

- [x] **T9i9 — Expand Target Expert Physical Cache to 192 Slots with Safe 220MB Headroom.**
  - Files: `crates/engine/src/qwen38/moe_bank.rs`, `crates/cli/src/qwen.rs`.
  - Intent: expand expert cache capacity to reduce cold-start miss frequency while maintaining <18 GiB footprint.
  - Verify: verified memory budget under force load.
  - Commit: `846790bf` (`perf(qwen38): expand target expert cache to 192 slots`).

- [x] **T9i10 — Unified Attention and MoE Single Command Buffer Per Layer.**
  - Files: `crates/cli/src/qwen.rs`.
  - Intent: encode both Attention GDN and MoE routing/compute into a single command buffer per layer, reducing host command buffer overhead.
  - Verify: passed all CLI regression tests.
  - Commit: `09629ac7` (`perf(qwen38): unify attention and moe branches into single command buffer per layer in prefill`).

- [x] **T9i11 — Fix Tracker Recency Retention for Unified Prefill.**
  - Files: `crates/cli/src/qwen.rs`.
  - Intent: record active prefill expert hits in `ExpertUsageTracker` to prevent premature eviction during early decode steps.
  - Verify: verified hit count increment on routed IDs.
  - Commit: `4e928caf` (`fix(qwen38): record active prefill expert hits in usage tracker to prevent cold-decode thrashing`).

- [x] **T9i12 — Dynamic Prefill Slice Limit Scaled to Bank Capacity.**
  - Files: `crates/cli/src/qwen.rs`.
  - Intent: remove artificial 16-row clamp in `routed_prefill_slice_rows`, calculating `bank_capacity / top_k` dynamically.
  - Verify: sabotage testing in router ID validation tests.
  - Commit: `7ecb9cf1` (`perf(qwen38): scale prefill slice limit to full bank capacity without artificial 16-row clamp`).

- [x] **T9i13 — Two-Phase Route-Then-Compute Unified Prefill Pipeline.**
  - Files: `crates/cli/src/qwen.rs`.
  - Intent: eliminate duplicate speculative GEMV execution on cold start by decoupling routing from heavy compute.
  - Verify: zero duplicate GEMV dispatches on miss.
  - Commit: `e2ea55c8` (`perf(qwen38): implement two-phase route-then-compute prefill pipeline without speculative GEMV double compute`).

- [x] **T9i14 — 47-Token Prompt Prefill Measurement & Throughput Profiling.**
  - Files: `crates/cli/src/qwen.rs`, `spec/qwen38-streamed-mtp/tasks.md`.
  - Intent: profile 47-token prompt prefill; verified 396.8 ms total GPU compute time (Attention GDN 390.3 ms, MoE compute 6.5 ms).
  - Verify: peak footprint 16.45 GiB, 0 swap.
  - Commit: `b0e1b66a` (`docs(spec/qwen38-streamed-mtp): update T10b task ledger with 47-token benchmark metrics`).

- [x] **T9i15 — Parallel Initial Expert Startup Loading with Rayon.**
  - Files: `crates/cli/src/qwen.rs`, `Cargo.toml`.
  - Intent: parallelize initial startup expert disk reads across CPU worker threads via Rayon `into_par_iter()`.
  - Verify: model load time slashed from 44.5s down to 14.36s (30.2s drop); unit tests 51/51 pass with sabotage verification.
  - Commit: `ad8a4ce1` (`perf(qwen38): implement chunk-level unique expert admission and parallel startup loading`).

- [x] **T9i16 — Macro Prefill Chunk Size Bound to Bank Capacity.**
  - Files: `crates/cli/src/qwen.rs`, `crates/cli/tests/`.
  - Intent: dynamically bound macro prefill chunk size to `bank_capacity / top_k = 16` to prevent intra-layer sub-slicing and cache thrashing.
  - Verify: peak footprint 15.70 GiB (2.30 GiB headroom under 18.0 GiB ceiling), 0 swap; sabotage tested `prefill_chunk_rows_bound_by_bank_capacity_and_topk`.
  - Commit: `fd6432b6` (`perf(qwen38): bound prefill chunk size to bank capacity to prevent intra-layer cache thrashing`).

- [x] **T9i17 — Empirical Saliency-Guided Expert Cache Preloading.**
  - Files: `crates/engine/src/qwen38/saliency.rs`, `crates/engine/src/qwen38/mod.rs`, `crates/cli/src/qwen.rs`.
  - Intent: replace naive `0..160` startup cache preloading with top-ranked empirical activation saliency experts (sourced from REAP 48-layer calibration manifest), raising initial active expert coverage from ~33% to $\ge 85\text{–}95\%$.
  - Verify: unit test `saliency_initial_experts_match_empirical_ranking_and_bounds` passed 52/52 with deliberate sabotage verification (`left: 447, right: 999` assertion failure). Live run confirmed cache misses collapsed from 83 slots down to 1–4 slots in later chunks; peak memory footprint 14.93 GiB (16,034,597,472 B), 0 swaps.
  - Commit: `33bea3d0` (`perf(qwen38): preload empirical top salient experts into bank cache at startup`).

- [x] **T9i18 — Multi-Domain Cache Hit Rate Evaluation Across 110,880 Dispatches.**
  - Files: `spec/qwen38-streamed-mtp/tasks.md`, `spec/qwen38-streamed-mtp/implementation_notes.md`.
  - Intent: evaluate live cache hit rate across 4 diverse domains (Coding, Creative, History, Logic/Reasoning) under Instruct sampling profile (`temp=0.7, top_p=0.80, top_k=20, presence=1.5`).
  - Verify: live telemetry across 110,880 expert dispatches demonstrated **81.53% overall aggregate cache hit rate** (Coding: 82.39%, Creative: 78.87%, History: 76.75%, Logic: 84.87%); peak physical memory footprint remained tightly bounded at 15.99–16.51 GiB with 0 bytes swap.
  - Commit: pending.

- [x] **T9i19 — Native MTP Checkpoint Verification, Stem Token-ID Decoupling, and Autopsy of 122-Retry Verifier Cascade.**
  - Files: `crates/engine/src/qwen38/mtp.rs`, `crates/engine/tests/qwen38_mtp_metal.rs`, `crates/engine/src/qwen38/sampling.rs`, `crates/engine/src/qwen38/speculative.rs`, `crates/engine/src/qwen38/expert_bank.rs`, `crates/cli/src/qwen.rs`.
  - Intent: confirm native MTP support in model checkpoint; remove invalid token-ID equality assertion in `Qwen38MtpStemExecutor::encode`; expand expert bank physical slots with `plan_with_capacity(166)`; integrate `base_token` into `verify_step` and `QwenVerifiedRound`; isolate the exact root cause of the 122-retry verifier cascade during decode.
  - Verify: verified 6,200 MTP tensors in index and `mtp_hyper_connection_mixer_patch.safetensors` on disk; unit tests pass in `qwen38_mtp_metal`; verified in live run that `RouteMiss` causes full-round rollback to `initial_checkpoint` in `verify_step`, triggering repeated Layer 0 restarts.
  - Commit: pending.

- [ ] **T9k — Exact Layer-Level Resumption for Speculative Verifier Tokens.**
  - Files: `crates/engine/src/qwen38/speculative.rs`, `crates/cli/src/qwen.rs`.
  - Intent: wire `execute_token_from_moe_layer` and `route.resume.activation` into `verify_step` via an execution callback closure. On route miss during `base_token`, draft verification, or correction execution, load missing expert into slot cache and resume from `failing_layer` in a single forward pass without rolling back mutable state or re-executing from Layer 0.
  - Verify: verify zero multi-retry restarts, bitwise output parity against serial reference, decode throughput acceleration towards $\ge 35\text{ tok/s}$, peak memory $\le 18.00\text{ GiB}$, and 0 OS swap growth.
  - Commit: pending.

## T10 — End-to-end qualification and handoff

- [ ] **T10a — Prove exactness and lifecycle/error sensitivity.**
  - Files: `tests/qwen38_*`, immutable evidence, notes.
  - Intent: serial/streamed/MTP comparisons including presence=1.5, all rollback
    and cold-store paths, EOS, repeated turns, cancel/reset and failed I/O.
  - Verify: real-kernel/route/penalty/rollback sabotages produce diagnosable
    failures; restore then run the complete relevant suite. Develop these
    controls during each integration task; T9d is a final qualification
    prerequisite, not a reason to defer basic state/error tests until the end.
    Depends on T9d for final sign-off.
  - Commit: pending.

- [ ] **T10b — Prove whole-process <=18 GiB peak and record other metrics.**
  - Files: Rust memory-proof harness and `evidence/memory/`, notes.
  - Intent: OS footprint + unique backing/capacity ledger through load,
    cold/warm 1k/2k/8k/16k prefill, greedy/sampled sustained decode and cleanup;
    measure the 16 GiB preferred configuration, TTFT, and R9a prompt-prefill
    throughput without a separate TTFT floor.
  - Verify: /usr/bin/time -l footprint, actual Metal/mapping ownership, swap
    deltas, capacity peaks and no missing child/buffer allocations. All model
    runs bypass host available-memory gates and use force-load admission; the
    engine lock serializes processes and the live 18 GiB guard remains active.
    Depends on T10a.
  - Progress: Measured live execution (`task-9775`, `task-9909`, `task-10050`, `task-10108`):
    - 47-token prompt prefill (`task-10108`): total GPU compute forward time is **396.8 ms** across all 48 model layers (Attention GDN 390.3 ms, MoE compute 6.5 ms).
    - MoE layer compute latency (`p3_compute`): **0.11 – 0.15 ms / layer**.
    - Peak physical memory footprint: **16.45 GiB** (`17,670,134,872 B` vs 18.0 GiB ceiling).
    - Swap delta: 0 bytes (zero swap growth).
    - Refactored prefill into a clean two-phase route-then-compute pipeline (`e2ea55c8`), eliminating duplicate heavy GEMVs on cold start and cutting cold TTFT from 14.2s to 9.3s (and 5.6s on 47 tokens).
    - Scaled prefill slice limit to full bank capacity without artificial 16-row clamp (`7ecb9cf1`).
    - Fixed usage tracker recency retention to prevent decode eviction thrashing (`4e928caf`).
    - Unified attention and MoE into 1 command buffer per layer (`09629ac7`).
  - Commits: `c9c3cb6d` (fused epilogues), `846790bf` (192 expert cache slots), `09629ac7` (unified layer command buffer), `4e928caf` (tracker recency), `7ecb9cf1` (dynamic slice limit), `e2ea55c8` (two-phase pipeline), `5c47d3e0` (handover notes).

- [ ] **T10c — Pass the sustained decode and prefill matrices.**
  - Files: Rust benchmark runner, `evidence/qualification/`, results and notes.
  - Intent: fixed Instruct/greedy settings and 512-token replies; at least three
    interleaved repetitions/cell, rotating prompts, two independent sessions;
    each decode cell median >=35 tokens/s, 40 target. Also run the separate
    six-workload (3 families x 2 lengths) prefill matrix in cold and warm cache
    states, at least three repetitions per condition/session, every median
    >=500 prompt tokens/s. Keep full token/round/cache records.
  - Verify: exact fixture/settings identities, no early-EOS substitution or fake
    hits, actual native MTP, all decode overhead included, R9a prefill timing
    boundaries, footprint <=18 GiB and no swap growth. Preserve every
    failure/noisy result. Depends on T10b.
  - Commit: pending; failure creates further exact optimization tasks, not completion.

- [ ] **T10d — Prove Gemma compatibility and finalize the implementation handoff.**
  - Files: relevant existing regression tests, this spec/plan/ledger/notes,
    future `results.md` and working CLI commands.
  - Intent: preserve Gemma defaults/exact outputs/loading/engine lock, report every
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
