# Plan: Qwen backend, exact expert streaming, and native MTP on M4 Pro

Implementation scope is active following the user's resumed-goal instruction;
D1r3 was a docs-only review. D2 is complete. The implementation worktree is at
`ef2c226e` plus substantial
dirty changes, including a concrete CLI, a 64-row chunk path, generic GEMM calls,
and altered GDN stride interfaces. T5b5d restored the focused GDN suite and
qualified compact/padded sequence strides; T5b5e added fail-closed routing.
The connected target path remains
unqualified. Do not implement a second CLI or assume component tests validate
the dirty runtime. Sampling/speculation CPU suites run, but do not establish
live target/MTP or full chunk correctness.

The authoritative documents/evidence are in the main project's
`spec/qwen38-streamed-mtp/`. Source inspection and future implementation use
branch `qwen38-implementation` at `.worktrees/qwen38/` inside the project;
the main checkout's code has not been merged with that branch. Do not use
temporary paths for specs or worktrees. See `handover.md` for exact locations.

Historical archived all-hit target rows cost about 159 ms. The newer short
arithmetic/10.33-GiB/layer-speed claims have no matching raw qualification
records here. Neither those claims nor the older few-token tests establish
8k/16k prompt support, the non-thinking profile, exact long-context state or
either throughput floor. Preserve >=500 pp/s, >=35 emitted tok/s (40 target),
and <=18 GiB complete-process peak (16 preferred).

Run model commands directly; do not wrap them in `gpuq` or gate on host free
memory. The engine lock returns 75 when busy. Use the worktree's separate
target directory and keep the live 18 GiB guard armed. Historical commands in
old task outcomes/notes describe prior runs, not the current operating policy.

## 2026-10-24 review: prerequisites and experiment value

Source paths below refer to `.worktrees/qwen38/`, not main's engine. The dirty
source identity must be archived before future runtime evidence is accepted.
The review changed no product source and ran no full model. Findings are
static unless an observed test failure is explicitly stated.

| Finding / affected path | Consequence | Smallest useful next check / task |
|---|---|---|
| GDN stride API initially had six callers missing the new parameters; extent calculation also rejected the one-token case | Fixed by T5b5d; focused connected test now covers compact rows, packed QKV, offset and overflow boundaries | Proceed to T5b5e/f; this does not qualify the whole chunk executor |
| Serial and batched `qwen38_moe_topk` in `qwen38_moe.metal` leave `0xffffffff` when probabilities are invalid, then index logits with it | The reported layer-2 sentinel is also an unsafe read; it does not identify which upstream stage broke | T5b5e: reject invalid routing before dereference; T5b5f: trace the first divergent boundary from embeddings through layer 2 |
| CLI loops `ple.encode_branch` into one encoder; `ple_executor.rs` immediately uploads every row into the same packed/head/bias/map buffers | Earlier queued rows can consume later host data; GDN fixes alone cannot establish correctness | T5b8a: two distinct queued rows, immutable upload slices through GPU completion; EOS-aware context handoff; exactly one PLE application per configured layer |
| Prefill row count is capped at `floor(bank_capacity / top_k)` (16 rows at 160 slots/top-k 10), although actual unique expert unions can be much smaller than row×top-k | A 24-row prompt trial selected 175 unique layer-0 experts and correctly failed closed; a smaller 20-row candidate may fit but needs an interleaved timing and independent-output comparison | T5b9a2 measured fixed 20-row chunks with the unique-union capacity guard intact; 24 rows is rejected for this prompt. Keep default 16 until varied prompts and exact overflow recovery are proven |
| Serial execution finishes encoding downstream layers after a sticky route miss; their route logits depend on outputs produced with a missing expert slot | Loading every traced ID can cache/evict based on poisoned downstream activations and add rereads on retry | T8d1a: validate all IDs but fetch only through the first layer whose route is not cached; exact replay remains the control |
| Advisory prefetch from downstream routes produced during a route-miss attempt | IDs are computed from poisoned activations and cannot be trusted for execution; safe prefetch may reduce retries if miss status stays sticky and the token checkpoint restores. Qualify against the corrected exact shared-expert path, not a chunked GEMM control with a known one-ULP parity bug | Corrected-source T8d1c A/B/A/B measured prefix-only 354.00/349.74s, 1,438 misses, 0.189/0.190 tok/s versus filtered hints 60.62/61.35s, 173 misses, 1.359 tok/s; all 64 greedy IDs match. Keep sentinel filtering and trusted-only hit accounting. Multi-prompt, sampled, context and memory qualification remain open; both speed floors remain unmet |
| Live phase profile for the 33-token prefill | Small QSA/GDN-only improvements cannot close the 500 pp/s gap if routed/shared MoE dominates end-to-end chunk time | T9a4 measured 3.534 s across chunk MoE phases versus 0.296 s in attention encoding (8.8 pp/s overall); profile routed/shared expert projection, grouping and weight reuse before extending attention batching |
| Live serial target profile for decode | Speculation/cache improvements cannot reach 35 tok/s if one exact target pass is already above the per-token budget | T9a4 measured four target attempts at 3,155 dispatches and 160.8–162.4 ms GPU own time each for a one-token request; even a miss-free single pass is 5.7x above the 28.6-ms budget. Prioritize reducing target MoE/projection cost and retry count; MTP acceptance alone is insufficient |
| Connected batched MoE checkpoint test | Matching route IDs do not prove expert projection, activation, combine or HC residual parity | Initial M=2 row-0 output failed because shared K4 GEMM differed by one FP16 ULP. Per-row serial-order K4 GEMV now passes exact M=2/M=4 projection and output tests; retain this fallback unless a grouped implementation is also bitwise exact |
| Real chunk MoE routes repeat experts across rows | Flattening row×rank into dynamic K2 slots rereads selected weights; route deduplication also adds grouping and gather work | T5b9b grouped K2 projection with unchanged transforms, outputs and per-row accumulation. Pinned-checkpoint M=2/M=4 projections and outputs passed exact comparison; a deliberate FMA mutation failed. The recorded A/B numbers are invalid: commands launched the stale worktree `./target/release/kaplumba` (Oct 24), not the Oct 25 binary built in the isolated `CARGO_TARGET_DIR`, so the env toggle/source was not exercised. Re-run interleaved A/B/A/B using the absolute isolated binary before accepting or rejecting. No grouped K2 code is active |
| Every row applies identical resident shared-expert K4/Mul1 weights | Per-row exact GEMV rereads shared weights, while general GEMM changed a result by one FP16 ULP | A K4 multi-RHS kernel retained the serial FMA/reduction order and passed bit-exact M=2/M=4 full MoE stage parity; its targeted FMA mutation failed diagnostically. Its recorded A/B numbers have the same stale-binary flaw and cannot support a performance decision. Re-run interleaved A/B/A/B using the absolute isolated binary. No K4-MRHS code is active |
| Batched GDN QKV/Z/Out GEMMs differed from serial decode-order GEMV; the first 15-token same-source comparison diverged at layer-0 GDN recurrent state, even without a chunk boundary | This changes persistent recurrence and all later logits, so token-ID agreement alone was insufficient to qualify prefill | T5b9a3 replaced those projections with per-row GEMV and retained the nonterminal chunk completion fence. Full 112-region state and terminal-logit fingerprints now match the per-token oracle for 15- and 29-token prompts (including a 16-row boundary). Add automated regression coverage, test more tails/families/MTP, and measure an exact batched alternative; the current path is only 8.354 pp/s and remains far below 500 |
| Current 64-token MTP run needed 1,460 route-miss retries; greedy token IDs matched explicit serial mode, whose decode rate was also only 0.177 tok/s. New 21-token probes found verifier's first miss at layer 0, then serial retries advanced through layers 1, 10, 22, 28; 0, 1, 26; 0, 2, 23, 46; and 0, 1, 5 across four generated tokens. | Full-token replay dominates repeated recovery. The initial layer-0 verifier miss alone preserves no prefix, but subsequent serial retries expose later valid prefixes that can be retained. | T8d1b: implement a bounded exact resume pilot; compare every resumed state/logit and request-level A/B against replay. Revert unless exact, <=18 GiB, and faster beyond spread. |
| `commit_terminal` only submits; next route wait includes earlier compute, and a nonterminal chunk returns without a completion boundary before CPU reuse | Shorter CPU encode timing is not equal to less GPU/request time; next-chunk host writes can race | T8d1: prove leases/completion/error propagation, then compare complete multi-chunk wall time |
| CLI previously recorded prompt taps and advanced MTP counters without executing prefix rows | Later sparse attention could read uninitialized prompt history and draft acceptance stayed low | T5b10a executes actual MTP stem/QSA/MoE rows from target hidden taps and advances the prefix only after success. Prefix rows omit the vocabulary readout because it writes only transient proposal logits; actual proposals retain the readout. A pinned 29-token fixture has identical target logits and all 112 persistent-state region hashes with and without prefix readout. Replace per-row CLI execution with an exact batched path only after component boundaries match; prefill remains ~7.4 tok/s, MTP accepts only 1–2 proposals/24 tokens, and lifecycle/tap mutation tests remain open |
| CLI drafts all rows using the committed sampler prefix; verification recomputes proposal probabilities after accepted earlier drafts | With presence=1.5, row >=1 can use a different proposal law from the one drawn | T6c4: temporary causal draft history plus immutable actual proposal distributions; test repeated drafts and support changes |
| CLI capacity is hard-coded to 8,192/16,384; validation estimates words; TTFT stops at prefill completion | The 16,384+512 cell is rejected and TTFT omits sampling/first streamed output | T5c2a: exact-token capacity admission >=16,896 and real output timestamp; T5b12 timer includes completed initial MTP work |
| T9c claims ~3 MB rollback; T9d observes only accepted-count EMA | Neither proves its original optimization acceptance | Reopen T9c/T9d: layout is 115,673,416 B rollback; compare measured copy/replay cost and total ms per committed token |

Do not assume the PLE race is the sole source of the layer-2 failure. Inspect
the first differing/invalid stream, GDN state, residual, router input and
logit with fixed token IDs and frozen weights. Compare repeated serial and
chunk stages, including all four replicated embedding streams. Use 1/2/19
rows first and a 64+1 two-chunk case after small traces agree. Diagnostic
readbacks belong in tests, not unconditional production CPU handshakes.

Task order: `T5b5d -> T5b5e -> T5b5f`; stride and router guards are complete;
continue diagnosis at T5b5f, then repair the
identified seam in its bounded task (`T5b8a`, `T5b9a1`, `T8d1`, or T5b6).
Resume the projection gate T5b5a/b/c before promoting current generic GEMM
calls or adding QSA GEMM calls. Correctness repairs may proceed without a
speed result. Optimizations follow this decision table:

| Candidate / metric | Falsifying experiment | Promotion or rejection |
|---|---|---|
| Current GDN K4 GEMM / pp/s, TTFT | One real projection, 19 then 128 distinct rows, actual arena offsets, serial FP16 and BF16 boundary identity | Any mismatch rejects this dispatcher for the exact Qwen path; use serial-preserving row batching/reuse; do not weaken R3 |
| QSA projection batching / pp/s | After GDN gate, qualify each Q/K/V/Out plus indexer projection family and dtype boundary, then one causal QSA layer | Extend only when exact and connected-layer wall time improves beyond spread; per-query pooling/selection stays causal |
| All-hit route+compute submission / pp/s, decode | Immutable complete route map, no CPU reuse until completion, forced miss and GPU-error controls; interleaved full chunk/request timing | Worth testing after lifetime repair; cache presence alone never proves all native routes hit; misses must leave no committed divergent state |
| Larger C / pp/s, memory | Compare 64 and admitted 128/256 chunks with real union traffic and peak ledger; prove subdivision for kernel bounds | 512 is a maximum, not a required default. Current workspace limit is 256; preserve correctness through tails/subchunks before enlarging anything |
| Cache/prefetch / TTFT, pp/s, decode | Actual native route/byte trace and useful I/O bandwidth under the admitted budget | Only transfer policy may change; retain on complete-wall improvement after counting wasted reads, staging, uploads and eviction |
| Rollback replay / memory, decode | Exact current layout and copy timing first; replay prototype only if copy/peak is material | Retain snapshot fallback unless an exact alternative earns a measured benefit; no prototype solely to complete a checkbox |
| Adaptive depth / decode | Fixed depths 1..4 plus serial at identical profiles; complete cost per emitted token with spread | EMA-only heuristic remains an experiment; no performance qualification without timing; respect remaining output/context even below min_depth |

At 500 pp/s a 64-row chunk has only 128 ms average, not 1.024 s (that is
the 512-row budget). At 13–15 pp/s, if reproduced, the gap is 33.3–38.5x.
Even applying the reported 33.06-ms layer saving to all 36 GDN layers saves
only 1.19016 s per chunk; it cannot establish the whole target. A route wait
can absorb prior GPU compute, so summing 48 waits is not removable overhead.
Remove the unmeasured 960-ms/500-pp/s promise; measure remaining phases and
actual critical-path overlap first. If an optimistic measured compute/I/O
bound misses the floor, record the gap and next exact experiment before
expensive qualification. This keeps necessary repairs and useful experiments
implementable without pretending feasibility is already demonstrated.

## Architecture and data flow

```text
CLI model_type dispatch -> Qwen38Config + immutable snapshot manifest
                       -> Qwen tokenizer / non-thinking chat template
                       -> exact-length input IDs
                              |
             fixed-budget Qwen38Session (one user, one request)
                              |
    embedding rows -> four HC streams -> 48 interleaved attention/MoE blocks
                    |                |                 |
             PLE rows from SSD   GDN f32 state   QSA KV + pooled index
                                                      |
                    native router -> GPU expert-to-slot map
                                         | hit: grouped selected-expert Metal
                                         | miss: bounded read_at -> safe slot
                                         + exact routed/shared expert reduction
                              |
                  final mixer -> full head -> penalized target distribution
                              |
    native MTP drafts -> 2..4-row initial verify -> exact accept/correct
                              |
     commit accepted prefix / rollback GDN, PLE, KV/index, HC, presence history
                              |
                        normal CLI token stream
```

Introduce a separate Qwen backend and preserve existing Gemma types/APIs. Reuse
generic safetensors readers, EXL3/Metal infrastructure and sampler primitives
where their contracts apply. Dispatch in the CLI before invoking Gemma-specific
inspection/validation; do not loosen `Gemma4Config` to accept a different graph.
Avoid a broad model abstraction refactor while the Qwen path is unqualified.

## File/module touchpoints

The table distinguishes current implementation from the remaining interfaces.

| Path | Current behavior | Intended future change |
|---|---|---|
| `crates/engine/src/config.rs` | Gemma dimensions/layer types; summary-rate gate | Preserve Gemma; separate Qwen parsing in `qwen38/config.rs` |
| `crates/engine/src/safetensors.rs` | Generic headers/index plus Gemma graph inspection | Reuse low-level readers; Qwen selection/validation in its backend |
| `crates/engine/src/qwen38/mod.rs`, `config.rs`, `weights.rs` | Present; isolated config, checkpoint inventory, layer plan, resident fixed-weight owner and live memory guard | Keep Qwen separate from Gemma; finish budgeted streamed expert ownership and session integration |
| `crates/engine/src/qwen38/tokenizer.rs` | Present; non-thinking renderer, template/tokenizer loading and streaming detokenizer | Wire into the Qwen CLI and verify generated output lifecycle |
| `crates/engine/src/qwen38/reference.rs` and component references/tests | Scalar HC/GDN/QSA/PLE/MoE/EXL3 fixtures exist; some real checkpoint tensor samples are covered | Close the aggregate T1c semantic gaps, especially complete head/MTP and end-to-end target oracle coverage |
| `crates/engine/src/qwen38/hyper_connection.rs`, `gdn.rs`, `qsa.rs`, `ple.rs`, `moe.rs` and layer executors | Serial branch encoders and dirty multi-row GDN/HC/MoE integration exist | Repair and qualify connected chunks before extending projection batching |
| `crates/engine/src/qwen38/model.rs`, `prefill.rs`, `serial_executor.rs`, `crates/cli/src/qwen.rs` | Resident target, route tracing, serial fallback and dirty CLI chunk executor exist | Consolidate a correct admitted production prefill path; avoid duplicate schedulers |
| `crates/engine/src/qwen38/serial_driver.rs` | Model-independent greedy driver; dirty CLI separately binds resident execution | Reconcile lifecycle contracts and production sampled/MTP orchestration |
| `crates/engine/src/qwen38/serial_executor.rs` | Explicit per-executor dispatch policy exists; dirty CLI overrides default to 2000 | Reuse T7c evidence (retain 50 unless a new exact interleaved A/B earns a change); command-count reduction alone is insufficient |
| `crates/engine/src/qwen38/expert_store.rs`, `expert_cache.rs`, `expert_io.rs` | T8a sidecar, T8b cache planner/identity manager, and T8c bounded verified IO pool implemented; T8d GPU map execution pending | Direct I/O and exact cache-hit execution |
| `crates/engine/src/qwen38/mtp.rs`, `sampling.rs`, `speculative.rs` | Executors/controllers and dirty CLI draft/verify adapter exist; runtime prefix/proposal-law defects remain | Repair causal state/laws, GPU rollback and complete live lifecycle |
| `crates/engine/src/qwen38/metrics.rs` | T7b typed request/round/cache/I/O ledger exists; CLI prints a smaller independent set | Wire existing counters and terminal outcomes into actual runtime/timing boundaries |
| `crates/engine/src/lib.rs` | Exports Qwen and Gemma modules | Preserve existing entry points |
| `crates/engine/src/sampler.rs` | Temperature/top-k/top-p; advanced min-p/repetition, no presence field | Reuse primitives from the isolated Qwen sampling module without changing Gemma defaults |
| `crates/kernels/src/linear.rs`, `linear.metal` | Integer MUL1 decode exists; specialized MRHS is K3/MCG | Qualify small-row MUL1 K2/K4 weight reuse separately |
| `crates/kernels/src/qwen_sampling.rs`, `qwen_sampling.metal` | Present; explicit Qwen-only presence-aware sampler kernels | Keep construction isolated to Qwen; integrate with target and MTP verify rows |
| `crates/kernels/src/qwen38.rs`, `qwen38.metal` | Present; HC, GDN, QSA, PLE, router/slot mapping and expert reduction kernels | Add sequence/MRHS kernels where whole-token measurements show a path to the speed floor |
| `crates/kernels/src/lib.rs`, `encoder.rs` | Shared Metal device/encoder, bounded submissions | Expose Qwen kernels; narrow safe encoder additions only if measured |
| `crates/cli/src/args.rs`, `main.rs`, `qwen.rs` | Qwen selection/profile and runtime dispatch exist on the implementation branch | Qualify exact-token headroom, controls and errors while preserving Gemma defaults |
| `crates/engine/src/metrics.rs`, `crates/cli/src/report.rs`, `main.rs` | Existing generation/CLI metrics | Add explicit Qwen fields without changing existing metric meanings |
| `crates/engine/tests/qwen38_*.rs`, `crates/engine/examples/qwen38_*.rs` | Component references, kernel tests, resident-load/continuation harnesses and frozen fixtures exist; no long-prompt or MTP acceptance harness | Add full prompt, exactness, memory, MTP and 12-cell performance qualification in Rust |
| `spec/qwen38-streamed-mtp/evidence/fixtures/` | Frozen 8k/16k text prompts, token IDs, source snapshots and manifest are present | Preserve immutable fixtures; add raw benchmark runs, mutations and conclusions |

Use a dedicated worktree and target directory for parallel implementation.
Do not absorb, revert, or stage unrelated changes from another worktree.

## Checkpoint inspection and source semantics

- Pin revision, config/tokenizer/template/quantization hashes and every source
  file's size/hash. Use actual tensor ranges, not file-level bpw, for allocation.
- This snapshot's text prefix is `model.language_model.layers.N`; expert names
  are `.mlp.experts.E.{gate_proj,up_proj,down_proj}.{trellis,suh,svh,mul1}`.
  They are individually stored experts, not an already stacked Sushi bank.
- Read module rate from tensor geometry/metadata. The target routed experts use
  trellis shapes `[160,40,32]` / `[40,160,32]` (K2); most dense projections and
  the output head use K4; native MTP input projections include K3. The summary
  `bits=2.05` is not a fractional-kernel request.
- Parse signs, scales, MUL1 marker/window/layout explicitly. Preserve bitstream
  and transform/arithmetic boundaries; require errors for unsupported metadata.
- Reconcile MTP four-stream input conditioning and final mixer against pinned
  implementations. The supplied patch contains three `mtp.hyper_connection_mixer`
  tensors totaling 13,127,680 payload bytes. The main index does not name those
  mixer tensors. Do not silently replace them with the target mixer or ignore
  the patch; record the chosen authoritative head semantics and fixtures first.
- Establish an independent Rust semantic reference for small components and
  real-weight bounded fixtures. Cross-backend FP summation can differ, so freeze
  the serial Rust target's arithmetic before requiring exact optimized/MTP
  equality. A toy model or the same production decoder called twice is not an
  independent EXL3/Qwen semantic oracle.
- T1c1 first checks actual K2/K4 checkpoint trellis tiles with a test-only
  scalar implementation of EXL3's bit-ring state extraction and tensor-core
  permutation. It compares raw states and MUL1 values against the production
  CPU decoder. It proves neither Qwen's surrounding tensor transforms nor the
  Metal kernel; those and native MTP remain in T1c.
- T1c2 freezes the MTP hidden-input normalization as a separate full-vector
  scalar reference. Current vLLM and oMLX paths flatten the four streams before
  `pre_fc_norm_hidden`; an EXLlama experimental implementation instead applies
  per-stream normalization. Keep these behaviors explicitly distinguishable:
  HC branch normalization is per-stream, while the MTP pre-FC choice is a
  checkpoint semantic that must be confirmed against the official model path
  or empirical MTP acceptance before wiring the head.
- T1c3 freezes the MTP stem's shared hidden projection plus broadcast token
  embedding residual: project each stream with the same `fc_hidden`, project
  the token embedding once with `fc_embedding`, and add that result to every
  stream. This scalar contract is not a substitute for the eventual target/MTP
  logit and acceptance comparison.
- T1c4 freezes the full HC read/inject/write calculation with independent
  scalar matrix products. Its write takes one hidden-width branch vector and
  broadcasts it across streams using per-stream injection weights; this corrects
  an earlier scalar helper that incorrectly accepted per-stream branch values.
  It enables T4a without claiming that GDN, QSA, PLE,
  routing, or head semantics in the aggregate T1c task are complete.
- T1c5 isolates the checkpoint GDN per-token recurrence from the causal
  convolution cache. Its CPU oracle consumes post-convolution BF16 Q/K/V and
  projection activations, then freezes Qwen4Exp's Q/K normalization, 16-to-48
  head mapping, FP32 decay/update state, BF16 beta/output rounding, and gated
  RMS output. Causal convolution history remains a separate unresolved T1c
  semantic requirement before T4b can be considered fully grounded.
- T1c6 freezes Qwen's causal depthwise convolution window and state update:
  chronological kernel taps consume the prior `kernel_size - 1` BF16 values
  plus the new projection, apply SiLU, and retain the newest history. It checks
  single-step and chunk boundaries before the fused T4b kernel is written.
- T1c7 isolates QSA's discrete indexer mask from the learned projections and
  attention-value path. The CPU oracle accepts already transformed index
  queries and pooled keys, then applies the checkpoint's FP32 positive-part
  multi-head score, causal complete-block budget, top-512 selection, and
  incomplete-tail inclusion. T4c0 validates raw-key pooling and block selection
  on already normalized/RoPE-transformed fixture inputs; T5a must independently
  validate the learned index projection, RMS normalization and RoPE integration
  with pinned tensors. T4c1 validates sparse Qwen K/V attention. The oracle is
  not evidence for those paths.
- T1c8 isolates PLE's deterministic row-ID generation from table I/O and learned
  mixing. It freezes the pinned layer's SplitMix64-derived multipliers, prime
  head vocabularies/offsets, XOR n-gram hash, EOS-bounded left shifts, and
  rolling two-token context. T4d must still validate bounded row reads and
  identity, while a subsequent PLE semantic task must cover projections,
  gating, and dilated convolution before those are integrated.
- T1c9 freezes PLE grouped normalization, per-stream key/query scoring, the
  signed square-root gate, sigmoid value broadcast, and residual algebra on
  small synthetic vectors. T1c10 separately freezes its nine-value dilated
  depthwise convolution history and rolling state. Neither task replaces T4d's
  bounded n-gram row I/O or proves production EXL3 projections.
- T4d0 reads bounded `(row_id, head)` ranges from the pinned 128-shard EXL3
  n-gram tensor and decodes 160-wide K=4 MUL1 rings to FP16. T4d1 must model
  the pinned production dtypes: FP16 embeddings/projection results, FP32
  stream normalization and gates, FP16 norm-convolution input/state and
  convolution output, then FP32 residual addition to the stream stack. The
  short convolution has four taps spaced three positions apart (nine history
  positions). The older T1c9 BF16 oracle remains a semantic fixture, not a
  production-dtype bit-exact reference.
- T1c11 isolates routing policy and MoE output combination from matrix
  projection/expert execution: FP32 softmax, top-10, normalized selected
  weights, activation-dtype routing weights, and a separately sigmoid-gated
  shared expert. T4e0 pins routed-expert descriptors and adds a checked logical
  expert-ID to module mapping. T4e1 covers router/shared semantics in an
  independent dense scalar oracle for router projection, K2 routed/K4 shared
  tensor metadata, activation rounding, SwiGLU and reduction. Synthetic
  matrices isolate math; T1c1 independently covers MUL1 tile decoding.
  T4e2a ports routing/SwiGLU/combine primitives to Metal. T4e2b0 verifies real
  checkpoint projections through existing LinearKernels against an independent
  CPU reference. T4e2b1 builds the checked immutable per-layer logical-to-slot
lookup. T4e2b2a performs dense router projection, top-10 selection and
logical-to-physical slot mapping on GPU. T4e2b2b0 runs dynamic routed K2 packed
projections from those slots. T4e2b2b1a extends this path to per-rank inputs so
each expert's SwiGLU result can feed its own down projection. T4e2b2b1b composes
routed gate/up/down, shared K4, and MoE combine without a per-layer CPU
synchronization; no path assumes logical expert IDs are contiguous physical
slots.

## Resident budget and scratch ownership

Header-derived payload sizes from the five model shards:

| Group | Bytes | GiB |
|---|---:|---:|
| Routed target experts | 30,671,142,912 | 28.564728 |
| Backbone except embeddings/output head | 2,957,383,648 | 2.754278 |
| Output head | 318,351,364 | 0.296488 |
| Token embedding | 1,271,398,400 | 1.184082 |
| Native MTP in model shards | 700,846,632 | 0.652714 |
| Separate MTP mixer patch payload | 13,127,680 | 0.012226 |
| Vision (not loaded) | 449,509,776 | 0.418639 |

One routed expert, including its native side tensors, is 1,248,012 bytes. A
target position selects 480 expert instances = 599,045,760 bytes before cross-row
reuse. Resident backbone+head is 3,275,735,012 bytes; complete MTP plus the patch
is 713,974,312 bytes. MTP's full expert bank is small enough to budget resident.

An illustrative 18 GiB budget with 0.25 GiB of embedding/row pages and 2 GiB of
all other state/scratch/runtime leaves about 12 GiB for target experts (about
42% of their stored payload). This is a sizing hypothesis, not measured fit or
a hit-rate prediction. The implementation ledger must replace every estimate.

Ownership rules:

- Pin backbone/head, actual MTP tensors, cache slots and recurrent/rollback
  state; account for CPU metadata and any duplicate source pages. Borrow or
  safely copy aligned source ranges, never both invisibly.
- N-gram and token embeddings are row stores with bounded host buffers/page
  residency. Do not warm the complete n-gram file into spare unified memory.
- QSA keeps unquantized K/V and required raw/pooled index history. Derive bytes
  from actual dtypes/shapes, including allocator capacity and simultaneous old
  and new allocations. Prefer allocate-once admitted context capacity.
- Keep GDN FP32 state and bounded convolution/PLE histories. For MTP, initially
  prove snapshot/restore; then evaluate saved-start-state plus accepted-prefix
  replay rather than a full state copy for every proposed row.
- Prefill uses a fixed admitted chunk (current prototype 64; maximum 512,
  subject to every participating kernel/workspace bound), one-layer
  bounded expert-union workspace, fixed I/O bounce/read slots and ping-pong
  activation buffers. No retained lazy graph or `[heads,L,L]` tensor/mask.
- One budget ledger owns reservations and peak overlaps. Per-layer floors must
  hold a token's selected experts or an equivalent bounded union path. Shrink
  the expert cache before admitting additional state; never exceed 18 GiB.

## Interfaces and on-disk layout

Suggested internal responsibilities (names may change with a recorded reason):

- `Qwen38Model::load`: immutable source identity + validated config + byte budget;
  returns a single-owner session with typed state and a residency ledger.
  Acquire `crate::gpu_lock` before any model load/allocation. Start the existing
  current-process `GuardLease` before model allocations; keep it alive until all
  resident buffers are released, and check it between bounded load chunks and
  generation safe points.
- `Qwen38TensorStore`: validated index/header map plus checked bounded
  `read_tensor_range`/`read_rows` operations. It retains no payloads and rejects
  byte caps before allocating destinations. `Qwen38Model` owns uploaded fixed
  tensors and row caches separately from this source reader. Admission reserves
  actual arena allocation bytes, including inter-tensor alignment padding; it
  must not use packed payload bytes as a substitute for allocated bytes.
- `Qwen38ResidentLayout`: deterministic checked packing of fixed target tensors
  into bounded arena segments. The layout carries source tensor names, exact
  source lengths and destination offsets; loading is a separate GPU-owned step.
- `Qwen38StateLayout`: derive persistent KV, recurrent, convolution, index,
  PLE, sampler membership and rollback byte reservations from validated
  inventory and context size. `plan_budget_for_context` supplies the derived
  total to `Qwen38BudgetRequest.state_bytes`, so the admission path does not
  depend on hand-entered state estimates.
- Allocate the bounded mutable-state rollback slab in serial as well as MTP
  mode. A streamed expert miss can be discovered after earlier layers have
  mutated GDN, convolution or PLE state; restoring the same pre-token snapshot
  before each retry preserves the serial target. Include the slab in admission
  before generation and fail closed if the complete peak cannot fit.
- Prefill PLE currently reuses host-uploaded n-gram row inputs (`packed`,
  `heads`, `bias`, and `row_map`) for every token in one command buffer. Since
  those shared Metal buffers are overwritten before prior GPU dispatches are
  guaranteed to consume them, this is a data race that changes PLE history and
  logits across identical runs. Keep GPU batching and give each row in the fixed
  64-token chunk its own four small input staging buffers; retain the existing
  single-token buffers for decode. T5b5h owns this bounded staging fix and its
  active mutation check.
- QSA prefill also rewrites `qsa.query.position.i32`, `qsa.past.u32`, and
  `qsa.block.position.i32` on the host for each row while the previous row's
  dispatches may still be in flight. These scalar inputs need their own lane per
  token in the same fixed 64-row chunk. Decode and MTP each process one QSA row
  at a time and continue using the existing scalar buffers. T5b5i owns these
  position lanes and compares the resulting KV/index state with per-row
  completion.
- `forward_serial` / `verify_rows`: same target arithmetic and per-position
  sampler logits; verify returns accepted-prefix-restorable state, not an
  unrelated fast prefill path.
- `ExpertStore::descriptor(layer, expert)` resolves immutable byte ranges.
  `ExpertCache::resolve` returns stable GPU slot IDs or explicit missing IDs.
  `ExpertIo::fill` publishes a slot only after the entire record is verified/read.
- `SamplingProfile` carries the exact Instruct settings, generated-prefix
  membership, separate proposal RNG/probabilities, and exact target sampling.
- The CLI exposes explicit model path, non-thinking mode, budget, MTP toggle,
  max-new-tokens, sampler settings and JSON metrics. Exact flag spellings are
  implemented as parse/data in T5c1; runtime routing belongs to T5c2 after the
  functional chunk/state interfaces exist, before final throughput acceptance.
  The current
  argument parser is not a runnable Qwen backend.
- The Qwen metrics accumulator accepts completed observations and never prints
  or logs from the token loop. Total request/round wall durations are the
  throughput denominator; overlapping GPU, CPU, and I/O phase durations are
  diagnostic only and are not summed into throughput. Disabled mode retains no
  events. CLI serialization and live event call sites remain with T5c2/T8d after
  those interfaces exist.

T5c1 is CPU-only and may be completed before prefill: it parses and validates
the backend, exact Qwen defaults/overrides, budgets, context headroom, metrics,
and serial/MTP selection while preserving Gemma defaults. T5c2 performs actual
CLI model/tokenizer/renderer dispatch and binds the existing MTP controllers once
T5b9c/T5b10 have functional exactness evidence. It does not wait for T5b's final
500 tok/s result: live CLI overhead is part of acceptance, so making the
performance pass a prerequisite for CLI wiring would be circular. Parser tests
must not be presented as proof of Qwen runtime support.

For a lossless contiguous expert sidecar, use a versioned derived cache under
`~/.kaplumba/cache/qwen38/<source-digest>/experts-v1/`, outside the repository:

```text
experts.bin       # 24,576 records, deterministic layer/expert order
index.json        # format="kaplumba-qwen38-experts", version=1
manifest.json     # complete source identities + record/index hashes
```

Each record copies the native gate/up/down packed bytes and all required
side-tensor bytes, with explicit per-tensor dtype/shape/rate/layout/offset/length
in the index. Align record starts to 16 KiB and count all padding. Index fields
include layer/expert ID, offset, length, SHA-256, source revision/config/quant
digests, alignment and total file size. Check overflow, overlap, bounds, duplicate
IDs and incomplete coverage. Repacking changes placement only, never values.

Build one bounded record at a time in a sibling temporary directory. Verify
records against source bytes, flush data/index/manifest, then atomically publish
the completed directory. Interrupted or mismatched stores are refused/rebuilt;
no partial index is accepted. Normal open validates the source-bound index,
manifest, and payload size without scanning the 31 GB data file; each record is
SHA-256 checked before publication to a cache slot. Keep whole-file verification
as an explicit audit/test operation so process startup does not reread every
expert. Check free disk first: the 62.8 GB source snapshot
plus another roughly 31 GB sidecar may not fit the disk after acquisition. A
source-range reader remains the correctness fallback when repacking cannot fit;
lack of sidecar disk is not permission to delete source/user files.

The T8b cache reserves at least `num_experts_per_tok` page-padded expert slots
for every MoE layer. Its union floor is the checked sum of those per-layer
allocations plus two page-padded map generations per layer and bounded metadata
for eight active leases. Fail closed if that floor exceeds the admitted expert
cache budget. Distribute remaining capacity in deterministic round-robin order
to avoid starving a layer. At runtime, rank unpinned eviction candidates by
observed hit frequency divided by age, with least-recent use breaking ties;
route misses never affect routing or output. A published map is immutable for
its lease, and no more than two map generations per layer may be live at once.
T8c owns payload filling and verification; T8d owns Metal buffer publication.

T8c submits reads through a bounded worker pool into preallocated buffers bound
to `(layer, physical_slot)` identities. Worker count, queued jobs and aggregate
in-flight record bytes have fixed caps. Positioned reads retry `EINTR`, check
cancellation at 1 MiB boundaries, use uncached file access where supported,
hash each full record before completing, and clear the destination on every
failed/cancelled path. Only a consumed successful completion bearing the exact
reservation ticket may publish the cache mapping. Pool shutdown cancels and
joins workers. Sidecar open checks metadata and source identity without hashing
the 31 GB payload; whole-file hashing is an explicit audit operation.

Cache warmth initially lives in session memory: measured per-layer hotness plus
adaptive recency/frequency candidates, with stable GPU maps. No persistent usage
profile format is required. Trace files are diagnostic evidence, not a product
format or a predictor used to train on the qualification prompts.

## Decode/verify schedule and exactness

1. Build a correct serial target with bounded on-demand expert reads. Its speed
   is a baseline, not an acceptance shortcut.
2. Route on GPU and map all actual IDs to cache slots. A hit path must not
   unconditionally synchronize with the CPU at every MoE layer. Freeze slot
   mappings/leases while their GPU readers are in flight.
3. Begin with a proven fallback on misses. Then evaluate bounded groups of
   pre-encoded layers or one-successor deferred execution: a miss must either
   stop before dependent state is mutated or restore that exact state before
   resuming. Never execute a stale/unready slot. Metal ordering and CPU/GPU map
   publication require explicit proofs; CUDA atomics assumptions do not apply.
4. Read a cold expert with one positioned request where possible, through a
   bounded pool into shared buffers; use `F_NOCACHE`/appropriate read-ahead
   control to avoid page-cache duplication. Measure record-sized random reads,
   not a sequential or already-cached SSD number.
5. Evaluate next-layer routing predictions only to initiate I/O. Actual native
   routing still determines the executed top-10. Wrong predictions cost bytes
   and cache capacity, never change output. Report useful/late/wasted prefetch.
6. Native MTP proposes an initial depth of 1..3. Each verify row uses its own
   causal attention/GDN/PLE state and presence history. Greedy acceptance checks
   target argmax. Sampled acceptance uses `min(1,p/q)` with the actual proposal
   distribution and corrected rejection sampling; preserve full target support.
7. Commit only the accepted prefix/correction and restore every uncommitted
   state boundary. Bound rollback storage; retain a serial fallback and test
   cancellation/error cleanup with work in flight.
   In the CPU `QwenSamplingState::verify_round` controller, checkpoint RNG and
   committed-token history at round entry and restore both on `Err`; successful
   cancellation, EOS, and length stops keep exactly the verified prefix. This
   sampler transaction does not replace target/MTP GPU state rollback at the
   request owner.
8. Measure weight reuse in small-row MUL1 K2/K4 kernels and HC mixing. Existing
   MRHS is K3/MCG only; changing a dispatcher without the kernels is not support.
   Keep each row's serial arithmetic if greedy/logit identity is required.
9. Adapt depth from complete round wall time per committed token, accounting
   for discarded expert work and low-acceptance prose. Record fallback use;
   serial fallback cannot masquerade as the requested successful MTP feature.

Native MTP implementation is split into three acceptance boundaries. T6a1
loads all 700,846,632 bytes of model-shard MTP tensors and the separate
13,127,680-byte mixer patch into a validated MTP-specific resident layout, with
the live process guard active. T6a2a implements the MTP GemmaRMSNorm behavior
for its BF16 embedding scale and F16 flattened-hidden scale. T6a2b implements
the MTP BF16 conversion/copy and embedding-broadcast primitives with offset and
aliasing fixtures. T6a2c binds the vLLM-referenced pre-final four-stream target
tap to the current input token embedding at that same position, applies the
shared flattened-hidden and embedding projections using the pinned EXL3 tensor
geometry (currently K3 despite root `mtp_bits=2`), and produces the residual
MTP stem. On later draft steps the input is the prior draft token and the hidden
input is the prior MTP multi-stream output. T6a2c requires an aligned
pinned-checkpoint stem trace. The remaining MTP layer work is
split so each boundary has an independent pinned-checkpoint oracle. T6a3a1
derives validated EXL3 module metadata from MTP trellis/sign tensor extents and
binds `mtp.layers.0` fixed tensors; this is needed because the root quantization
config omits all MTP modules. T6a3a2a wires the first MTP QSA row at position
zero and proves it writes only the dedicated `mtp.kv`, `mtp.raw_index`, and
`mtp.pooled_index` regions; a contiguous MTP state cursor prevents reads beyond
the initialized prefix. MTP MoE is staged: T6a3b0 derives and semantically
validates the checkpoint's 512 MTP expert projection descriptors (1,536
gate/up/down modules); descriptor layout maps to generic shared-projection
`perm_mode`, while the specialized routed K2 slot kernel has its own fixed
`tk * tiles_n + tn` tile traversal. T6a3b1 copies routed expert trellis bytes
unchanged into the requested shuffled slot order. Tensor shape axes alone are
not proof of GEMV tile order: the pinned MTP oracle checks both kernel paths.
T6a3b1 builds an MTP-owned GPU expert bank and route map; T6a3b2 composes MTP
router, routed and shared
experts, and MLP hyper-connection. Every lookup is rooted in `mtp.layers.0`
and must fail closed rather than borrowing target-layer experts. The existing
MoE encoder will share its checked projection/combine core through a bank-view
interface while selecting fixed tensor roots explicitly; this avoids a second,
drifting copy of router and expert math. T6a3c applies the
checkpoint's MTP mixer patch and shared target readout, returning actual draft
logits and the next four-stream state. Only after that complete row exists can
T6a3a2b stream the actual prompt through MTP and initialize its KV/index prefix;
it compares QSA projections, rotary positions, cache rows, attention output,
and full-row state against an independent oracle. Prefix initialization must
not advance the cursor after a partial row. The
reference is current
Apache-2.0 vLLM source at
`/tmp/kaplumba-refs/vllm`; pinned target/proposal traces remain required to
qualify those choices.

The multi-row execution is split into independently reviewable phases.
T6b0 wires MTP positions 1–3 from the prior MTP stream output and proposed
token, with the MTP committed cursor selecting the position; a pinned resident
run checks that each KV position is written without changing prior key/value
rows. T6a3a2b0 separately verifies append-only raw MTP index rows and the first
four-token pooled block. T6a3a2b remains responsible for initializing MTP QSA
state across an actual prompt and comparing it with an independent oracle.
T6a3a2b1 isolates the checkpoint-backed index Q/K projection, RoPE, raw rows,
and first pooled row at both admitted contexts before the full prompt oracle.
T6a3a2b2 does the same for MTP Q/K/V projection, rotary keys, value rows, and
both persistent KV planes. T6a3a2b3 validates sparse selection, selected GQA
attention, gated projection, and residual output against CPU references. T6b
then adds bounded snapshots, rollback, and per-position target verification so
exact proposal acceptance can restore every mutable state boundary. These
prefix checks establish cache plumbing only; they do not claim that draft logits
equal target logits or that speculative acceptance is exact.

T6a3a2b4 connects this verified row path to the bounded serial prompt executor
for a one-token actual prompt and checks complete-row commit and failure reset.
For every successfully committed target input token, it consumes that token's
pre-readout tap, runs the persistent-state-producing MTP stem/QSA/MoE row using
the caller's exact MTP expert bank, and advances `mtp_committed_tokens` only
after all commands complete and the live guard passes. The new prefill entry
point holds one immutable MTP cache bank/map for the whole prompt, independent
of prompt length. Every row must route only to experts present in that bank; a
miss resets the request so the cache can expand and replay without publishing a
partial prefix. Prefix rows omit patched vocabulary readout because no prefix
row logits are consumed: the next row's stem starts from its own target tap,
and the readout only writes transient hidden/logit workspace. Actual proposals
still execute readout. T6a3a2b5 extends this integration to two consecutive prompt
tokens, compares MTP cache prefixes with a manually built actual-tap trace, and
forces a row-1 miss. T6a3a2b6 compares actual target-tap Q/K/V/index values with
the independent CPU oracle at both capacities. The pinned synthetic-stream CPU
QSA oracle remains the arithmetic foundation, and exact target-vs-draft
semantics remain T6b/T6c work. T6b is split into independently verifiable
steps: snapshot/restore mutable target-side state into the already budgeted
rollback slab; rewind append-only target/MTP row cursors without damaging an
accepted prefix; prove an actual target-token checkpoint/replay; restore the
start state and replay accepted target prefixes plus correction tokens after
rejection; checkpoint sampler RNG together with generated-token history; then
exercise EOS, cancellation, token limits, and reject/retry lifecycle
boundaries. The initial rollback strategy is one bounded snapshot plus exact
serial replay of accepted rows, not one full recurrent-state copy per proposed
token. This follows the ownership and memory constraints above and keeps
rollback storage independent of MTP depth. T6b3 is split into an actual pinned
first-row greedy rejection and correction replay (T6b3b), followed by the full
1–4-row acceptance/reject matrix (T6b3c). T6b3b deliberately advances the
target through the actual MTP proposal before restoring, so correction replay
must replace its KV/index suffix as well as restore recurrent state and cursors.
T6c starts with a pure sampling-state integration layer: greedy proposal
identity/correction and sampled `p/q` acceptance plus residual correction use
the actual presence-adjusted target and proposal distributions, then commit
exactly one accepted/corrected token to history. Live target-versus-MTP logits
and round acceptance remain end-to-end qualification work. T6c1 feeds the
actual prompt-row target and draft logits through this state API at both
capacities before multi-row exact acceptance is wired. Its seeded replay check
also exposed nondeterministic residual sampling caused by iterating a randomized
hash map; residual candidate order is now token-ID ordered, and the pinned row
must confirm identical sampled proposal and correction on replay.
T6c continues beyond the single-row wrappers: T6c2 adds a causal round
controller over target/draft logit rows with exact greedy or sampled decisions,
bonus-token handling, EOS, cancellation, and maximum-output boundaries. T6c3
feeds one complete pinned target/MTP logit chain into that controller at both
capacities. Synthetic lifecycle cases qualify the controller; they do not stand
in for the live pinned acceptance result or sustained throughput.

## Sequencing, dependencies and time budget

The completed independent tasks include T1c0-T1c6, T2a, T2c0/T2c1, and
T3a/T3b/T3c0. Aggregate T1c remains pending for causal GDN convolution, QSA,
PLE, MoE, and head semantics; completed commits and limits are recorded in
`tasks.md`. Do not mistake the
existing scalar/tokenizer/sampler pieces for a runnable backend. The completed
synthetic sampling, config, renderer, and HC tasks required no snapshot; real
token IDs, tensor inventory, and checkpoint semantics do. The task-level graph
is authoritative. At a high level: `D2 -> T1a -> T1b`; `D2 -> T1c/T2b/T2c`;
`T1c0/T1c4/T2b -> T4a`; `T1c6/T4a -> T4b0`; `T1c5/T4a/T4b0 -> T4b1`;
`T1c7/T4a -> T4c0 -> T4c1`;
`T1c8/T2b -> T4d0`; `T1c9/T1c10 -> T4d1`; `T4a/T4d0/T4d1 -> T4d2`;
`T1c11/T2b -> T4e0 -> T4e1 -> T4e2a -> T4e2b0 -> T4e2b1 -> T4e2b2a -> T4e2b2b0 -> T4e2b2b1a -> T4e2b2b1b`; then
`T4b0/T4b1/T4c0/T4c1/T4d0/T4d2/T4e2b2b1b ->
T5a0 -> T5a0b -> T5a1a -> T5a1b0 -> T5a1b1a -> T5a1b1b -> T5a1b1c -> T5a1b1d -> T5a2a`;
`T5a2a -> T5a2b0 -> T5a2b1 -> T5a2b1a -> T5a2b2a -> T5a2b2b0 -> T5a2b2b0a -> T5a2b2b0a1 -> T5a2b2b0a2 -> T5a2b2b0a3 -> T5a2b2b0a4 -> T5a2b2b0a5 -> T5a2b2b0a6 -> T5a2b2b0a7 -> T5a2b2b0a8 -> T5a2b2b1a -> T5a2b2b1b -> T5a2b2b1c -> T5a2b2b1d0 -> T5a2b2b1d1 -> T5a2b2b1d2 -> T5a2b2b1d3 -> T5a2b2b1e0 -> T5a2b2b1e1 -> T5a2b2b1e2 -> T5a2b2b1`;
`T5a1b1e + T5a2b2b1 -> T5a3a -> T5a3b -> T5a3c -> T5a3d -> T5a3e -> T5a3f -> T5a3g -> T5a3h -> T5a3i -> T5a3j -> T5a3`.
The current continuation is `T5b5a -> T5b5b -> T5b5c -> T5b6/T5b7/T5b8 ->
T5b9a/T5b9b -> T5b9c -> T5b10 -> T5c2`, with T8c providing bounded demand
I/O and T8d integrating the production GPU cache path. T5b11/T5b12 then close
long-context prefill correctness/measurement; T9/T10 close native-MTP decode
and final qualification. Existing T6 and T7 evidence is reused, not redone by
default. Final performance acceptance is not a dependency of its own runtime
adapter or measurement harness.
T3b feeds T5a0/T5a0b/T5a1a/T5a1b0/T5a1b1a/T5a1b1b/T5a1b1c/T5a1b1d/T5a1b1e/T5c1/T5c2 and T6c; T2c is required by T5c1/T5c2. T5c1 is an independent CPU-only parsing slice. T3a/T3b/T3c0 and T2c0/T2c1
are already complete.
Only independent CPU work may overlap a model run; all model instances are
serialized. T5a2 is split so the typed layer/state contract, checked execution
order, checkpoint weight metadata, and bounded resident-tensor binding can be
developed without loading the complete fixed-weight arena. T5a2b2a adds
budget-capped selected tensor loading; T5a2b2b0 validates one real EXL3
projection from that owner against an independent CPU result; T5a2b2b0a
validates one real FP16-weight/BF16-activation GDN gate projection against an
independent CPU result; T5a2b2b1 uses the selected loader to validate
checkpoint-backed connected component traces for a representative GDN layer,
a QSA layer, and the configured PLE layer. These test traces are not the
production executor; T5a3 assembles and runs the layer path. T5a2b2b0a1 adds
checked byte-offset addressing for
the dense gate weights in shared resident arenas; its real fixture places both
gate matrices in one arena and validates the second matrix at a nonzero offset.
T5a2b2b0a2 adds offset-based reads for the GDN convolution taps, recurrent
decay weights, and learned norm gamma in shared arenas, proving each against
the pinned checkpoint.
T5a2b2b0a3 adds on-device BF16/FP16 activation conversion at the existing
EXL3 GEMV boundary. The pinned EXL3 decode kernels consume FP16 activations,
whereas Qwen's text activations use BF16 (persistent recurrent state is FP32); the conversion
must be exercised before composing a full GDN branch.
T5a2b2b0a4 adds sign-vector byte offsets to the EXL3 encode path and validates
an arena-resident QKV module end-to-end across the BF16/FP16 activation bridge.
T5a2b2b0a5 adds checked byte offsets for the four learned hyper-connection
weights and validates a real layer-0 HC read from one selected arena; this is
needed before the complete layer can bind its normalization, low-rank and block
injection tensors without copying them into per-weight buffers.
The final layer composition also needs arena-backed BF16 weighted RMSNorm and
router projection. T5a2b2b0a6 and T5a2b2b0a7 add those offset-aware paths and
real checkpoint parity checks before the layer runner combines them.
T5a2b2b0a8 composes a complete real GDN branch from resident checkpoint
projections through causal convolution, recurrent update, norm/gate, and output
projection. It separates GDN branch issues from hyper-connection and MoE
residual ordering in T5a2b2b1.

T5a2b2b1a isolates the missing learned QSA indexer input path with real
layer-3 `index_qk_proj` and q-layernorm tensors before the complete-layer
composition. It preserves projected raw K for the side cache; `k_layernorm`
belongs after four-token mean pooling. This is required because the existing
QSA Metal primitives begin at already projected queries and pooled keys; they
do not establish the checkpoint projection, normalization, positional rotation,
or their dtype boundaries. T5a2b2b1 remains the acceptance task for
checkpoint-backed component traces: exercise both a GDN layer and a QSA layer,
feed each attention result through its MLP HC/MoE path, connect configured
layer-1 PLE output to its attention HC read, and validate residual ordering
plus state reset/continuation. Cross-encoder host readback in those tests is
diagnostic only; T5a3 must provide the production GPU-resident executor without
that test seam.
T5a3d first freezes the full target's 48-layer execution schedule and verifies
that every planned fixed tensor has indexed checkpoint metadata, including the
global final hyper-connection mixer and `lm_head`. T5a3 later validates the
complete resident owner against this schedule. The pinned checkpoint has no
separate final `model.language_model.norm.weight`; do not invent one. The task
is metadata-only and must not allocate model weights or touch the GPU. T5a3
consumes that validated schedule for serial one-token execution, so an
incomplete binding fails before any partial layer state is updated.
T5a3e exercises that positive binding path with the complete fixed target
weights and 8k state slab under the live 18 GiB process guard. T5a3f validates
bounded token-row staging into caller-owned activation storage. T5a3g repeats
the full-owner proof with the 16k state capacity; T5a3h adds capped reads for
the routed expert IDs of one layer without loading the full expert bank. T5a3
builds the actual one-token executor on the validated target, using these
source reads as the correctness fallback before T8 cache integration. T5a3i
exposes guard-bracketed schedule binding on the target owner so inference
cannot start on a stale/partial binding or after its process guard has tripped.
T5a3j adds offset-aware GDN convolution and recurrent state access so the
one-token executor can read/write each layer's named regions directly in the
single request-state slab without per-layer copies.

After the state owner is ready, T5a3k introduces a caller-owned, fixed-size
single-token activation workspace. Its checked layout is derived from the
pinned inventory/configuration and names typed regions for stream state,
branch projections, routing, selected-expert intermediates, and final logits.
Because current operators consume whole `Buffer`s and most do not accept
activation offsets, the workspace owns one fixed Metal buffer per named region
instead of adding offset plumbing to every kernel. All buffers are allocated
and registered once for a request; none are allocated per operation. Their
total planned size is reserved in the same peak ledger and does not grow with
context length. T5a3l then wires
one real GDN layer through attention HC, checkpoint GDN, and attention residual
write into this workspace and the named state slab, with one encoder submission
and no host activation readback. Later subtasks extend the same interface to
MoE, PLE/QSA, the embedding/readout, and the complete serial loop. These are
correctness milestones; none implies throughput acceptance.

The first executor composition adds dedicated GDN QKV/Z FP16 and BF16 rows,
gate rows, convolution/core/norm/output activations, plus the EXL3 transformed
and raw GEMV workspaces. EXL3 scratch is sized from the largest relevant input
and output dimensions; the same scratch buffers are reused sequentially among
the three GDN projections in one encoded token.

T5a3m turns the bounded source reader into an explicit one-layer physical slot
bank for routed K2 gate/up/down projections. It validates logical expert IDs
and projection record extents before allocating, packs each projection in
caller-specified slot order, publishes the immutable GPU lookup table, and
registers the bank for residency. Cache replacement and miss prefetch remain
T8 work.

T5a3n1 adds a fail-closed GPU route-map status latch before the production MoE
executor uses a partial expert cache. The map kernel writes each selected
logical ID's physical slot and ORs a sticky miss bit when any ID is absent;
the caller clears the one-word status before the complete token command buffer,
then reads it only after that buffer completes. A miss can therefore never be
accepted as the zero contribution emitted by the safe GEMV sentinel path.
T5a3n2 composes the all-hit routed gate/up/SwiGLU/down projections with the
resident shared expert, router, route weighting, MLP hyper-connection, and
residual write in the production layer executor. It keeps hidden activations on
the GPU and consumes T5a3m's immutable banks. A sticky miss rejects that token
before its sampled output or next state is published; replacement and
miss-prefetch remain T8 work. The fixed workspace grows by a down-projection
FP16 destination, separate shared/combined FP32 rows, and one aligned miss word;
the miss word is cleared once per target token, remains sticky across all 48
layer branches, and is checked after the single completed token command buffer.
On a miss the caller discards the request state, since earlier layer state may
already have been updated inside that buffer.

The remaining serial-target assembly is divided into three independently
verified layers of work. T5a3o packages the already-tested QSA projections,
indexer, compressed key history, selected-block attention, output projection,
and attention hyper-connection write into one production layer encoder. T5a3p
adds the disk-backed n-gram/P L E row gather, PLE projection/gating/convolution,
history update, and residual addition before attention. T5a3q then drives
embedding, all 48 configured layers in schedule order, final four-stream
hyper-connection mixing, and lm_head with explicit state advancement and
fail-closed cleanup. Source review found that this target task also needs
separate verification of the streamed embedding/global readout and the stream
buffer ping-pong used between PLE, attention, and MoE. T5a3q is therefore split
into q0 (embedding and readout), q1 (one guarded serial token using supplied
per-layer expert banks), and q2 (pinned full-target trace). Q1 keeps one route
miss word sticky across all layers and publishes token position/n-gram history
only after command completion and the live process guard. Each branch keeps
activations on the GPU and uses fixed single-token scratch; checkpoint component
comparisons precede any full-target trace. The baseline remains serial with
MTP disabled, and does not claim 35/40 tok/s until the later full acceptance
matrix.

T5a3q2 needs the routed expert IDs for every layer to build a bounded exact-hit
bank; the current route workspace reuses one `route.ids.u32` row, so after a
full token only the final layer's IDs remain. Add a diagnostic-only route trace
region sized `num_hidden_layers * num_experts_per_tok` and a GPU copy immediately
after each layer's top-k selection. The regular production path must encode no
trace copies. After the token command completes, read the trace from its shared
buffer. Build the exact expert set for the earliest layer whose upstream layers
were already cache hits, reload the immutable per-layer bank collection, and
replay from reset. Repeat until all layers hit. IDs after the first miss are
diagnostic only for that replay because upstream hidden state may be wrong.
This gives a bounded, causal route discovery path without CPU router inference
or loading every expert. Validate the route-trace copy against selected IDs in
an isolated one-layer MoE test before using it for the 48-layer cache trace.
After the first successful token, reset and replay once with route tracing off
to capture a preliminary exact-cache GPU-clock baseline; retain the broader
serial/head/MTP round-cost matrix in T7a. T5b0 adds a bounded serial prompt
fallback by feeding each token through the proven one-token path, in groups of
at most 512 tokens. It allocates no context-sized scratch and fails closed on a
cache miss. This is a correctness path, not the final fixed-chunk throughput
implementation; T5b must replace the per-token host scheduling with chunked
causal GDN/QSA/PLE kernels while keeping the same logits and persistent state.

T5b is decomposed into kernel-sized, independently checked steps. T5b1 first
adds multi-row GDN recurrent execution: one GPU thread owns each value column,
walks the bounded chunk in token order, and applies the exact serial recurrence
in place to its disjoint FP32 state columns. It emits each row's core output and
the final recurrent state without storing every intermediate full state. The
chunk limit is fixed at 512; sequence activations and scratch are allocated by
chunk geometry, never total prompt length. T5b1 compares Metal sequence output
and final state against repeated single-step dispatches at boundary lengths and
continuation state. Later T5b steps batch remaining projections, QSA, PLE and
target scheduling, then own full-context equivalence and memory acceptance;
T5b1 alone does not complete prefill or claim a speedup.

T5b2 adds bounded row batching for the dense GDN `a` and `b` projections. The
Metal kernel flattens `(token row, output tile)` into one-dimensional
threadgroups, avoiding a shared encoder API change, while preserving the
existing one-row reduction order and F16-weight/BF16-output boundary. Validation
compares every row with repeated single-row dispatches and checks source,
destination, and shared-weight offsets before dispatch.

T5b3 batches GDN's per-value-head RMS/gamma/sigmoid gate over row-major core
outputs and `z` rows. Each dispatched lane owns one output element and reads
the same token row for its local RMS reduction. The one-row API shares the
batch implementation; row count and all offset extents are checked against the
fixed 512-token maximum.

T5b4 bounds causal GDN convolution to the same 512-token chunk size. A longer
prompt must be split by the prefill scheduler, feeding each chunk's final
three-sample history into the next chunk. A 512+1 synthetic sequence checks
that this handoff matches the scalar reference; a single 513-row dispatch is
rejected before encoding.

### Remaining prefill gates and execution order

Complete T5b5f diagnosis, then resume T5b5a–T5b12 below. T5b5d/e component
repairs are complete; neither establishes connected execution correctness.
T5b1–T5b4 are primitives; current dirty integration has not passed their
connected correctness gates. T5b stays open until its correctness and throughput
requirements are demonstrated. Functional subtask completion allows CLI/cache
integration while the parent throughput goal remains open.

**Projection gate (T5b5a–T5b5c).** Inventory each production tensor's rate,
codebook, dtype, trellis/sign offsets and rounding boundaries. Dense Qwen K4
MUL1 projections have GEMM-eligible dimensions, but `encode_gemm` eligibility
does not imply serial exactness or a speedup. The standard MMA path has a
different accumulation/dequantization schedule from serial GEMV. T9a1 already
records real Qwen M=2/4 mismatches and regressions; the Gemma-only tolerance in
`spec/engine-performance/spec.md` cannot authorize Qwen arithmetic changes.

First characterize one real K4 projection at 128 distinct rows, then 512 and
tails if it is promising. Compare all finalized FP16 outputs to repeated serial
GEMV, and compare BF16 casts at the actual production boundary where applicable.
Use a late-K-only row and independent scalar EXL3 checks to expose missing
weight tiles. Record the selected pipeline and prove the active shader can
fail under mutation. If MMA differs, reject it before scheduler integration;
explore exact row batching/weight reuse that preserves the serial reduction.
The M=2 exact K4 reuse prototype was also slower (T9a2b); larger-row benefit is
an experiment, not an implication of that prototype.

The dirty branch now adds `encode_gemm_with_sign_offsets`, while Qwen serial
bindings use `encode_gemv_with_sign_offsets`. Interface presence does not
qualify its arithmetic or extents. Copying signs to offset-zero buffers can
characterize arithmetic only. A promoted path must
support actual selected-arena sign/trellis offsets and bounded activation
subregions, with canaries and extent checks. Add a backward-compatible offset
interface for viable candidates, preserving existing Gemma callers.

**Connected chunks (T5b6–T5b10).** For a chunk C<=512, keep its four-stream
activations resident and visit the target's 48 layers in order. Within each
layer, batch token-local HC/projection work, perform causal GDN recurrence or
QSA selection/attention in the required order, run configured PLE, route native
top-10 experts, complete shared/routed MoE, and scatter/combine in original
token/rank order. Reuse one layer's bounded union/read workspace. Extend the
M=2..4 router seam deliberately for C rather than assuming its current bound
already supports prefill. Long-context KV/index history is admitted persistent
state; temporary projections, gathers and activations depend on C only.

QSA key pooling, block availability and incomplete tails must be evaluated at
each query's causal position; later rows in a chunk cannot expose future keys.
PLE hashes/histories must match token-by-token semantics through EOS and chunk
boundaries. Preserve GDN FP32 state and serial arithmetic, not merely similar
terminal logits. Group routed rows by actual selected expert if beneficial,
then restore their exact original reduction order; predictions never select
the executed expert. A per-layer union may approach all 512 experts, so its
capacity/overflow path must be explicit and remain bounded. Never load all
layers' complete expert banks.

Build the native-MTP prompt state from the authoritative target taps and token
positions. Distinguish state-producing transforms from vocabulary-logit
projections: only omit redundant per-row heads if no later state consumes them
and terminal target/MTP logits remain exact. Do not skip MTP work to pass R9a.
No partial chunk, failed read or cancelled request may leave reusable divergent
target/MTP prefixes; the safe initial error path aborts/resets the request.

**Traffic and timing gate (T5b12).** Derive per-phase measurements and an
optimistic bound before expensive qualification. For actual expert record size
E=1,248,012 bytes, count missed distinct `(chunk,layer,expert)` records at their
real cache lifetimes, sum E plus padding/validation/read amplification, then add
n-gram and other source reads. Do not identify a 42% resident fraction with a
42% hit rate. Report application cache hits, OS file-cache effects, bytes read,
bytes uploaded, I/O time, GPU time and complete wall time separately.

One all-miss/full-union 512-row chunk could read
48*512*E = 30,671,142,912 expert bytes; 8,192 tokens contain 16 such chunks
(490,738,286,592 bytes), before n-grams or padding. This is a deliberately
extreme accounting example, not an observed route distribution. It demonstrates
why pricing one chunk and dividing by the whole prompt is invalid. Use measured
misses and useful I/O bandwidth. For independent engines an optimistic lower
bound is `max(GPU_time, required_IO_bytes/effective_IO_bandwidth)`; dependency
stalls, CPU/hash/upload time and imperfect overlap can only add cost. Reject
bound calculations that mix GPU-only bandwidth with disk delivery or assume
free page-cache residency.

At the floor, total prefill must finish within 16.384/32.768 s for 8k/16k;
512-token chunks average <=1.024 s including target and initial MTP. Measure
whole-request elapsed time; summing overlapping stages or extrapolating the
~159 ms target-row diagnostic is not prefill measurement. For decode record
`sum(committed_tokens)/sum(complete_round_wall_time)`, with real MTP yield and
all fallback/correction work. Four accepted drafts plus a bonus give at most
five tokens: <=142.857 ms/round for 35 tok/s, <=125 ms for 40, including draft
and verify. This is a conditional best-case budget, not measured acceptance or
a proof of impossibility from the current one-row implementation.

**State and resource gate (T5b11/T10).** Validate 1/511/512/513 and QSA/PLE
block boundaries, nonzero continuation, full state/logits at 1k/2k/8k/16k, then
sampled/greedy runtime. Reserve 16,896 or more total positions for the 16k+512
case; the older 16k-capacity few-token tests do not satisfy it. Pre-admit every
chunk activation, route table, cache union, I/O buffer and target/MTP overlap
before allocation. Attach the existing continuous guard to the model PID and
owned helpers; combine supported OS lifetime footprint evidence with the
allocation ledger. Distinguish sampled maxima from actual peak evidence.
Host memory readings do not gate force-load, and the process guard stays active.

Define cold/warm state as in `spec.md`, including request reset and no prompt
cache reuse. Keep no-swap/residency observations separate from the guard total:
the latter excludes unrelated processes. Suspected external interference makes
a benchmark inconclusive and requires recording/repeating it; it must not be
silently subtracted from model usage or used to bypass the guard. Reuse valid
qualification runs across task reports only when source/binary/fixture hashes
and all acceptance conditions match.

All per-layer expert buffers share one Metal `ResidencySet` owned by an
`Qwen38ExpertBankCollection`. Per-bank residency registrations exceed the
command queue's 32-set limit on the 48-layer target (observed as an assertion
abort while uploading the layer banks). The collection retains every immutable
bank and its single registration for the complete token command. Single-layer
tests may continue to use an individually registered `Qwen38ExpertSlotBanks`.
T5a2b2b1b then proves the text-mode position path around those tensors: q is
query-normalized and partially rotated; raw token K is pooled in groups of four,
then the pooled key is normalized with `k_layernorm` and rotated at the first
token's position. This ordering follows the Qwen implementation; normalizing raw
K per token would change selection semantics.
T5a2b2b1c composes the checkpoint-backed GDN branch between the layer's
attention HC read and residual write, so stream mixing and GDN state/output are
validated in one GPU transaction before the MLP HC/MoE half is added.
T5a2b2b1d is decomposed into three independently checked steps: T5a2b2b1d0
projects real Q/K/V and index Q/K from a real HC mixed activation, splits the
checkpoint's per-head query/gate channels, and applies learned norms/text RoPE;
T5a2b2b1d1 checks caller-owned index/KV state,
pooling, causal block selection and selected online-softmax attention against
an independent scalar oracle; T5a2b2b1d2 applies the query gate to the attention
output, then composes the branch and output projection. The selection fixture
uses one actual checkpoint query against a
bounded deterministic prefix, avoiding full-context projection/materialization
while validating the actual checkpoint interfaces. No checkpoint projection
may be reused as its own oracle. T5a2b2b1 then combines this branch with the GDN
trace, PLE, MLP HC and MoE residual order.
T5a2b2b1d3 closes the attention half by projecting layer-3 HC block-injection
weights, writing the gated `o_proj` result into the original four-stream
residual, and checking the exact residual against the scalar HC write oracle.
T5a2b2b1e0 then composes the layer-0 MLP HC read, actual top-10 routed and
shared MoE branch, and MLP HC residual write in one selected-checkpoint trace.
It reuses the proven router/slot/EXL3 branches but starts from four explicit
streams and checks the final stream residual against the independent HC and MoE
references. This establishes the MLP half's dtype and ordering boundaries
before T5a2b2b1 combines it with a representative attention branch and PLE.
T5a2b2b1e1 runs one configured layer-1 PLE row end to end: token n-gram hash,
bounded disk gather, GPU row dequantization, checkpoint PLE projections and
norms, gated values, zero-initialized nine-position convolution history, and
PLE branch output. The test compares each numerical boundary to independent
row codec and mixed-precision scalar references. T5a2b2b1e2 adds the PLE
branch to an FP32 diagnostic stream. Upstream's configured model activation is
BF16 and its decoder residual returns in the input dtype, so T5a2b2b1e3 adds
the required BF16 branch/stream rounding boundary before the layer-1 attention
read; only that boundary is suitable for production layer composition.
The added dense projection step is required because
`linear_attn.in_proj_a` and `in_proj_b` are ordinary FP16 matrices rather than
EXL3 modules, while the pinned text configuration uses BF16 activations. T5a3, which
loads the full target, remains gated on both the full-arena `phys_footprint`
proof (T5a1b1e) and T5a2b2b1. This
sequencing change does not reduce full-model memory, correctness, MTP, or speed
requirements.

Model-run admission is not gated by host available-memory readings or `gpuq`.
Invoke tests and benchmarks directly; the engine-owned GPU lock still serializes
model processes, and the live model-process memory guard still rejects work
above the configured 18 GiB cap. “Force-load” means no preflight based on OS
available memory, not bypassing the process guard or its fail-closed behavior.

T5a2b2b1e3 adds the BF16 PLE residual boundary from FP32 internal branch
accumulation into the BF16 activation stream, matching the upstream Qwen4-Exp
decoder dtype. It checks ties-to-even branch conversion, BF16 addition, shape
validation, and a real layer-1 stream fixture. T5a2b2b1 depends on e3, not the
FP32-only diagnostic in e2.

T5a2b2b1f composes the already-proven layer-0 attention and MLP branches into
one checkpoint-backed layer trace. It uses a single four-stream state through
attention HC read, GDN, attention residual write, MLP HC read, real routed and
shared MoE, and final MLP residual write. Each intermediate is checked against
the existing independent CPU references; one dispatched-stage mutation must
break the final stream output. This closes cross-branch wiring before serial
decode, without claiming PLE/QSA or model-level execution.

T5a2b2b1g applies the same cross-branch trace to layer 3's QSA path: the actual
checkpoint sparse attention residual feeds layer 3's own MLP HC/MoE weights.
The sparse attention test independently checks projection, selection, output
projection, and HC residual, while the connected trace checks the final layer
residual against the composed CPU oracle. Its seam remains a test-only BF16
readback/reupload, not the production executor.

T5a2b2b1h connects the real layer-1 PLE BF16 residual to that layer's selected
attention HC weights and read kernels. This verifies the configured PLE result
is consumable by the next operation with the native activation dtype and
checkpoint tensor bindings. GDN branch execution is independently checkpoint
validated at layer 0; the serial executor will later remove test-only host
readbacks.
Implement one checklist task at a time, verify, update notes/status immediately
and commit. Use explicit file ownership if later authorized agents work in
parallel.

The first decisive evidence is serial correctness plus a real M4 native-MTP
round cost/yield inventory. T7a instruments the existing ignored
`guarded_resident_target_owns_fixed_weights_and_request_state` test in
`crates/engine/tests/qwen38_resident_load.rs`, which already owns the pinned
resident loader, 8k/16k state, routed expert banks, actual MTP rows, and target
verify chain. It records stage durations around command-buffer waits and host
route/read/upload work. Reuse this force-load harness instead of maintaining a
second model-loader diagnostic example. Replay with recorded real routes/state
can isolate the all-hit compute cost without loading 28.6 GiB of experts; it is
diagnostic and must not be reported as live generation throughput.

For committed yield A and complete round wall time T_ms:

`tokens/s = 1000 * A / T_ms`.

At A=2.3, 35 tokens/s requires <=65.714 ms and 40 requires <=57.5 ms. The earlier
example of 50 ms non-I/O work, three evaluated positions and 3 GB/s SSD gave
about 29/37/41 tokens/s at 95/98/99% hits with unhidden reads added. Those are
illustrative inputs, not M4 measurements or acceptance predictions. Prefetch can
hide service time; excess prefetch or rejected rows can increase it. Attribute
the critical path without adding overlapping GPU and I/O times twice.

If a measured mechanism fails, retain its evidence, restore the qualified path,
revise the design/tasks and try another exact mechanism within this scope. Do
not mark the feature complete on a negative feasibility result. Broader changes
need a spec amendment and user agreement if they change the confirmed contract.
A no-n-gram run, if technically supported, is an explicitly non-acceptance
diagnostic only: skipping the table or PLE changes model behavior, so it cannot
stand in for the pinned checkpoint or its speed requirement.

### T9a staged projection qualification

T7c2 establishes that the serial target row is GPU-bound: changing its command
buffer cap cuts rolling buffers from 63 to 7 but leaves the row near 158 ms.
Therefore T9a is split into independent steps before any verify-path wiring:

1. **T9a1:** use the pinned checkpoint to compare repeated serial K2/MUL1 and
   K4/MUL1 projection calls with the current multi-query API's generic fallback
   for 2- and 4-row inputs. Record per-row bitwise parity and CPU-reference
   error, dispatches, and elapsed time to determine whether the generic path is
   an exact candidate or only a performance/correctness baseline.
2. **T9a2a:** first test whether the existing dynamic K2 slot kernel can execute
   all per-row/per-route slots in one encode for 2–4 rows. It already accepts a
   slot array and per-rank inputs; the candidate can flatten `(verify row,
   routed rank)` into that axis. Compare exact output rows with repeated serial
   dynamic calls before changing Metal code.
3. **T9a2c:** repeat the K2 row-batch A/B with alternating physical slots from
   two different real checkpoint experts. This checks that the T9a2a result is
   not an artifact of every logical route reading the same resident module.
4. **T9a2b:** add an isolated named K4/MUL1 multi-input-row probe for the shared
   expert. Start at M=2, reusing each decoded K4 weight for both rows while
   preserving each row's serial FMA nesting, XOR butterfly and simdgroup
   reduction order. Reuse the existing row input-transform and output-finalize
   kernels; keep the normal decode dispatcher serial. Require finalized FP16
   bitwise parity, independent CPU EXL3/MUL1 checks (including late-K-only
   inputs), mutation evidence, dispatch counts and interleaved timing on the
   actual shared gate/down tensors. Expand to M=4 only if M=2 is exact and faster
   beyond spread. If exact speed does not improve, drop the candidate and keep
   the serial path.
5. **T9a3:** integrate only projection work whose rows are independent within
   the causal verify schedule. Compare complete rounds and state/logit digests
   at 8k and 16k; preserve serial fallback for stateful or unsupported shapes.

Before full T9a3 integration, T9a3a qualifies a bounded multi-row routing seam:
row-batched router projection, stable top-k, and checked expert-to-slot mapping
for M=2/4, each compared with repeated one-row operations. Its output is the
row×rank slot array consumed by T9a2a's flattened K2 path. This seam does not
itself run the complete MoE branch or make a throughput claim.

T9a3 is a layer-major verifier change, not a call-site substitution in the
current single-token executor. Each target row currently passes through every
layer and commits GDN, QSA, PLE, and HC state before the next token starts.
Batching MoE projections requires collecting MLP inputs per layer while
preserving those causal state transitions, route misses, and accepted-prefix
commit/rollback semantics. First prove a heterogeneous-row MoE branch seam;
that seam alone is not an end-to-end verify implementation.

The projection microbenchmark is not an end-to-end speed claim. End-to-end
retention requires exact acceptance-state behavior and an improvement larger
than interleaved spread. A 2–4x microkernel gain applies only to the portion of
the row using that projection and cannot by itself imply a 35 tok/s result.

### T9e exact Qwen K2/K4 MUL1 multi-query projection

The pinned Qwen snapshot uses MUL1 for every EXL3 module; its QSA projection
rates include both integer K2 and K4. Current QSA prefill serializes each row's five
weight projections even though their weights and activation rows are independent;
only KV/index writes and sparse attention need causal row order. The existing
multi-query GEMV API does not apply because its compiled fast path is K3/MCG.
T9e evaluates separate K2/K4 MUL1 MRHS paths, preserving each row's decoded
weights, FMA order, SIMD butterfly, and simdgroup accumulation order. The
single-token decode dispatcher remains unchanged.

1. T9e0: implement the bounded K2/K4 MUL1 MRHS kernel/API and compare finalized
   FP16 results against the existing serial GPU entrypoint at 2, 4, 8, and 16
   rows, including pinned QSA weights/signs and late-K-only inputs. Mutate the
   active MRHS path and require a diagnostic parity failure.
2. T9e1: only if T9e0 is bitwise exact and faster beyond interleaved spread,
   stage QSA query/key/value/index projections for a whole admitted prefill
   chunk. Consume staged rows in the existing causal KV/index/attention
   sequence; batch output projection after attention rows are produced. Keep a
   serial fallback for single rows and ineligible shapes.
3. T9e2: compare full serial/chunked oracle logits, every persistent
   state-region digest, greedy IDs, prefill wall time, and OS footprint on
   identical pinned prompts. Retain the path only if end-to-end A/B/A/B improves
   beyond spread and stays within the 18 GiB cap; otherwise remove it and record
   the negative result.

This is a targeted experiment, not evidence that 500 prompt tok/s is attainable.
That floor remains an end-to-end gate; a failed candidate requires another
measured exact optimization task rather than a completion waiver.

### T8d1b bounded serial target resume after route miss — rejected

Evidence: the 21-token ocean-tides probe saw successive serial retry misses at
`[1,10,22,28]`, `[0,1,26]`, `[0,2,23,46]`, `[0,1,5]` for four output tokens.
Every failed attempt restores the token-start mutable checkpoint and replays
all earlier layers. A valid later prefix is therefore repeated work.

Implementation sequence:

1. Reserve fixed activation storage of `layer_count × streams × hidden_size ×
   sizeof(FP16)` for the post-attention/pre-MoE streams at each layer. This is
   independent of context length.
2. On a trusted miss at layer L, preserve the saved activation and mutable
   attention/PLE state through L. Restore only mutable suffix regions after L
   from the existing token-start rollback slab; do not consume downstream
   routes from the failed attempt.
3. Resume at L's MoE branch, then run layers L+1 onward. On any uncertain route
   provenance, cancellation, read/GPU error, replacement race or retry-cap
   event, restore the complete checkpoint and use full replay.
4. Limit the first candidate to serial single-token retries after MTP verifier
   fallback. Keep MTP multi-row verify on replay until its row-wise state and
   route boundaries receive separate proof.

The exactness pilot passed the pinned two-token route-miss path, including
terminal logits and full target-state digest. The required full-request A/B
gate failed: resume measured `.408/.291/.305` tok/s (median `.305`) and full
replay `.306/.335/.321` tok/s (median `.321`); the ranges overlap. The CLI
therefore uses full checkpoint restore/replay, and this optimization is
rejected. Do not promote or extend the suffix-resume implementation unless a
new workload shows enough later-layer misses to justify another experiment.
Evidence: `evidence/t8d1b-route-resume-ab-{a1,b1,a2,b2,a3,b3}.log` and
`evidence/t8d1b-prefix-resume-integration.log`.

### T9i exact multi-row GDN projections

The chunked GDN path preserves decode arithmetic but currently issues separate
single-row EXL3 GEMV calls for QKV, Z, and output projections. Those rows are
independent even though the recurrent scan between QKV/Z and output is causal.
Reuse the existing K2/K4 MUL1 MRHS kernels only around those independent
projections: batch QKV and Z before the recurrent sequence, retain the existing
causal convolution/recurrent/norm order, then batch output projection after all
rows' normalized recurrent outputs are available. Keep serial behavior for one
row and unsupported metadata. Do not replace the recurrent scan with a GEMM or
parallel recurrence.

1. T9i0: extend pinned-weight tests to compare finalized FP16 QKV, Z, and output
   projections bitwise against the existing serial GPU path for 2/4/8/16 rows,
   both K2 and K4 where the checkpoint provides them, nonzero arena offsets,
   partial tails, and late-K-only inputs. A mutation of the active MRHS path
   must fail with projection/row/element diagnostics.
2. T9i1: integrate only after T9i0 passes. Use bounded existing MRHS scratch,
   handle row counts above 16 with safe blocks (including a 17-row tail), and
   preserve the serial fallback for one row or unsupported geometry. Compare
   chunked target logits and every persistent state-region digest against the
   frozen serial oracle; confirm the MRHS dispatches actually execute.
3. T9i2: interleave complete prefill A/B/A/B measurements on the frozen long
   prompt and a longer 8k fixture, measuring complete prefill time, peak OS
   footprint, and swaps. Retain only if throughput improves beyond observed
   spread, parity remains exact, and peak stays within 18 GiB. This local
   candidate does not waive the 8k/16k 500 tok/s acceptance matrix.

Expected impact is reduced redundant weight traffic and fewer small GPU
dispatches in 36 GDN layers per chunk. This is a hypothesis; exact local parity
does not establish a full-request speedup, and a negative A/B result removes
the integration while leaving R9a open.

Outcome (2026-10-25): the pinned layer-0 QKV projection failed the required
bitwise MRHS-versus-serial test at M=16, row 12, output 4380 (`0xb3e6` versus
`0xb3e7`); splitting the same request into two M=8 blocks still failed.
Therefore T9i stopped before integration/performance timing. A model-backed
19-token prompt happened to match full terminal/state fingerprints, but this
single activation trace does not override the direct counterexample or prove
no quality loss. Reopen only after the kernel path passes arbitrary pinned
activation rows exactly.

### T9f exact shared-expert K2/K4 MUL1 multi-query projection

The 950-token probe measured roughly 105–108 s in batched MoE phases and
roughly 29–30 s in attention phases. Shared-expert MRHS was tested because its
weights are identical across rows. Isolated projections were faster, but the
integrated path did not improve whole-request throughput beyond spread and was
removed. Treat that result as a negative candidate; it does not close the
500 pp/s objective.

1. T9f0: benchmark an exact K2/K4 MUL1 MRHS projection against the production
   serial GPU dispatcher for the pinned shared-expert gate/up/down shapes at
   2/4/8/16 rows. Include late-K-only inputs, exact finalized FP16 comparison,
   active-dispatch confirmation, interleaved timing, and a mutation that fails
   the comparison. Continue only if the relevant large-row projection wins
   beyond measured spread.
2. T9f1: batch shared gate/up projections, exact SiLU-multiply over rows, then
   shared down projections. Keep routed expert dispatch and its slot mapping
   unchanged; preserve per-row shared gate and residual combine semantics.
   Retain the serial fallback for M=1 or unsupported checkpoint metadata.
3. T9f2: compare complete chunked/serial logits and every state-region digest,
   then interleave the frozen 950-token probe and 8k prompt with MRHS enabled
   and disabled. Keep only a benefit beyond spread and below the 18 GiB peak.

The activation scratch remains fixed by admitted row capacity, independent of
prompt/context length. The target router path and all expert-slot miss guards
remain unchanged.

### T9g request-local MTP fallback after verification route misses

A deterministic 20-token probe measured 1.146 tok/s with MTP and 1.460 tok/s
in serial mode; both emitted the same token IDs. The MTP trace showed repeated
verifier `RouteMiss` retries. Test abandoning the speculative round after the
first successfully handled verifier miss, then use the existing serial target
path for the rest of that request. Keep MTP enabled for requests without this
miss. This is an exact fallback policy, not acceptance of a draft token.

1. T9g0: preserve the pre-change MTP/serial token IDs, route-miss counts,
   throughput, and memory as the baseline.
2. T9g1: latch speculative suppression per request only after cached-expert
   admission succeeds; break verification retries and use the existing serial
   fallback. Cover request reset, no draft emission, target route recovery,
   rollback, and errors.
3. T9g2: compare token IDs and request throughput against `--no-mtp` for
   repeated-miss and no-miss prompts. Retain only if repeated-miss throughput
   recovers to within device spread of serial mode (and materially improves
   over retrying MTP), with exact output/state parity and no memory or
   failure-path regression. A no-miss prompt must preserve normal MTP behavior.

### T9h exact routed-down conversion/combine fusion

The batched MoE path writes routed down projections as FP16, dispatches a
separate kernel to convert each selected value to FP32, then immediately reads
that FP32 buffer in `qwen38_moe_combine_batched`. The conversion is exact
half-to-float widening. A candidate combine kernel can read the routed FP16
buffer directly, cast each value to FP32, and preserve the existing rank-order
multiply/add sequence. This removes one dispatch and one temporary write/read
per MoE layer without changing projection arithmetic or shared-expert logic.

1. T9h0: add an FP16-routed-input combine entry point with the existing route
   weights, FP32 shared branch, shared gate logits, and output. Compare final
   FP32 combine output and BF16 branch streams bitwise with the current
   conversion+combine sequence at pinned checkpoint shapes and route IDs.
   Preserve the old API for other callers.
2. T9h1: integrate only into the batched MoE path after exact stage and full
   serial/chunked oracle tests pass. Confirm one fewer active dispatch and no
   new scratch allocation. Interleave full-request prefill and decode A/B; keep
   only if whole-request gain clears observed spread, with <=18 GiB footprint.

This candidate was implemented and rejected: exact output matched, but the
950-token whole-request A/B median was unchanged within spread. The fused
kernel and diagnostic switch were removed. The experiment does not close either
throughput floor.

### T9j exact routed-expert reuse across prefill rows

T5b9b captured real route unions on the pinned 33-token prompt: a 16-row
chunk had 7,680 `(row, rank)` uses but only 1,961 unique experts across 48
layers (3.92 uses per expert on average); a 15-row chunk had 7,200 uses and
3,433 unique experts, while the 2-row tail had 960 uses and 731 unique
experts. Across 144 layer/chunk observations, the mean unique count was 42.53
(range 11–119). These real traces justify testing reuse because the current
dynamic K2 path runs gate/up/down projection for every routed use, even when
multiple rows selected the same physical expert slot. They do not prove the
GPU time is dominated by duplicate projections.

1. **T9j0:** build an isolated dynamic-slot K2/MUL1 multi-row projection
   primitive. Its input rows are `(prefill row, top-k rank)` pairs sharing one
   physical expert slot. Compare every finalized FP16 output bitwise against
   the current per-use serial kernel for pinned routed expert payloads, M=2/4/8/16,
   variable group sizes, repeated and unique slots, late-K-only inputs, and
   invalid slots. Interleave per-layer projection timings and count dispatched
   projections. Any mismatch rejects integration; generic K4 or floating
   tolerance is not an acceptable substitute.
2. **T9j1:** only after T9j0 passes and improves the projected routed-work
   portion beyond spread, add bounded GPU route grouping and output scatter to
   `encode_compute_rows`. Group by validated physical slot; preserve each
   source route's weight, output address, and row/rank order at combine. Keep
   the existing path for M=1, unsupported group shapes, and any failed
   admission. Test all-hit, repeated, all-unique, capacity-boundary, missing
   slot, and partial-tail cases with full MoE output and persistent state
   parity. Scratch must scale with admitted rows × top-k, not context length.
3. **T9j2:** interleave complete chunk and full-prompt active/fallback A/B on
   the frozen 950-token and 8k/16k matrix, with state/logit parity, peak
   `phys_footprint <=18 GiB`, and no unexplained swap growth. Retain only if
   end-to-end improvement clears observed spread. Remove the implementation if
   grouping/scatter/dispatch costs erase the measured projection savings.

The 3.92x average route reuse is an upper bound on weight-read reuse, not a
predicted speedup: each unique expert still must project all associated rows,
and GPU grouping, uncoalesced row gathers, variable group tails, and output
scatter can erase savings. This candidate targets prefill throughput; it does
not by itself address single-row decode or prove either acceptance floor.

### T9k exact layer-level resumption for speculative verifier tokens

During speculative verification (`verify_step`), proposals or correction tokens
that route to unmapped expert slots trigger `Qwen38TargetTokenError::RouteMiss`.
The prior path performed a full mutable-state rollback to `initial_checkpoint`
(before `base_token`) and returned `RouteMiss` to `qwen.rs`. The outer caller
then re-invoked `verify_step` from Layer 0, repeating all preceding layers for
every layer miss and causing up to 122 restarts per token.

1. **Architecture:**
   - Decouple token execution in `verify_step` into an execution closure
     (`execute_token`) provided by `qwen.rs`.
   - Use `execute_token_from_moe_layer` with `route.resume.activation` to resume
     execution directly at `failing_layer` after `ensure_cached_experts` admits
     the missing expert into the slot bank.
   - Retain mutable state across cache misses so that `base_token`, accepted
     drafts, and correction tokens complete in a single resumed forward pass.
   - Restrict checkpoint rollbacks strictly to unrecoverable fatal errors and
     cancellations.
2. **Correctness & Parity:**
   - Verify that resumed activation states and terminal logits match the full
     serial reference bitwise across all 48 layers.
   - Maintain strict `phys_footprint <= 18.00 GiB` ceiling and 0 OS swap growth.

## Risks and fallbacks

| Risk | Required response / fallback |
|---|---|
| Too little MTP acceptance with the actual presence penalty | Verify head wiring/mixer/conditioning; price shallow depths; keep serial correctness fallback, keep speed objective open |
| All-hit compute already too slow | Optimize measured backbone/HC/GDN/small-row costs before cache-policy work; no assumed 2x MTP multiplier |
| Large-row MMA changes serial arithmetic | Run the real-weight arithmetic canary first; reject mismatches and pursue exact batching/reuse; no borrowed Gemma tolerance |
| Chunk unions saturate cache and multiply SSD reads | Count misses across every chunk/layer and measure useful bandwidth before assuming 500 tok/s; preserve exact demand loading |
| Cold experts dominate or predictions miss | Record effective hit/read/latency traces; compare bounded policies/prefetch; retain exact demand loading |
| Per-layer CPU handshakes dominate hits | GPU map path plus proved miss boundary/rollback; retain slower synchronous diagnostic path |
| Memory doubles through copies, graph retention or rollback | Inspect ownership/OS footprint, reduce overlap/cache size, use bounded replay; reject over-budget runs |
| Disk cannot hold derived sidecar | Keep verified original snapshot and source-range fallback; do not delete files without authorization |
| Upstream kernel only helps M5 | Reject it as an M4 result; use simdgroup/FMA techniques available on M4 and measure here |
| Numeric kernel change hides an incorrect target | Independent fixtures, real-path mutation controls, exact serial comparisons before timing |
| Existing dirty tree or another GPU process contaminates results | Isolated worktree/target, record hashes/status, rely on the engine lock, and invalidate affected evidence |

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 snapshot identity/acquisition | D2, T1a, T2a |
| R2 isolated architecture | T2a-T2c, T5c, T10d |
| R3 ordinary correct target | T1c1, T1c4, T1c, T2b, T4a-T4e2b2b1b, T5a0b, T5a1a-T5a3r, T5b (including T5b5d/e/f, T5b8a and T5b9a3) |
| R4 explicit budget | T2b, T5a0-T5a1b1e, T8b-T8c, T8d2, T10a-T10b |
| R5 exact streaming/failures | T4e0-T4e2b2b1b, T5b5e, T5b9a1/T5b9a3, T8a-T8e (including T8d1/T8d1b/T8d1c/T8d2), T10a |
| R6 exact native MTP | T1c2, T1c3, T1c4, T1c, T6a1-T6c (including T6a2b-T6a2c, T6a3a1-T6a3c, T6a3a2b0-T6a3a2b6, and T6b0), T9b-T9d, T9g0-T9g2, T10a |
| R7 sampler/penalties | T1b, T3a-T3b, T6c, T6c4, T10a-T10c |
| R8 measured exposed cost | T7a-T7c, T8d-T8e, T8d1b-T8d1c, T9a1-T9a4, T9b-T9d, T9e0-T9e2, T9f0-T9f2, T9g0-T9g2, T9h0-T9h1, T9i0-T9i2, T9j0-T9j2 |
| R9 >=35 / target40 | T1b, T7a-T7b, T8d1b-T8d1c, T9a4, T9d, T9g0-T9g2, T9h0-T9h1, T10c |
| R9a >=500 prompt tok/s | T5b1-T5b12 (including T5b5a-T5b5c and T5b9a-T5b9c), T8c-T8d, T9a4, T5c2, T9e0-T9e2, T9f0-T9f2, T9h0-T9h1, T9i0-T9i2, T9j0-T9j2, T10b, T10c |
| R10 peak/lifecycle proof | T5a0-T5b, T8b-T8d, T9b-T9c, T10a-T10b |
| R11 metrics/Gemma | T5c (including T5c2a), T7b, T10b-T10d |
| R12 honest handoff/mutations | D1-D2 and every future task; T1c1, T1c2, T1c3, T1c4, T1c, T10a-T10d |

## Reference evidence

Read the exact local revisions/paths in `implementation_notes.md` before ports.
Primary external references:

- [Pinned checkpoint](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/65c895314393431c09050b2e04e250836b3a6eb4).
- [Strata Metal Mac measurements](https://github.com/Niko1221/Strata/blob/main/docs/MAC.md)
  and [M4 Pro community report](https://github.com/Niko1221/Strata/pull/3012).
- [Sushi Qwen performance and negative experiments](https://github.com/beamivalice/sushi/blob/main/docs/qwen4-perf.md),
  [streaming](https://github.com/beamivalice/sushi/blob/main/docs/engine-expert-streaming.md),
  [native MTP](https://github.com/beamivalice/sushi/blob/main/docs/engine-mtp.md).
- [SpecPrefetch](https://arxiv.org/abs/2607.24787): transfer prediction with frozen
  execution routing; an idea to evaluate, not a Qwen38/M4 speed claim.
- [vLLM sampling semantics](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/):
  reference for generated-text presence semantics. The specification above is
  the frozen contract, not a dependency on a moving documentation page.
