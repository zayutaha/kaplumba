# Plan: Qwen backend, exact expert streaming, and native MTP on M4 Pro

Implementation is authorized against this plan. The initial delivery changed
documents only; the user has since authorized product work. The user is handling
the pinned checkpoint download. The expected destination was empty at the
2026-10-23 review, so tasks that need checkpoint bytes or GPU execution remain
blocked until a verified snapshot is found. The Qwen module currently contains
only config, tokenizer, scalar-reference and sampling primitives; it cannot yet
load or run this model. Independent CPU and fixture work can proceed.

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

New paths below are proposed, not existing files or implemented interfaces.

| Path | Current behavior | Intended future change |
|---|---|---|
| `crates/engine/src/config.rs` | Gemma dimensions/layer types; summary-rate gate | Preserve Gemma; separate Qwen parsing in `qwen38/config.rs` |
| `crates/engine/src/safetensors.rs` | Generic headers/index plus Gemma graph inspection | Reuse low-level readers; Qwen selection/validation in its backend |
| `crates/engine/src/qwen38/mod.rs`, `config.rs` | Present; isolated config parser | Keep architecture gate separate; add exact tensor descriptors and loading in `weights.rs` |
| `crates/engine/src/qwen38/tokenizer.rs` | Present; non-thinking renderer and generic tokenizer boundary | Verify template/token IDs and stream behavior against the pinned local snapshot |
| `crates/engine/src/qwen38/reference.rs`, `crates/engine/tests/qwen38_reference.rs` | Present; synthetic four-stream HC scalar oracle | Extend with checkpoint-backed EXL3 and component fixtures |
| `crates/engine/src/qwen38/hyper_connection.rs`, `gdn.rs`, `qsa.rs`, `ple.rs`, `moe.rs` | Absent | Qwen block encoders/state, independent fixtures, bounded scratch |
| `crates/engine/src/qwen38/model.rs`, `prefill.rs` | Absent | Ordinary serial target and chunked online prefill |
| `crates/engine/src/qwen38/expert_store.rs`, `expert_cache.rs`, `expert_io.rs` | Absent | Lossless record store, budgeted slots, bounded direct I/O |
| `crates/engine/src/qwen38/mtp.rs`, `sampling.rs`, `speculative.rs` | CPU sampling and explicit-distribution accept/correct reference present; no native MTP | Add native head, verify, state rollback and live target-distribution integration |
| `crates/engine/src/lib.rs` | Exports Gemma engine modules | Export new Qwen module without changing existing entry points |
| `crates/engine/src/sampler.rs` | Temperature/top-k/top-p; advanced min-p/repetition, no presence field | Reuse primitives from the isolated Qwen sampling module without changing Gemma defaults |
| `crates/kernels/src/linear.rs`, `linear.metal` | Integer MUL1 decode exists; specialized MRHS is K3/MCG | Qualify small-row MUL1 K2/K4 weight reuse separately |
| `crates/kernels/src/qwen_sampling.rs`, `qwen_sampling.metal` | Present; explicit Qwen-only presence-aware sampler kernels | Keep construction isolated to Qwen; integrate with target and MTP verify rows |
| `crates/kernels/src/qwen38.rs`, `qwen38.metal` | Absent | HC, GDN, QSA, routing/slot lookup, selected-expert reductions |
| `crates/kernels/src/lib.rs`, `encoder.rs` | Shared Metal device/encoder, bounded submissions | Expose Qwen kernels; narrow safe encoder additions only if measured |
| `crates/cli/src/args.rs`, `main.rs` | Gemma selection/generation; no presence CLI control | Explicit Qwen selection/profile/budget/MTP controls; preserve Gemma defaults |
| `crates/engine/src/metrics.rs`, `crates/cli/src/report.rs`, `main.rs` | Existing generation/CLI metrics | Add explicit Qwen fields without changing existing metric meanings |
| `crates/engine/tests/qwen38_*.rs`, `crates/engine/examples/qwen38_*.rs` | Absent | Focused correctness/memory/performance harnesses in Rust |
| `spec/qwen38-streamed-mtp/evidence/` | Not created by this draft | Immutable future manifests, fixtures, raw runs, mutations and conclusions |

The working tree is already dirty in CLI/engine/kernel/server files. The next
agent must freeze its baseline in its own worktree and use a separate target
directory; it must not absorb, revert, or stage those unrelated changes.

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
- Prefill uses a fixed chunk (start at 512; measure alternatives), one-layer
  bounded expert-union workspace, fixed I/O bounce/read slots and ping-pong
  activation buffers. No retained lazy graph or `[heads,L,L]` tensor/mask.
- One budget ledger owns reservations and peak overlaps. Per-layer floors must
  hold a token's selected experts or an equivalent bounded union path. Shrink
  the expert cache before admitting additional state; never exceed 18 GiB.

## Interfaces and on-disk layout

Suggested internal responsibilities (names may change with a recorded reason):

- `Qwen38Model::load`: immutable source identity + validated config + byte budget;
  returns a single-owner session with typed state and a residency ledger.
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
  finalized in the implementation task and documented with working commands.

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
no partial index is accepted. Check free disk first: the 62.8 GB source snapshot
plus another roughly 31 GB sidecar may not fit the disk after acquisition. A
source-range reader remains the correctness fallback when repacking cannot fit;
lack of sidecar disk is not permission to delete source/user files.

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
8. Measure weight reuse in small-row MUL1 K2/K4 kernels and HC mixing. Existing
   MRHS is K3/MCG only; changing a dispatcher without the kernels is not support.
   Keep each row's serial arithmetic if greedy/logit identity is required.
9. Adapt depth from complete round wall time per committed token, accounting
   for discarded expert work and low-acceptance prose. Record fallback use;
   serial fallback cannot masquerade as the requested successful MTP feature.

## Sequencing, dependencies and time budget

The completed independent tasks are T1c0, T2a, T2c0/T2c1, T3a/T3b/T3c0;
their commits and limits are recorded in `tasks.md`. The remaining checkpoint-
gated graph starts with D2, then T1a/T1b and T1c/T2b/T2c. Do not mistake the
existing scalar/tokenizer/sampler pieces for a runnable backend. The completed
synthetic sampling, config, renderer, and HC tasks required no snapshot; real
token IDs, tensor inventory, and checkpoint semantics do. The task-level graph
is authoritative. At a high level: `D2 -> T1a -> T1b`; `D2 -> T1c/T2b/T2c`;
`T1c/T2b -> T4a -> T4b/T4c/T4d/T4e -> T5a/T5b -> T5c -> T6 -> T7/T8/T9 -> T10`.
T3b feeds T5a/T5c and T6c; T2c is required by T5c. T3a/T3b/T3c0 and T2c0/T2c1
are already complete.
Only independent CPU work may overlap a model run; all model instances are
serialized. Implement one checklist task at a time, verify, update notes/status
immediately and commit. Use explicit file ownership if later authorized agents
work in parallel.

The first decisive evidence is serial correctness plus a real M4 native-MTP
round cost/yield inventory. Replay with recorded real routes/state can isolate
the all-hit compute cost without loading 28.6 GiB of experts; it is diagnostic
and must not be reported as live generation throughput.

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

## Risks and fallbacks

| Risk | Required response / fallback |
|---|---|
| Too little MTP acceptance with the actual presence penalty | Verify head wiring/mixer/conditioning; price shallow depths; keep serial correctness fallback, keep speed objective open |
| All-hit compute already too slow | Optimize measured backbone/HC/GDN/small-row costs before cache-policy work; no assumed 2x MTP multiplier |
| Cold experts dominate or predictions miss | Record effective hit/read/latency traces; compare bounded policies/prefetch; retain exact demand loading |
| Per-layer CPU handshakes dominate hits | GPU map path plus proved miss boundary/rollback; retain slower synchronous diagnostic path |
| Memory doubles through copies, graph retention or rollback | Inspect ownership/OS footprint, reduce overlap/cache size, use bounded replay; reject over-budget runs |
| Disk cannot hold derived sidecar | Keep verified original snapshot and source-range fallback; do not delete files without authorization |
| Upstream kernel only helps M5 | Reject it as an M4 result; use simdgroup/FMA techniques available on M4 and measure here |
| Numeric kernel change hides an incorrect target | Independent fixtures, real-path mutation controls, exact serial comparisons before timing |
| Existing dirty tree or another GPU process contaminates results | Isolated worktree/target, record hashes/status, use GPU queue and invalidate affected evidence |

## Requirement-to-task mapping

| Requirement | Tasks |
|---|---|
| R1 snapshot identity/acquisition | D2, T1a, T2a |
| R2 isolated architecture | T2a-T2c, T5c, T10d |
| R3 ordinary correct target | T1c, T2b, T4a-T4e, T5a-T5b |
| R4 explicit budget | T2b, T5a, T8b-T8c, T10a-T10b |
| R5 exact streaming/failures | T4e, T8a-T8e, T10a |
| R6 exact native MTP | T1c, T6a-T6c, T9b-T9d, T10a |
| R7 sampler/penalties | T1b, T3a-T3b, T6c, T10a-T10c |
| R8 measured exposed cost | T7a-T7b, T8d-T8e, T9a-T9d |
| R9 >=35 / target40 | T1b, T7a-T7b, T9d, T10c |
| R10 peak/lifecycle proof | T5a-T5b, T8b-T8d, T9b-T9c, T10a-T10b |
| R11 metrics/Gemma | T5c, T7b, T10b-T10d |
| R12 honest handoff/mutations | D1-D2 and every future task; T1c, T10a-T10d |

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
