# Qwen3.8 Flash Next: exact streamed EXL3 and native MTP

Status: implementation resumed at the user's latest request. The acceptance
goal is at least 35 decode tok/s (40 target), at least 500 prompt tok/s, no loss
against the pinned checkpoint, and whole-process peak footprint <=18 GiB.
Engine, kernel, and text-only CLI work remain the implementation scope;
server/UI work remains out of scope. Neither speed floor has passed acceptance.

Keep this complete spec folder, including handover, fixtures and evidence, in
the main project at `/Users/zayaantaha/coding/kaplumba/spec/`. Implementation
source is on `qwen38-implementation` in the project's `.worktrees/qwen38/`;
publishing these documents into the main checkout does not merge that code.
Do not create specs or worktrees under `/tmp`.

## Goal

Run the pinned Qwen3.8-Flash-Next EXL3 checkpoint on the existing 24 GiB,
20-GPU-core M4 Pro with at least 500 prompt tokens/s and at least 35 generated
tokens/s (targeting 40), on general prose and reasoning at both 8,192 and
16,384 input tokens, in greedy and normal sampled decoding. Use its native MTP
head with exact target verification, stream cold experts and n-gram rows from
SSD, and cap the complete process's measured peak footprint at 18 GiB, with
16 GiB preferred. Preserve the chosen checkpoint's computation and existing
Gemma behavior.

## Agreed scope and authorization

- The user confirmed: 35 tokens/s is mandatory and 40 is the target; both sampled
  and greedy must meet the floor; 18 GiB is a whole-process peak cap; 16 GiB is
  preferred; the first implementation is text-only CLI; Gemma must be preserved;
  failed experiments do not close the throughput objective. The user later set
  a mandatory 500 prompt tokens/s floor and asked that prefill optimization be
  the immediate focus. TTFT remains measured without a numeric floor.
- The user reviewed the proposed scope and replaced its thinking-mode settings
  with **Instruct / non-thinking mode** and exactly the parameters below. That
  correction supersedes the earlier proposed temperature=1/top_p=.95 profile.
- The initial instruction was: "just download the model + draft spec I'll get
  some other agent to impl it". The user subsequently authorized implementation
  in this agent session, requested a handover, and later resumed implementation
  with the explicit decode, prefill and quality floors above. These latest
  instructions supersede the historical pause.
- The user asked implementation to proceed while the model downloads. The earlier
  partial download was deleted at the user's request. The user-provided pinned
  snapshot has since been assembled and verified at the destination below; D2
  records its complete file/hash receipt. Tasks requiring its bytes may proceed.
- Qwen and its native MTP are an explicitly requested new workstream. Historical
  Gemma-specific bans on MTP in other specs do not prohibit this workstream and
  are not lifted for Gemma. All standing no-quality-loss, no-KV-quantization,
  Rust/raw-Metal, memory, and GPU-lock rules remain.

## Fixed checkpoint

| Item | Value |
|---|---|
| Repository | `turboderp/Qwen3.8-Flash-Next-exl3` |
| Branch | `2.05bpw_h4_ng4` |
| Immutable revision | `65c895314393431c09050b2e04e250836b3a6eb4` |
| Destination | `~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4` |
| Full upstream snapshot | 23 files, 62,815,131,785 bytes |
| Download receipt | `kaplumba-download-manifest.json` in the destination |

Download all upstream files, including five model shards, the separate n-gram
table, quantization metadata, tokenizer/chat template, and
`mtp_hyper_connection_mixer_patch.safetensors`. Keep them immutable. The manifest
must pin sizes and upstream hashes and distinguish partial files from verified
files. A directory containing `.part` files is not a completed download.

The model is `qwen4_exp` / `qwen4_exp_text`: hidden=2560, 48 layers, 36 Gated
DeltaNet layers interleaved with 12 Qwen Sparse Attention layers, four
hyper-connection streams, 512 experts/layer, top-10 routed plus one shared expert,
expert intermediate=640, and a one-layer native MTP head. The n-gram table is a
model embedding table, not prompt-lookup speculative decoding.

## Non-goals / restrictions

1. No change to target weights, quantization, selected experts, router scores,
   vocabulary, attention semantics, or sampling profile to manufacture speed.
   No expert pruning, cache-biased routing, substitution of cached experts,
   reduced top-k experts, approximate acceptance, or numerical near-tie waiver.
   "No quality loss" is relative to this chosen quantized checkpoint, not an
   assertion that 2.05 bpw equals the original BF16 model.
2. No KV quantization. Preserve FP32 recurrent state where the pinned model
   semantics require it. Do not adopt another engine's kv8/bf16-state recipe
   merely because its published speed or memory looks attractive.
3. Native MTP only. No DFlash, external draft model, EAGLE, prompt lookup,
   suffix-cache drafts, draft trees, or extra model download. Hardware-specific
   M5/NAX paths do not establish M4 support.
4. Rust and raw Metal only for new project code, tests, converters, and probes.
   Read upstream Python/Zig/C++ as references; do not add them as engine/runtime
   dependencies. Download helpers outside the repository are acquisition tools.
5. No multi-user scheduling, request batching, server/UI work, vision execution,
   training, context beyond the required range, or unrelated Gemma refactoring.
6. No materialized attention score matrix or context-sized additive mask. Keep
   prefill activation/I/O scratch explicitly owned and fixed by chunk size,
   independent of total context. Persistent KV/index history may grow linearly
   with context within the admitted budget. No retained allocation pool.
7. No complete expert-bank load, expanded-weight copy, reliance on OS swap, or
   uncounted page-cache residency. Account for source mappings, copies, padding,
   MTP, rollback buffers, tokenizer/metadata, KV, and peak prefill scratch.
   Admission must fail closed when the model state or scratch reservation is
   absent/zero; placeholder zeroes are not evidence that those categories fit.
8. No assumption that hot-weight fraction equals hit rate, a predicted expert is
   correct, or several accepted tokens/forward imply an equivalent speedup.
   A reference benchmark or replay ceiling never passes live acceptance.
9. Force-load regardless of host available-memory readings. Run model commands
   directly, without `gpuq try` / `gpuq run` or a prerequisite status check,
   as required by the current AGENTS.md. The engine alone owns the GPU lock
   and serializes model processes;
   exit 75 means busy, so defer the run rather than launch another instance.
   Keep a separate worktree and `CARGO_TARGET_DIR`. Admission and the live
   model-process guard must still fail closed at the specified process budget;
   force-loading does not waive the 18 GiB cap or permit OS/wired-limit changes.
10. Download completion and documentation completion do not mark this feature
    complete. A failed mechanism is recorded and replaced within scope; it does
    not waive 500 prompt tokens/s, 35 generated tokens/s, or 18 GiB.

## Required generation profile

Render the pinned Qwen chat template with `enable_thinking=false`. Do not insert
or generate a hidden thinking phase as an uncounted shortcut. Preserve the
template's normal special tokens, generation prefix, and stopping semantics.

| Parameter | Sampled acceptance | Greedy acceptance |
|---|---:|---:|
| temperature | 0.7 | 0 (argmax) |
| top_p | 0.80 | recorded; no stochastic filtering of argmax |
| top_k | 20 | recorded; no stochastic filtering of argmax |
| min_p | 0.0 | 0.0 |
| presence_penalty | 1.5 | 1.5 |
| repetition_penalty | 1.0 | 1.0 |
| frequency_penalty | 0.0 | 0.0 |

Define presence penalty as subtracting 1.5 once from each token's logit when that
token has appeared in the current reply's generated prefix, before temperature
and top-k/top-p filtering. Prompt tokens alone do not establish presence. For a
verification row, the prefix includes its preceding proposed tokens; rejection
rolls back membership for the uncommitted suffix. MTP must remain enabled and
correct with the nonzero presence penalty. Silently ignoring the penalty or
disabling MTP to obtain a passing score is not acceptance.

## Requirements

1. **R1 — Reproducible acquisition.** Acquire the complete immutable snapshot,
   verify every size and upstream LFS SHA-256 or Git blob identity, retain a
   machine-readable completion receipt, and keep weights outside the repository.
2. **R2 — Isolated architecture support.** Parse and validate Qwen config/tensor
   metadata and add text-only CLI dispatch without weakening Gemma's validators,
   changing Gemma defaults, or treating Qwen as a renamed Gemma graph.
3. **R3 — Correct ordinary Qwen execution.** Establish the quantized target's
   serial baseline: EXL3 MUL1, transforms/signs/scales, hyper-connections, GDN,
   QSA/indexer, shared/routed experts, PLE hashing/rows, final mixer, head, and
   template/tokenizer. Use independent Rust fixtures and pinned source semantics.
   Chunked prefill must preserve the frozen serial target's output rounding,
   logits and persistent state exactly. A GEMM/parallel recurrence that changes
   accumulation order is a candidate requiring proof, not an authorized
   approximate implementation. Gemma-specific numerical tolerances do not
   transfer to Qwen. Token agreement alone cannot prove this requirement.
   Freeze the serial source and evidence identity before comparing it with the
   dirty chunk implementation; changing both paths is not an independent oracle.
4. **R4 — Explicit resident budget.** Prefer a total 16 GiB budget and permit up
   to 18 GiB. Admit against the complete peak, including prefill and transient
   overlap; size expert slots from the remainder and measure actual residency.
5. **R5 — Exact streamed experts.** Fetch every actual routed expert; maintain
   bounded cache/I/O workspaces and GPU-safe slot lifetimes. Hits and misses must
   agree with the serial baseline. Corruption/read failure cannot yield partial
   output, stale experts, reused live slots, or leaked GPU/model ownership. A
   target-token route miss must restore every mutable recurrent/history region
   to the pre-token boundary before retrying, in both serial and MTP modes;
   dynamically loading experts must not change the model state being retried.
   Reject non-finite routing input and invalid expert IDs before any indexed
   logit/weight read or host file lookup. Cache-capacity overflow must subdivide
   exact work; never evict an expert still needed by an in-flight sub-batch.
6. **R6 — Correct native MTP.** Use the correct four-stream tap, positional
   conditioning, head/mixer tensors and any authoritative supplied patch. Verify
   every accepted token. Greedy IDs equal MTP-off; sampled rejection/acceptance
   is distribution-exact for the fully penalized/filtered target distribution.
   Restore GDN, PLE, KV/index positions, hyper-connections, and sampling history
   on every partial-accept/reject/cancel boundary. Same-seed serial byte identity
   is not substituted for a proof of sampled distribution correctness. An MTP
   cursor may advance only over initialized KV/index/pool rows derived from
   the corresponding target taps; counter-only synchronization is forbidden.
7. **R7 — Requested sampling works end to end.** Implement and record the profile
   above in CLI, serial target, each verify row, and draft probability accounting.
   Keep proposal and target RNG responsibilities explicit and test zero support,
   ties, underflow, repeated tokens, and rejected speculative suffixes.
   Freeze each proposal's actual normalized distribution under the committed
   reply plus earlier drafts. Verification must use that same proposal law,
   rather than recomputing a different law from an incomplete draft history.
8. **R8 — Measure and reduce exposed cost.** Measure real M4 serial/verify/head
   costs and actual cache hit/miss/I/O behavior. Evaluate GPU cache-map execution,
   MUL1 small-row kernels, HC reuse, bounded GDN rollback/replay, and predictive
   prefetch as separate experiments. Predictions affect transfers only; native
   routing always decides execution. Promote only demonstrated improvements.
   Before integrating a prefill kernel family, establish its actual dispatched
   path, serial exactness, arena-offset safety, measured time, and bounded peak
   memory. Price expert/ngram traffic across every chunk and layer. A failed
   candidate remains rejected; continue exact alternatives without weakening
   the requirements or declaring the throughput goal complete.
9. **R9 — Sustained decode floor.** Pass the benchmark matrix below at >=35
   emitted tokens/s in every required prompt/context/mode cell. Target 40 and
   report which cells do or do not reach it. Count actual committed tokens and
   all decode work, including drafting, verification, I/O, penalties, sampling,
   rollback, synchronization, and normal CLI streaming.
9a. **R9a — Prompt-prefill throughput floor.** For every prose/reasoning prompt
    family at both 8,192 and 16,384 input tokens, achieve a median of at least
    500 prompt tokens/s in both cold-cache and warm-cache production runs.
    Count the exact rendered prompt tokens once. Time from the first prompt
    execution through completion of target prefill and the initial native-MTP
    state/logits required for generation. Include expert and n-gram reads,
    command submission/completion, synchronization, and all target/MTP compute;
    exclude model loading, template rendering, and tokenization. Run at least
    three repetitions per condition in two independent sessions. Preserve all
    failed and noisy runs.
10. **R10 — Measured memory/lifecycle acceptance.** Whole-process peak footprint
    <=19,327,352,832 bytes (18 GiB) from process start through load, cold/warm
    prefill, sustained generation, reset/cancel, and teardown. Prefer
    <=17,179,869,184 bytes (16 GiB). Require no swap growth or residency thrash;
    use OS footprint reporting plus a unique-allocation/backing ledger, never
    `peak_resident_pages_bytes` alone or a guessed task-info offset. Include the
    model PID and registered model-owned children per `spec/model-memory-guard`;
    unrelated OS/apps are outside the guard's usage total. Keep the guard armed
    from before loading through teardown; force-load never bypasses it. Logged
    samples or a polling watchdog alone are not proof of a lifecycle peak cap.
11. **R11 — Other metrics and compatibility.** Record cold/warm TTFT, prefill
    tokens/s, load time, output latency, peak footprint, cache state, errors and
    cancellations. TTFT has no numeric floor; prefill must satisfy R9a. Existing
    Gemma correctness, CLI defaults, loading, GPU locking and relevant tests pass.
12. **R12 — Honest, executable handoff.** Maintain mapped tasks, immediate small
    commits/status updates, commands, source identities, failed approaches and
    mutation evidence. Deliberately break the actual tested branch and observe a
    diagnosable failure before making any test-coverage claim. Missing evidence
    remains pending; another prompt, quant, sampler, or hardware cannot replace
    an acceptance cell.

## Acceptance criteria

### Evidence and feasibility gates

- First restore a buildable focused regression suite and isolate the current
  chunk's first divergence from the frozen serial oracle. Invalid-route safety,
  PLE upload ownership, cache overflow and command completion are correctness
  prerequisites, even if the symptom first appears at the layer-2 router.
  See the dated source audit and task ordering in `plan.md` and `handover.md`.
- Then prove checkpoint-backed large-row projection exactness at production
  tensor/sign offsets. Then prove connected GDN/QSA/PLE/MoE chunk state and
  logits, then target+MTP prefill, then the live CLI and full matrices. A
  rejected MMA candidate redirects work to exact row batching/reuse; do not
  integrate it under a Gemma tolerance or treat 500 tok/s as guaranteed.
- Each optimization needs an explicit decision: metric targeted, measured
  baseline fraction, cheapest falsifying experiment, exactness/resource gate,
  and retain/reject rule. Retain performance code only when complete measured
  wall-time benefit exceeds interleaved spread at the relevant shapes. A
  rejected mechanism may close its experiment, not the parent requirement.
  Correctness repairs remain necessary regardless of their speed benefit.
- The late handover's 35–40 tok/s arithmetic reply, 10.33 GiB memory figure,
  40.8 -> 7.74 ms layer timing and projected 960 ms saving lack archived,
  matching-source qualification records. Treat them as observations to check,
  not accepted performance or peak-memory evidence. A correct short answer,
  an expected leading logit or a `<think>` trace does not prove this spec's
  non-thinking profile, serial identity, MTP engagement or sustained rate.
- The prefill wall-time limits are 16.384 s at 8,192 tokens and 32.768 s at
  16,384 tokens. A 512-token chunk averages at most 1.024 s at the floor;
  individual chunks may vary. Account for all chunks, layers, misses and MTP,
  rather than extrapolating a single layer/chunk or an all-hit trace.
- Decode needs <=28.571 ms per emitted token on average (25 ms at the 40
  target). Record actual committed yield and complete native-MTP round time.
  Draft depth alone does not establish yield. For four drafts plus one bonus,
  even the best five-token round must cost <=142.857 ms for 35 tok/s, or
  <=125 ms for 40. The current ~159 ms serial row is diagnostic evidence, not
  a lower bound on an unimplemented batched verifier or a long-context rate.
- A technical gate may reject a mechanism, not the user objective. Record the
  failure and a concrete exact alternative. Any proposed quality, memory,
  hardware or acceptance change requires explicit user authorization.

### Frozen workloads and timing

- Freeze three distinct general prose/reasoning prompt families before timing:
  explanatory prose, analytical multi-step reasoning, and document-grounded
  synthesis. Use meaningful heterogeneous context, not repetitive padding,
  repeated-answer copying, code-only workloads, or a cache-trained acceptance set.
- Tokenize the fully rendered non-thinking prompt to **exactly 8,192 or 16,384
  tokens**, including template/special tokens. Preserve/hash text and token IDs.
  Configure enough capacity for the full prompt plus 512 generated tokens;
  16,384 + 512 = 16,896, so a 16,384-total-token limit cannot run the 16k cell.
- Matrix: 3 families x 2 input lengths x 2 sampling modes = **12 cells**.
  Request 512 generated tokens. Respect EOS; archive early termination and do
  not suppress EOS or report a short burst as the 512-token sustained result.
  Freeze a replacement long-response fixture before retesting an underlength
  cell; preserve the failed run and reason.
- At least three valid repetitions per cell, with MTP-off A and candidate B
  interleaved (A B A B A B), rotating prompt families to avoid identical-prompt
  cache inflation. Repeat qualification in an independent session. Publish
  per-cell medians, ranges, raw requests/metrics, actual token counts, settings,
  source/binary/model/fixture hashes, and cache/thermal/memory observations.
  Each cell's candidate median must reach 35 in each qualified session; no
  cross-family or greedy/sampled averaging can hide a failing cell.
- Prefill has a separate six-workload matrix (three prompt families x two
  lengths), each tested with cold and warm production cache state. Require at
  least three repetitions per workload/cache condition in each independent
  session; every condition's median must reach 500 prompt tokens/s. Use the
  R9a timing boundaries and count target plus initial native-MTP prefill work.
- Define cache state before each repetition. Application-cold starts with empty
  demand-managed target-expert and n-gram row caches and reset request state;
  fixed backbone and resident MTP weights are allowed and fully budgeted.
  No prompt-specific reads may be hidden in loading outside the timer. Warm
  runs use a recorded, predeclared production-request rotation under the same
  capacity/policy; reset request state and do not reuse prefilled KV/activations.
  Record OS file-cache conditions separately. Empty application caches do not
  establish cold physical SSD reads; do not claim that without evidence or use
  privileged purge/wired-limit changes to manufacture a result.
- Measure committed decode tokens divided by complete decode wall time; exclude
  load/prefill only by the existing documented boundary. If the first output
  comes from prefill, the denominator and numerator must both exclude that
  position. Do not count rejected/proposed tokens or omit sampling/streaming.
- State MTP engagement, proposals, accepted drafts, emitted tokens, rounds,
  fallback rounds, and complete round times. Report cold-cache startup separately
  from ordinary sustained decode; include cold/warm prefill in memory acceptance.
- For a no-n-gram diagnostic, run it only after a supported,
  explicit missing-table behavior is defined. Label it as a diagnostic whose
  outputs are not equivalent to the pinned checkpoint unless upstream semantics
  prove otherwise. Do not silently substitute zero rows, skip PLE, or use its
  speed to satisfy any acceptance cell. Compare with the normal n-gram-on path
  only when both runs use the same binary, prompt, memory budget and cache policy.

### Correctness and resource proof

- Independent component semantics/decoder fixtures, live serial target checks,
  cached/missed/fallback-path comparisons, exact greedy MTP-off/on ID traces,
  and sampled acceptance-distribution/penalty-prefix checks all pass.
- Mutation controls corrupt real expert selection/bytes, force a missing cache
  route, alter a verify row's presence prefix, and corrupt GDN/PLE rollback.
  Each relevant test must fail on its actual dispatched path before restoration.
- Exercise distinct PLE rows queued together, EOS within/across chunks,
  interleaved GDN strides with nonzero offsets, cache union one above capacity,
  invalid/non-finite router input, and two chunks sharing staging storage.
  Require no out-of-bounds sentinel read, early host overwrite, stale MTP rows,
  or partial reusable request on failure. Use diagnostic stage readbacks in
  tests; do not add unconditional readback/synchronization to the hot path.
- Peak footprint and swap/residency proof pass at both lengths in both modes,
  including prefill, MTP rollback and sustained/reset/cancel runs. Report whether
  16 GiB fits; 18 GiB remains the hard cap.
- Allocated context capacity is not executed context. The 8k/16k acceptance
  paths must actually consume the exact frozen prompts and reserve generation
  headroom (at least 16,896 total tokens for the 16k cell). One/few-token tests
  at 16k capacity and sampled footprint maxima do not pass long-context
  execution, prefill, quality or memory acceptance.
- Relevant Gemma regressions pass. Spec review/documentation edits do not count
  as implementation completion. Final feature completion requires all
  implementation tasks and R1-R12, not merely a negative pilot or a no-n-gram
  diagnostic.

## Open questions

None about the requested scope. Cache hit rates, achievable MTP yield/cost,
patch/head wiring evidence, and M4 throughput are implementation measurements,
not facts silently assumed by this specification. They remain explicit future
tasks and cannot be replaced by the earlier illustrative speed model.
