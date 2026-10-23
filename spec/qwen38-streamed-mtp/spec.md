# Qwen3.8 Flash Next: exact streamed EXL3 and native MTP

Status: implementation authorized, 2026-10-23. The initial handoff covered model
acquisition and documentation only. The user has since authorized implementation
against this spec. Engine, kernel, and text-only CLI work may proceed; server/UI
work remains out of scope. Performance acceptance remains pending.

## Goal

Run the pinned Qwen3.8-Flash-Next EXL3 checkpoint on the existing 24 GiB,
20-GPU-core M4 Pro with at least 35 generated tokens/s, targeting 40 tokens/s,
on general prose and reasoning at both 8,192 and 16,384 input tokens, in greedy
and normal sampled decoding. Use its native MTP head with exact target
verification, stream cold experts and n-gram rows from SSD, and cap the complete
process's measured peak footprint at 18 GiB, with 16 GiB preferred. Preserve the
chosen checkpoint's computation and existing Gemma behavior.

## Agreed scope and authorization

- The user confirmed: 35 tokens/s is mandatory and 40 is the target; both sampled
  and greedy must meet the floor; 18 GiB is a whole-process peak cap; 16 GiB is
  preferred; the first implementation is text-only CLI; Gemma must be preserved;
  failed experiments do not close the throughput objective; measure TTFT and
  prefill without a numeric floor.
- The user reviewed the proposed scope and replaced its thinking-mode settings
  with **Instruct / non-thinking mode** and exactly the parameters below. That
  correction supersedes the earlier proposed temperature=1/top_p=.95 profile.
- The initial instruction was: "just download the model + draft spec I'll get
  some other agent to impl it". The user subsequently authorized implementation
  in this agent session. The task ledger below is now active implementation work.
- The user asked implementation to proceed while the model downloads. The earlier
  partial download was deleted at the user's request; model acquisition is now
  user-managed and is not a prerequisite for CPU-only and fixture-driven tasks.
  Any task requiring actual checkpoint bytes or GPU execution must wait until the
  user-provided download is complete and verified.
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
8. No assumption that hot-weight fraction equals hit rate, a predicted expert is
   correct, or several accepted tokens/forward imply an equivalent speedup.
   A reference benchmark or replay ceiling never passes live acceptance.
9. Use `scripts/gpuq status` before every model run and `scripts/gpuq try --` for
   execution. Exit 75 means busy. One model instance at a time, separate worktree
   and `CARGO_TARGET_DIR`, no OS/wired-limit changes or force-load acceptance.
10. Download completion and documentation completion do not mark this feature
    complete. A failed mechanism is recorded and replaced within scope; it does
    not waive 35 tokens/s or 18 GiB.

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
4. **R4 — Explicit resident budget.** Prefer a total 16 GiB budget and permit up
   to 18 GiB. Admit against the complete peak, including prefill and transient
   overlap; size expert slots from the remainder and measure actual residency.
5. **R5 — Exact streamed experts.** Fetch every actual routed expert; maintain
   bounded cache/I/O workspaces and GPU-safe slot lifetimes. Hits and misses must
   agree with the serial baseline. Corruption/read failure cannot yield partial
   output, stale experts, reused live slots, or leaked GPU/model ownership.
6. **R6 — Correct native MTP.** Use the correct four-stream tap, positional
   conditioning, head/mixer tensors and any authoritative supplied patch. Verify
   every accepted token. Greedy IDs equal MTP-off; sampled rejection/acceptance
   is distribution-exact for the fully penalized/filtered target distribution.
   Restore GDN, PLE, KV/index positions, hyper-connections, and sampling history
   on every partial-accept/reject/cancel boundary. Same-seed serial byte identity
   is not substituted for a proof of sampled distribution correctness.
7. **R7 — Requested sampling works end to end.** Implement and record the profile
   above in CLI, serial target, each verify row, and draft probability accounting.
   Keep proposal and target RNG responsibilities explicit and test zero support,
   ties, underflow, repeated tokens, and rejected speculative suffixes.
8. **R8 — Measure and reduce exposed cost.** Measure real M4 serial/verify/head
   costs and actual cache hit/miss/I/O behavior. Evaluate GPU cache-map execution,
   MUL1 small-row kernels, HC reuse, bounded GDN rollback/replay, and predictive
   prefetch as separate experiments. Predictions affect transfers only; native
   routing always decides execution. Promote only demonstrated improvements.
9. **R9 — Sustained decode floor.** Pass the benchmark matrix below at >=35
   emitted tokens/s in every required prompt/context/mode cell. Target 40 and
   report which cells do or do not reach it. Count actual committed tokens and
   all decode work, including drafting, verification, I/O, penalties, sampling,
   rollback, synchronization, and normal CLI streaming.
10. **R10 — Measured memory/lifecycle acceptance.** Whole-process peak footprint
    <=19,327,352,832 bytes (18 GiB) from process start through load, cold/warm
    prefill, sustained generation, reset/cancel, and teardown. Prefer
    <=17,179,869,184 bytes (16 GiB). Require no swap growth or residency thrash;
    use OS footprint reporting plus a unique-allocation/backing ledger, never
    `peak_resident_pages_bytes` alone or a guessed task-info offset.
11. **R11 — Other metrics and compatibility.** Record cold/warm TTFT, prefill
    tokens/s, load time, output latency, peak footprint, cache state, errors and
    cancellations. There is no numeric TTFT/prefill floor. Existing Gemma
    correctness, CLI defaults, loading, GPU locking and relevant tests pass.
12. **R12 — Honest, executable handoff.** Maintain mapped tasks, immediate small
    commits/status updates, commands, source identities, failed approaches and
    mutation evidence. Deliberately break the actual tested branch and observe a
    diagnosable failure before making any test-coverage claim. Missing evidence
    remains pending; another prompt, quant, sampler, or hardware cannot replace
    an acceptance cell.

## Acceptance criteria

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
- Peak footprint and swap/residency proof pass at both lengths in both modes,
  including prefill, MTP rollback and sustained/reset/cancel runs. Report whether
  16 GiB fits; 18 GiB remains the hard cap.
- Relevant Gemma regressions pass. Spec review/documentation edits do not count
  as implementation completion. Final feature completion requires all
  implementation tasks and R1-R12, not merely a negative pilot or a no-n-gram
  diagnostic.

## Open questions

None about the requested scope. Cache hit rates, achievable MTP yield/cost,
patch/head wiring evidence, and M4 throughput are implementation measurements,
not facts silently assumed by this specification. They remain explicit future
tasks and cannot be replaced by the earlier illustrative speed model.
