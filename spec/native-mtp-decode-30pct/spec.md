# Native Gemma MTP: 30% faster long-context decode

Status: **reopened for correctness and acceptance follow-up**, 2026-10-16.
The original 8k greedy pilot differed from plain decode. A later diagnostic
matched serial non-pipelined decode, but the corrected assistant recurrence
has not passed the frozen oracle and default pipelined decode still differs at
token 32. The observed 31.91% proposal acceptance is provisional, not a final
R9 verdict. The 30% gain remains unmeasured and no product MTP path is
integrated. Resolve these correctness questions before any speed sweep. See
`evidence/pilot_decision.md` and `evidence/followup_8k.md`.

## Goal

Increase user-visible decode throughput by at least 30% at each of 8,192,
16,384, and 20,480 context tokens on the 24 GiB, 20-GPU-core M4 Pro, using the
existing Gxma-repacked EXL3 target and the installed Gemma 31B MTP assistant.
Preserve the target's greedy decisions and sampled behavior. Establish whether
the complete native MTP round earns that gain before investing in product
integration. Decode tok/s is the primary metric; TTFT, prefill throughput,
streaming latency, and memory are regression gates.

## Confirmed scope

- Target: `~/.kaplumba/models/Gxma-repacked`; existing weights and precision.
- Assistant:
  `~/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit`.
- Native Gemma single-position MTP with target verification only. The user's
  "no speculative decode" instruction excludes EAGLE, DFlash, generic draft
  models, and other proposal schemes; it allows this specifically requested
  native MTP assistant. Do not reinterpret it as permission for alternatives.
- Both greedy and ordinary sampled chat, including the defaults
  `(temperature=1, top_k=64, top_p=.95)`.
- The initial delivery was documentation only. The user's later instruction
  “impl it” authorizes implementation of the tasks below, subject to their
  evidence-backed stop gates. No model downloads, checkpoint conversion, or
  alternate drafting methods are included.

## Why this is worth a bounded pilot

Header inspection found **264,131,080 bytes of tensors** in a 264,141,359-byte
assistant shard. It has four 1024-wide layers, a 5376-wide target interface,
and no KV cache of its own. Its own tied head is 1024 -> 262144, not the
target's 5376-wide head. Existing Rust loader, affine-4bit kernel, and a
standalone assistant forward provide starting points. This supports a small
pilot without training or downloading another model.

The existing implementation is diagnostic: `DrafterModel::forward` moves
intermediates through host vectors, `AffineKernels::gemv_buffers` commits and
waits for each operation, and the acceptance example copies target KV to the
host. The optimization hypothesis is to use borrowed GPU KV views, owned
reusable scratch, encoder-facing assistant operations, and a small target
verification block that shares weight work while retaining target arithmetic.

**The 30% gain is not established.** The old MTP ledger's 0.883 greedy and
0.600 sampled accepted drafts/round are historical observations, not evidence
at 8k-20k. The example derives its "implied tok/s" from a hardcoded 89.5 ms
target pass, excludes real draft/verify costs, stops at 900 context tokens,
discards absolute KV positions, and uses different first-step conditioning
from the installed MLX MTP loop. Its sampled mode also shares one sampler
between target and assistant. Neither its projected ~21 tok/s nor a low
acceptance verdict is a sufficient implementation decision.

The initial decision was **GO for the bounded diagnostic/pilot stages; HOLD
product integration**. Every gate can reject the mechanism. A negative research
result closes the pilot, but never satisfies the throughput requirement.

The pilot ended at its first hard failure: the 8k greedy MTP candidate differed
from plain decode and accepted only 7 proposals over 248 rounds. This is a
no-go for the tested design, not a claim that the 30% objective was achieved.
The user has now authorized a narrow follow-up: diagnose and fix exact-output
divergence, then target at least 95% draft-token acceptance. The user confirmed
that the rate is accepted proposal tokens divided by all proposal tokens issued,
including an unverified suffix after the first rejection, reported per required
workload/context/mode cell. This threshold is a measured gate, not permission to
alter the denominator or omit low-confidence proposals from accounting.

## Non-goals / restrictions

1. Keep `Gxma-repacked` and the installed Gemma 31B MTP assistant as the fixed
   base checkpoints. Do not download or switch either base model. The active
   >=95% objective authorizes training a small target-calibration adapter from
   the installed assistant's hidden state to Gxma's own sampling distribution;
   keep the original assistant files immutable. No alternate drafter
   architecture, EAGLE, DFlash, prompt lookup, n-grams, trees, or approximate
   acceptance.
2. No target re-quantization, KV quantization, target-vocabulary restriction,
   quality loss, relaxed near-tie exceptions, or target compiler-mode changes
   to make comparisons pass.
3. No Python product, engine, scripts, or test code. Installed MLX/Transformers
   files are read-only references; independent fixtures must not introduce
   Python into the repository.
4. No multi-user batching, scheduler, concurrent target instances, or unrelated
   ordinary-decode tuning. The plain path remains the comparison and fallback.
5. No new persistent model/cache formats, copied long-context assistant KV,
   per-round full-KV host transfer, context-sized activation scratch, materialized
   attention score matrices, or retained allocation pool.
6. No production enablement on a kernel benchmark, acceptance rate, perfect-
   proposal ceiling, or published speedup alone.
7. This spec replaces neither the historical `mtp-40tps` ledger nor its
   original 40 tok/s objective. Its new decision threshold is relative +30%
   on the confirmed long-context workloads.

## Requirements

1. **R1 — Pin native semantics.** Record source, target, assistant, tokenizer,
   configuration and fixture hashes before measuring. Validate checkpoint
   geometry, affine group size 64/rate 4, and unsupported settings. Reconcile
   the first-token embedding/hidden pairing, final norm, constant query
   position, shared-cache selection, RoPE, and masks against the pinned
   installed MLX MTP implementation. Do not reuse old acceptance as a gate.
   For assistant sliding attention, keep RoPE and causal masking at the last
   valid position `kv_valid_len - 1`, while matching MLX's lower sliding-window
   boundary at the next cache offset. Never admit a stale key at `kv_valid_len`.
2. **R2 — Exact sampled stream.** Greedy mode remains exact token comparison.
   For sampled mode, clone the target sampler at each round's current RNG
   cursor, change only the clone's temperature/top-k/top-p to the assistant
   policy, and sample assistant proposals from that clone. At each reached
   target row, sample with the production target sampler and its ordinary RNG
   stream; accept only if the proposal equals that sampled target token, then
   stop on the first mismatch after emitting the target sample. This preserves
   the exact fixed-seed sampled token stream, not merely its marginal
   distribution. Do not use p/q acceptance or residual sampling in this mode.
   Preserve target top-k, top-p, temperature, softcap, full vocabulary support,
   tie rules, repetition state, and draw order. The target RNG advances exactly
   once per emitted target token. Discard the cloned draft sampler after each
   round so an unused proposal suffix cannot shift later target draws. Greedy
   and fixed-seed sampled streams must match plain decode without numerical-gap
   exemptions.
3. **R3 — Transactional round state.** Use the unprocessed pending-token
   contract in `plan.md`. Count each newly emitted token exactly once, including
   the correction/bonus. Preserve accepted K/V, absolute positions, next hidden,
   RNG and sampler policy after every round. Rejected writes, cancellation,
   errors, reset and interrupted output must not leak into later turns.
4. **R4 — Bound the hot path.** Borrow the target's last shared K/V per layer
   type on GPU; preserve physical slot/absolute-position metadata and lifetime
   across cache growth. Assistant has no own KV. Preallocate assistant scratch
   and encode operations in the caller's command stream; no per-operation
   commit/wait or host-vector intermediates in production drafting. Explore
   only K=1..5 proposals (B=K+1 target rows), starting with native default K=3.
   Use online-softmax attention and bounded owned scratch.
5. **R5 — Measure viability before integration.** Apply G0-G3 in `plan.md`:
   reliable native acceptance, actual target verification cost, assistant
   cost, exactness and memory. Use
   `speedup = (total_new_tokens / total_round_seconds) / baseline_tok_s`.
   Full cost includes drafting/head, embedding, target body/head, sampling,
   synchronization, rollback/state update, emission and any correction forward.
   Never treat a one-row target time as a B-row verify measurement. No product
   wiring until the pilot clears the 30% bar at every required cell.
6. **R6 — Resource budget.** Peak working memory <=20 GiB at every context,
   with no swap growth attributable to the run. Incremental owned assistant
   scratch <=64 MiB; no duplicated target KV for the assistant. Report a
   deduplicated allocation/mapping inventory together with maximum RSS,
   charged OS footprint, locked bytes and swap. Neither RSS nor charged
   footprint alone certifies mapped-weight residency. Ambiguous accounting
   does not pass the gate.
7. **R7 — Real chat integration and fallback.** After viability passes, use a
   shared native-MTP round implementation from engine generation and
   `ChatSession`, including the resident server worker. Keep plain decode
   when MTP is disabled or a sampler policy is unsupported. An explicitly
   configured missing/incompatible assistant is a clear error. Do not switch
   checkpoints or silently label a plain run as MTP. MTP stays opt-in pending
   acceptance; short budgets may use a reported plain fallback.
8. **R8 — Honest measurement.** Use `scripts/gpuq status` before every
   model-loading run and `scripts/gpuq try --`; exit 75 means busy. One target
   process, isolated build targets per worktree, no background model activity.
   Interleave A/B measurements, publish individual samples and median/spread,
   and separate diagnostic profiling from uninstrumented throughput. Preserve
   all negative results. Mutation failures must demonstrate the actual tested
   branch before any test-coverage claim.
9. **R9 — High draft acceptance.** After the exact target-token path is
   established, first measure a fixed short-context prompt with enough output
   to avoid EOS truncation. Do not repeat the 8k measurement until the short
   context reaches 95%. Then achieve at least 95% accepted proposals over
   proposals issued in every required workload/context/mode cell. Count
   proposals after the first rejection in the denominator; report
   first-position agreement and accepted-prefix length separately. Never
   manufacture this rate by omitting proposals from accounting. If the
   installed assistant cannot meet the threshold under correct conditioning,
   report each measured shortfall and continue short-context investigation
   within the fixed-checkpoint restriction. Do not mark the objective complete
   or run 8k while the gate fails.
10. **R10 — Calibrate the installed assistant, if required.** Use the exact
    proposal-time inputs already available to MTP: pending-token embedding,
    previous target hidden, assistant post-projection hidden, and assistant
    final 1024-wide hidden. A learned
    low-rank logit correction may consume any or all of these features, plus a
    trainable per-token offset. Also evaluate a sample-conditioned proposal
    head that receives the next target RNG uniform and trains against the
    recorded target sample; it may use no target logits at proposal time.
    Train only on paired proposal-time features and target distributions
    produced by the fixed Gxma checkpoint under target temperature 1/top-k
    64/top-p .95. Capture positions from the target's own
    generated continuation, not corpus next-token labels. Use separate train
    and held-out prompts/seeds. Keep the base target and assistant immutable;
    distribution overlap (`sum_i min(p_i,q_i)`) is a diagnostic for the p/q
    rejection path only; it does not count as the required exact-stream
    accepted/proposed result. The acceptance gate is measured by the runtime
    proposal/verification path on held-out continuations. Store adapter tensors
    in standard safetensors. Train in scratch outside the
    repository; no Python source enters project, engine, scripts or tests. Apply
    the adapter only to assistant proposal logits, retain same-RNG equality
    verification and exact sampled token IDs, and count all proposals issued.
    Do not advance to 8k until held-out short-context acceptance is >=95%.

## Acceptance criteria

- **AC1 — Correctness:** G2's target-row/state exactness and G3's native rounds
  pass; greedy output matches plain decode and sampled output is
  distribution-exact against plain decode on
  prose/dialogue, Rust coding, and document-Q&A fixtures at all three contexts.
  Exercise multiple seeds, ties, rejection at every depth, all-accepted rounds,
  EOS at every output slot, ring wrap, capacity growth, errors and later-turn
  continuation. An approximate batched target distribution is a failure.
- **AC2 — Decode:** For each of the 3 contexts x 3 workload families x 2
  modes, at least five interleaved A/B pairs, with 256 generated tokens per
  arm and identical initial context, sampler and seed. Median paired
  throughput ratio >=1.30 in every cell, with its paired 95% bootstrap lower
  bound >=1.30. Publish all samples; extend a predeclared repeat schedule if
  uncertainty straddles the threshold. A pooled win cannot hide a failing
  length or workload. EOS-shortened runs remain in the record but cannot
  satisfy a 256-token throughput cell; use a predeclared reserve fixture.
- **AC3 — Timing boundary:** Exclude prefill's first generated token from both
  decode count and denominator. Time all subsequent tokens until final delivery
  and retirement/abandonment of pending round work. No extra "free" anchor,
  omitted correction forward, output callback, synchronization or rollback.
  Also report complete turn time and tokens per round, not just kernel time.
- **AC4 — Resources:** R6 passes at 1k/2k/8k prefill and 8k/16k/20k generation,
  including cache-growth peaks and a multi-turn session. Global swap movement
  requires an uncontaminated rerun before acceptance; do not infer success
  from zero process swapouts alone.
- **AC5 — Regressions:** Warm TTFT and prefill throughput regress by no more
  than 5% at the measured contexts. Report cold load and first-use costs
  separately. At each long-context benchmark cell, p95 user-visible inter-token
  gap <=2x plain p95, counting every gap between tokens (including bursts).
  Measure short 1-32-token turns as a control; where fallback is selected its
  median turn time must stay within 5% of plain. No UI delivery buffering to
  hide gaps.
- **AC6 — Evidence:** Record fixture/token hashes, exact commands, binaries,
  changed-path counters from separate diagnostic runs, mutation failure
  messages and restored results. Run affected existing regression suites.
  Distinguish completed D1 documentation from unchecked implementation tasks
  and unmet runtime acceptance criteria.
- **AC7 — Acceptance rate:** R9 passes for every required cell using raw
  proposed and accepted counts, with no unverified-tail or EOS accounting
  ambiguity. A rate below 95% is a failed objective even if exactness and
  throughput otherwise pass.
- **AC8 — Calibrated short-context gate:** If T25 produces an adapter, the
  held-out exact-seed sampled runs at target temperature 1/top-k 64/top-p .95
  meet >=95% accepted/proposed on every short-context fixture, and token IDs
  match plain decode exactly. Only then may the 8k verification run begin.

These are future acceptance conditions, not test or benchmark results.

## Open questions

1. Can a low-rank calibration of the installed assistant reach 95% held-out
   same-seed acceptance without using target logits during proposal generation?
   The measured adapter rank, training data volume and held-out acceptance
   determine this; no rate is assumed.

Assistant acceptance, exact batched arithmetic and achievable full-round cost
remain experimental gates, not assumed facts.
