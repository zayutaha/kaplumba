# Technical plan

## Architecture and data flow

Reuse the local MLX affine-4bit assistant loader and weight representation;
do not convert it to EXL3. Add an encoder-facing assistant path alongside the
existing diagnostic host-vector forward. It owns bounded scratch and retains
handles to the target's last sliding/full K/V buffers for the duration of
drafting. These are views, not copied caches. A dedicated small-block target
verifier preserves the ordinary decode arithmetic where the existing MRHS
route cannot. Product integration follows a successful complete-round pilot.

```text
existing target prefill -> final normalized hidden + first target token b
                                  |
                        frozen target shared-KV views
                                  |
          native assistant K steps, constant position, proposals sampled from
                  a cloned target RNG cursor with assistant policy
                                  |
                  target verifies [b, d0, ..., d(K-1)]
                                  |
             reached target draws -> accepted prefix + correction/bonus
                                  |
            retain accepted target state; retract rejected future rows
                                  |
              emit outputs; keep next pending b + prior target hidden
```

The assistant's input embedding comes from the **target**, scaled exactly
once. Its draft head uses its **own** 1024-wide tied affine embedding. It
does not use the target head as a shortcut. The local config disables ordered
embeddings; centroid-based vocabulary gating is outside scope.

## Native round contract

Define `n` as the target's next unprocessed absolute position. At round entry:

- Target cache contains processed positions strictly below `n`.
- `b`, at position `n`, is a target-selected token already delivered by the
  preceding round (or prefill). It has not been fed to the target.
- `h_prev` is the target's normalized hidden for processed position `n-1`.
- Shared K/V and its validity metadata describe exactly that processed prefix.

Follow the pinned installed MLX `_mtp_rounds` and `draft_block`: first
assistant input is `[scaled_target_embed(b), h_prev]`; its query position is
`n-1`, held constant for every assistant step. Later inputs concatenate the
previous draft token's target embedding with the assistant's post-projection
5376-wide hidden. The 1024-wide normalized assistant hidden feeds its head.
No target K/V is created for draft-only tokens. Verify this conditioning with
independent fixtures before optimizing it; do not substitute the acceptance
example's extra forward of `b` before drafting. The installed Transformers
candidate generator uses a differently expressed position boundary; document
its reconciliation, with MLX as the pinned oracle rather than blending both.

For K proposals, B=K+1. Feed `[b,d0,...,d(K-1)]` to target positions
`n..n+K`. Target row i predicts position `n+i+1`. Starting at row 0:

1. Select the next target token with the same policy and RNG state as plain
   decode. If i<K and it equals proposal i, append it and advance.
2. On mismatch, append that target token and stop. If all K match, append the
   target token from row K. Stop sooner for EOS, cancellation or output budget.
3. If A proposals were accepted and the correction/bonus was delivered, there
   are L=A+1 **new** outputs. Retain target inputs through row A, retract
   `K-A` rows, set `n_next=n+A+1`, select normalized target hidden row A,
   and keep the last delivered token pending at `n_next`.

Thus a round produces 1..B new tokens, not B+1. The previously emitted `b`
is not counted again. No separate anchor/correction forward is free. If an
implementation needs one, include it in timing and viability arithmetic.
Budget/EOS termination may leave a terminal pending token, as the plain path
does; the next turn must resolve it under the existing chat-cache contract.

## Sampling and numerical authority

For sampled chat, each round clones the target sampler at its current RNG
cursor, changes only the clone's temperature/top-k/top-p to the assistant
proposal policy, and samples assistant proposals from that clone. The target
sampler remains untouched during drafting. At each reached target row, draw
the target token with the ordinary production sampler. This uses the same next
uniform that generated the corresponding assistant proposal. Emit the target
token and continue only when it equals the proposal; on mismatch, emit the
target token and stop. Thus fixed-seed sampled output exactly matches plain
decode when target rows use sequential decode arithmetic. Discard the draft
sampler after every round so draws for an unverified suffix cannot shift later
target samples. Do not use p/q rejection ratios or residual sampling.

Only reached rows advance the target RNG. No assistant work advances the target
sampler. Per-position repetition/filter state changes after each actual output.
Unsupported advanced policy falls back before the round begins. Validate
full-vocabulary capped FP16 sampler inputs, target greedy ties, retained K/V
bits and continued decoding against the real plain production route, not solely
a synchronized diagnostic forward.

## Target-calibrating the installed assistant

Sampler-only tuning reached 51.79% actual exact-seed acceptance and at most
52.67% expected same-uniform agreement on the measured short fixture. Keep the
installed assistant as the base, but train a compact residual adapter from its
proposal-time feature `x` (pending embedding 5376, previous target hidden 5376,
assistant post-projection hidden 5376, assistant final-normalized hidden 1024)
to corrections for its 262,144 assistant
logits. A per-token offset `c` captures context-independent target/
assistant logit bias without modifying either base checkpoint:

```text
z = z_assistant + c + (x · A) · B
A: [17152, rank]      B: [rank, 262144]       c: [262144]
```

Capture one record per target-generated prefix: the assistant's first-step
1024-wide hidden, assistant post-projection hidden, exact pending-token
embedding and previous target hidden already supplied to the assistant, and
the target's actual temperature 1/top-k
64/top-p .95 distribution for that next position. This tests whether direct
conditioning on the fixed target state recovers information lost in the
mismatched assistant state. Store the target distribution sparsely
over its retained token IDs (up to 64) and probabilities; no target corpus-next
token labels. Split prompts and seeds before training. Fit the adapter with
soft-label cross-entropy, then evaluate the *same-RNG categorical agreement*
and full native acceptance rate on held-out prefixes. Select rank and checkpoint
only by held-out results. The target and original assistant files remain
read-only. The adapter artifact is ordinary safetensors under
`~/.kaplumba/drafters/`; interim feature data and the MLX trainer stay outside
the repository. Do not load the target while training; export first, release
the target process, then train. At inference, apply the adapter before assistant
sampling; still emit only target samples and stop at the first proposal
mismatch, preserving the exact fixed-seed token stream.

As a separate acceptance experiment, reconstruct each row's next xorshift
uniform from the recorded per-prompt seed and step. Fit an auxiliary proposal
head on `(x, uniform) -> sampled_next_token`, then measure exact sampled-token
matches on held-out rows. At runtime, the head may use the cloned target RNG's
next uniform to choose a draft, but the target sampler state remains untouched;
target verification remains the sole output authority. Report its acceptance
separately from distribution-calibrated sampling and retain every proposal in
the denominator.

Existing MRHS/GEMM may alter reduction order, attention ordering, fusions and
FP16 rounding. Greedy agreement on a few rows or a loose logit tolerance does
not establish exact sampled behavior. If existing verification fails, the
bounded candidate is a B=2..6 SIMT verifier: keep each row's production
projection split-K assignment, K traversal, fused FP expressions, reduction
tree, transforms and storage conversions; reuse integer weight extraction
across row accumulators where possible. Apply the same discipline to the
6-bpw head and per-row norm/RoPE/attention. For attention, later rows must
exclude future keys and see the same retained sliding window as sequential
decode. A new row dimension can change compiler behavior despite unchanged
source FP expressions; actual target-state checks remain mandatory.

Use K=1..5, starting with K=3 (installed native default block total 4).
No large-M padded bucket, tensor-arithmetic substitution or default M=1 kernel
rewrite is presumed useful. Limit the verifier pilot to two explicitly logged
variants per failing kernel family. If this cannot meet exactness and measured
cost budgets, close the tested design as no-go instead of expanding into an
open-ended kernel campaign. A different mechanism needs a spec amendment.

## Interfaces and ownership (proposed, not existing APIs)

- `MtpConfig { assistant_dir: PathBuf, proposals: usize }`: optional session
  configuration, validates K in 1..5 and native checkpoint geometry. A null
  config takes the existing plain path without allocating assistant state.
- `SharedKvView`: retained `metal::Buffer` handles for keys/values/absolute
  positions, physical capacity, valid absolute end, oldest retained position,
  head geometry, layer type and window. Select producing target layers from
  config, not hardcoded numbers. Reject invalid/stale view metadata.
- `MtpScratch`: reusable 10752-input, 1024/5376 hidden rows, per-layer query/
  attention/MLP buffers, assistant logits/argmax, and bounded proposal/output
  arrays. Incremental owned scratch <=64 MiB; size from K and model geometry,
  never the context. Keep large target head buffers reusable and bounded by B.
- `MtpRoundState`: pending token, normalized target hidden, target RNG/policy
  cursor and cache next position. `RoundOutcome` reports emitted tokens,
  accepted count and explicit fallback; diagnostics report disjoint costs.
- Assistant `encode_step`/affine `encode_gemv`: caller encoder and GPU buffers,
  no internal command queue submit/wait. Retain the host reference methods
  for diagnostics. Production creates no per-layer host vectors.
- Initial opt-in CLI proposal: `--mtp-assistant PATH`, `--mtp-tokens K`.
  No assistant path means disabled; tokens without a path is an argument error.
  Configuration reaches generation, CLI chat, and the resident server worker;
  no web UI redesign or new network API is needed.

Clone buffer handles, not contents. Drafting reads a frozen prefix before
target verification writes new rows on the ordered command stream. Never
hold an old view as a valid new-round cache after advance/retraction/growth.
In-flight handles keep allocations alive until GPU work retires. Reserve
enough sliding ring capacity to preserve earliest verification rows; a safe
lower bound for this bounded block is `window+B`. Reuse existing larger
prefill slack where available. Preserve logical attention-window masking.

Rollback is transactional. Snapshot cursor/RNG/policy before tentative work;
ensure rejected absolute positions are masked, accepted history survives ring
wrap, and partial failures cannot publish half a round. Restore output state
only for outputs not delivered. A failure after delivery must preserve the
delivered prefix or explicitly invalidate/rebuild the chat cache. Drain
submitted GPU work before reusing scratch or restoring referenced buffers;
abandon unsubmitted encoders without executing them to free resources.

## Gates, sequencing and cost model

For one measured run, let `T_plain` be seconds per newly generated token,
L_r the newly emitted count, and R_r full seconds for round r:

```text
rho = T_plain * sum(L_r) / sum(R_r)
required total round seconds <= T_plain * sum(L_r) / 1.30
R = draft + embeddings/head + target verify body/head
  + target sampling + synchronization + rollback/update + output + other
```

Use aggregated counts and wall times, not `median(L)/median(R)`. The
disjoint phase sum must reconcile to wall time, with unexplained time charged
to the design. Profiling is diagnostic and excluded from headline A/B.

Illustration only, using historical 16k plain 13.05 tok/s (76.628 ms/token):

| hypothetical L | maximum complete round for +30% |
|---|---:|
| 1.600 | 94.312 ms |
| 1.883 | 110.993 ms |
| 2.000 | 117.890 ms |
| 3.000 | 176.835 ms |

The first two counts came from an old different probe and are not forecasts.
Obtain current paired measurements. 13.05 -> 16.965 tok/s is only arithmetic.

| Gate | Work allowed before the decision | Pass / stop rule |
|---|---|---|
| G0: trustworthy setup | T0a-T0b2, T1a-T2: provenance, exact frozen prompts, plain baseline, validated native config/reference contract and repaired acceptance diagnostic | Fail on missing model/reference, wrong conditioning/positions, degenerate fixtures or silent skips; do not optimize an invalid probe. |
| G1: useful budget | T2-T3: per-depth survival at K=1..5; current exactness/cost of B=2..6 target verification; include full heads and rollback | Record actual costs and a per-cell candidate budget. Reject the unchanged route if over budget; permit a bounded encoding pilot only when measured decomposition identifies the specific removable cost. Perfect proposals bound the current verifier, not all future kernels. |
| G2: bounded implementation pilot | T4-T9: GPU views, encoded assistant, and only needed exact small-block kernels | Require exact target state and measured local costs inside G1 budgets at all contexts. At most two verifier variants per family; record negatives. Stop before the transactional runner if no measured combination remains plausible. |
| G3: real native rounds | T10-T11: transactional test runner with frozen workloads | Require exact outputs and an actual complete-round >=1.30 ratio at every required context/mode/workload, with valid resource accounting and the lower-bound rule. Stop at the first exact-output mismatch or required cell below 1.30; remaining expensive cells are unnecessary after a hard failure. No product integration on an extrapolation. |
| G4: product acceptance | T12-T16: shared runtime/config, chat/server/CLI wiring and acceptance matrix | All AC1-AC6; only then recommend default enablement in a separately reviewable decision. |

## Reopened correctness and acceptance follow-up

The prior no-go closed the uninstrumented prototype. The follow-up must emit a
round trace with pending token, absolute position, assistant proposals, target
row argmaxes, selected cache rows, rollback count and the first output index
that differs from plain decode. Compare batched verifier rows against
sequential one-token target decode from the same frozen prefix, and compare
recurrent assistant steps against the pinned native oracle. Do not assume
either side is correct from aggregate stream equality alone.

Source audit found one concrete long-context defect candidate in the removed
assistant prototype: `DrafterScratch` allocated only 1,024 sliding key-position
entries, while the engine's sliding cache can grow beyond that. The precise
bound is `sliding_window + prefill_chunk` (2,048 slots with the current 1,024
token values), not the 8,192-token prompt length: `ensure_sliding_capacity`
retains enough slots for the window plus the whole incoming chunk, and
`key_count(false)` is capped by that capacity. The online-attention kernel
indexes positions up to `key_count`, so a cache at 2,048 slots can overrun the
old array. The candidate correction is to pass the retained cache's live
`positions` buffer directly, with its absolute query position, rather than
synthesizing a fixed 1,024-entry array. The current diagnostic does this. This
Oracle comparison exposed a separate boundary error: MLX uses the last cached
position for RoPE and causal masking but maps the next cache offset
(`kv_valid_len`) to the local sliding-window boundary. At a full 1,024-key
window this masks the oldest key. Preserve causal masking at the last valid
position, shift only the sliding-window lower edge, and test that a stale row
at `kv_valid_len` remains excluded on host and GPU.

Repair only the first demonstrated divergence. Keep sequential target decode
as the correctness reference; it may diagnose but cannot pass the throughput
gate. If batched verification is the source, a performance candidate must
preserve sequential target decisions and retained state. If assistant
recurrence or cache-view wiring is the source, correct that path and rerun the
same exact fixture. For R9, start with the fixed short-context prompt and a
generation budget long enough to avoid EOS truncation; proceed to another 8k
measurement only after the short-context accepted/proposed rate reaches 95%.
Once exactness and that gate pass, measure R9 on the frozen long-context
fixtures before any broad speed matrix. A short-context miss keeps R9 open and
requires another in-scope calibration/data experiment; record each shortfall
without proceeding to 8k. The 95% target cannot be met by selecting K=1,
dropping difficult cells, or counting only reached proposals.

G1 may proceed to G2 only with a written per-cell cost budget and a specific
repair supported by a demonstrated bottleneck, such as per-operation waits,
full-KV copying or redundant weight decoding. An arithmetic memory-bandwidth
floor can reject an over-budget design but cannot prove the proposed kernel
will reach that floor. If a calibration misses the gate, preserve both fixed
checkpoints and continue with held-out short-context experiments: first expand
target-generated training histories with independent sampler seeds, then
evaluate proposal-time adapters that preserve exact target verification. Do
not switch the target or assistant, use target logits to generate proposals,
or proceed to 8k until the measured short-context accepted/proposed rate
reaches 95%.

Do not use the diagnostic assistant's current host-copy/wait costs as an
unavoidable lower bound for the proposed encoded path. Show current measured
cost, the identified removable component and the remaining budget separately.
If even the optimistic residual budget is nonpositive, stop that design. If
it is positive, T4-T6 may test that specific repair; T9/G2 then use actual
encoded costs, not the optimistic estimate, before further work is justified.

## Benchmark protocol

Freeze a manifest before optimization: three nondegenerate text families
(prose/dialogue, Rust coding, document Q&A), with token IDs/hashes for each of
8,192/16,384/20,480 start lengths, seed 42 for paired timing, default sampled
policy and greedy. Use real chat templates. Fill long context with actual
dialogue/documents, not repeated test sentences or random vocabulary IDs.
Prepare reserve fixtures for early EOS; do not ban EOS to reach the budget.
Use additional correctness seeds 0, 1 and `u64::MAX`.

Pilot gates run first so expensive final long-prefill repeats are conditional.
Final acceptance uses at least five interleaved A/B pairs in every cell;
predeclare five, then ten, then twenty pairs if needed for precision. Compute
the median paired ratio and percentile bootstrap 95% interval from 10,000
paired resamples with a recorded analysis seed. Do not stop a noisy experiment
at a favorable interim reading. If the final interval straddles 1.30, report
unproven. Retain every sample and contamination reason; do not trim slow runs.

Each arm starts from identical actual target state; replay the canonical
prefix before the timed decode. Any test-only state-restore shortcut needs
separate bitwise restore/continuation checks and must fit the same memory
budget. Loading/prefill is outside decode timing but reported separately.
Measure A using the real pipelined generation/chat route, not the slower
diagnostic forward, and B using all native-round work including emission and
final cleanup. Report cold load, TTFT, prefill, accepted-prefix histogram,
round time, complete-turn time and inter-token gaps separately.

Use an isolated target directory and one process containing one target plus
its small assistant. Record `gpuq status`, OS swap and memory before/after;
do not force a load on a memory-starved machine for a specification claim.
Maximum RSS and charged footprint overlap and must not be added. Count mapped
weights/aliases and Metal buffers without duplication; retain locked-byte
reports and conservatively account for mapped clean pages that OS charged
footprint excludes. If a <=20 GiB working-set bound cannot be substantiated,
mark memory unverified and rerun with suitable instrumentation.

## File/module touchpoints

These are future changes. No file in this table is edited by D1.

| Path | Observed behavior | Intended future change |
|---|---|---|
| `crates/engine/examples/mtp_acceptance.rs` | Short diagnostic; hardcoded rate estimate, host KV, shared sampler | Trustworthy native diagnostic with explicit positions, target-only draws, real cost/counts and long fixtures |
| `crates/engine/src/drafter.rs` | Local affine shard loader, BF16 -> F16 auxiliaries | Validate geometry/config and keep native representation; no second conversion tool |
| `crates/engine/src/drafter_model.rs` | Host vectors, separately synchronized operations | Encoder-facing native assistant with owned scratch and GPU KV views |
| `crates/engine/examples/native_mtp_calibration_export.rs` | No target-distribution calibration exporter | Export assistant 1024-hidden/target top-64 probability pairs from target-generated histories |
| `crates/engine/src/drafter_model.rs` | Assistant logits are uncalibrated for Gxma | Apply an optional low-rank residual adapter before proposal sampling; base weights stay immutable |
| `crates/kernels/src/affine.rs` | Each `gemv_buffers` submits/waits | Buffer-validation and encoder-facing entry point; preserve diagnostic wrapper |
| `crates/kernels/src/affine.metal` | Reference one-threadgroup-per-row affine GEMV | Only measured, necessary native-assistant tuning after encoder costs are separated |
| `crates/engine/src/model.rs`, `gpu_cache.rs` | Target final-hidden/cache access is diagnostic; MRHS route differs from decode | Borrowed views, normalized all-row hidden, exact verify route and transactional cursor support |
| `crates/kernels/src/linear.rs`, `linear_repacked.metal`, `linear.metal` | Different M=1 and MRHS accumulation programs | Conditional B=2..6 row-preserving projection/head verification candidates |
| `crates/kernels/src/elements.rs`, `elements.metal`, `attention.rs`, `attention.metal` | Decode/prefill shape-specific kernels | Only needed exact per-row verify transforms/attention and bounded scratch plumbing |
| new `crates/engine/src/mtp.rs`, `lib.rs`, `generate.rs` | No shared native-MTP product runner | Config, round transaction and opt-in generation after G3 |
| `crates/engine/examples/mtp_fixture_tokens.rs` | No standalone target-tokenizer fixture freezer | Build exact-length prompt files without loading the model; record tokenizer hash and encoded length |
| `crates/engine/src/chat.rs` | Pipelined plain chat, pending-token/cached-prefix lifecycle | Shared MTP runner and coherent fallback/history/reset/cancellation |
| `crates/cli/src/args.rs`, `main.rs`, `chat.rs`, `serve.rs`; `crates/server/src/worker.rs` | Existing plain CLI/resident model worker | Opt-in config into the same engine runner; no duplicate model or new web settings |
| focused new `native_mtp_*` engine/kernel tests | Existing golden test can skip on missing scratch files | Durable independent fixtures, mandatory selected-path and mutation checks |
| this spec's future `evidence/` and `results.md` | No runtime evidence produced here | Frozen fixtures, provenance, cost gates, raw pairs, negative results and final decision |

No on-disk runtime/cache format changes. Evidence is UTF-8 text/JSON/CSV and
bounded binary fixtures with schema, dtype and hashes; model weights stay in
their current home directories. No files in `reference/` are changed.

## Risks and fallbacks

- Native/target quantization mismatch or assistant precision can reduce
  acceptance. Validate the actual pairing; verification preserves correctness,
  but cannot rescue poor speed. Stop rather than replace the checkpoint.
- Existing verifier near-tie drift can alter output and later cached state.
  Enforce exact target-state gates before accepting throughput. No widening
  tolerance or sequential recheck omitted from costs.
- B-row register pressure may erase weight reuse. Benchmark real shapes,
  actual selected kernels, all-row head and full rounds. A synthetic gain is
  insufficient; variant limits bound investigation cost.
- Ring writes may overwrite keys needed by an earlier row; reserve bounded
  slack and test repeated rejections around growth/wrap, not only one rollback.
- Submitted work/output failures can corrupt next-turn state. Retire GPU
  work, preserve the delivered prefix or invalidate the cache, and verify the
  next turn against a fresh prefix replay.
- Common tiny replies may not amortize setup. Use short-budget fallback and
  report it. Fallback does not count as a successful +30% long-context cell.
- Memory fields undercount different allocations. Use an inventory plus OS
  observations; unexplained low footprint is not headroom.

## Requirement -> tasks

| Requirement | Tasks |
|---|---|
| R1 | T0a, T0b1, T0b2, T1a, T1b, T2 |
| R2 | T2, T3, T7, T8, T9, T10, T15 |
| R10 | T24-T30 |
| R3 | T4, T9, T10, T13, T14, T15 |
| R4 | T4, T5, T6, T7, T8, T9 |
| R5 | T0a, T0b1, T0b2, T2, T3, T6, T9, T11, T16 |
| R6 | T0a, T0b1, T0b2, T4, T6, T9, T11, T16 |
| R7 | T10, T12, T13, T14, T15 |
| R8 | every future task; final evidence T16 |
| R9 | T17-T19 |
| R10 | T24-T30 |

Dependencies: T0a -> T0b1 -> (T0b2 and T1a) -> T1b -> T2/T3 -> G1 decision -> T4 -> T5 -> T6 ->
conditional T7/T8 -> T9 -> G2 decision -> T10 -> T11/G3 -> T12 -> T13 ->
T14 -> T15 -> T16/G4. T7/T8 are omitted only with recorded proof that the
existing target route already meets both exactness and cost requirements.
Here T7 means T7a-T7c, T8 means T8a-T8b, and T14 means T14a-T14b. T1a is
CPU-only and may overlap T0b2; T1b begins after both are complete.
Implement and commit one checklist item at a time.

For the reopened task, run T17 before T18, then T19. T18 may be split into
separate spec tasks if the trace identifies independent target and assistant
faults. T12-T16 stay waived until T17-T19 pass.
