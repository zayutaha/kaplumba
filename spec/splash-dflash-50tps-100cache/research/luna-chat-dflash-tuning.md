# Luna research: DFlash tuning for pure conversational chat

**Date:** 2026-10-31  
**Target:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS` with
`incoai/Qwen3.8-Flash-Next-DFlash2` on an Apple M4 Pro 20-core GPU  
**Question:** how draft length, sampling, and adaptive verification affect
single-user conversational decode, with a target of 50 tok/s.

## Executive conclusion

1. The current Splash DFlash ABI is an eight-row contract: one anchor plus
   seven proposal tokens. The native Metal target decode path accepts row
   counts only in multiples of eight. Therefore, changing the *logical* K from
   7 to 3--6 does not automatically turn the target GEMMs into smaller GEMMs;
   the current implementation still computes padded eight-row tiles. In the
   present implementation, K=7 is the right default when the extra rows do not
   add cache or scheduling cost. A real K sweep requires separate row-aware
   kernels or a measured `verify_rows` policy, not just a selector constant.

2. With the supplied pure-chat acceptance rate \(\alpha\approx0.544\), the
   expected emitted tokens per speculative cycle are only about 2.00, 2.09,
   2.14, 2.16, and 2.18 for K=3, 4, 5, 6, and 7. K=7 is only 8.8% better
   than K=3 under this acceptance model. If the reported 261 ms is a complete
   round time, the resulting ceiling is approximately 7.7--8.3 tok/s. K
   tuning cannot convert a 261 ms round into 50 tok/s; a 50 tok/s run needs
   roughly 40--44 ms per round at this acceptance rate.

3. For maximum acceptance, use greedy decoding, no penalties, and suppress
   reasoning through the chat-template/API switch. For non-deterministic chat,
   start with temperature 0.5, top-k 16 or 20, top-p 0.90--0.95, min-p 0,
   presence/frequency penalties 0, repetition penalty 1, and
   `reasoning_effort=none` or `enable_thinking=false`. A presence penalty of
   1.5 may be a useful Qwen style default, but it is not an acceptance-maximizing
   setting and should not be used for the speed baseline.

4. Dynamic verification is worthwhile, but the controller should maximize
   measured `expected emitted tokens / complete cycle time`, using position-wise
   survival and cache readiness. A raw moving average of accepted/drafted
   tokens is insufficient. For the current padded ABI, dynamic logical rows
   (`verify_rows auto`) are preferable to pretending that K changed the GEMM
   shape. If a future implementation makes K physically variable, use K=3--4
   at low survival and K=6--7 only when the marginal verification cost is small
   enough to pay for the extra accepted-prefix probability.

## Evidence boundary

The repository contains several different benchmark states. They must not be
merged into one claim:

| Evidence | What it establishes | How it is used here |
|---|---|---|
| `evidence/t4-target-scoring.md` | The verify gate is operational; one high-entropy alphabet test measured 44 accepted out of 107 drafted (41.12%). | Correctness/telemetry only, not a chat acceptance baseline. |
| `evidence/live-coding-results.md` | A later live M4 Pro coding run averaged 11.91 tok/s and 78.71% compute-ready hits, with 15,215 predictor-late events. | Proof that cache/prefetch and wall time can dominate; not a pure-chat result. |
| `implementation_notes.md` T7 | A peak of 43.01 tok/s was observed when draft tokens were accepted. | A useful upper-side diagnostic, not a sustained acceptance receipt. |
| `evidence/t5-performance-receipts.md` | Historical 117--122 tok/s receipts under the older benchmark harness. | Do not use as proof of current pure-conversation performance without reproducing the exact binary and workload. |
| User report | Pure conversational chat is about 54.4% draft-token acceptance and some current two-token batches take about 261 ms. | Primary input for the calculations below; round boundary must be confirmed by instrumentation. |

The 261 ms arithmetic below assumes it is the full wall time from draft start
through target verification, acceptance, state advance, and emission. If it is
only a target subphase or a batch time measured over two accepted proposals,
recompute the table from complete-cycle timings.

## 1. What K means for DFlash

DFlash is block-parallel rather than an autoregressive draft loop: the draft
model predicts a masked block in one non-causal forward pass, conditioned on
target hidden features. The published DFlash analysis models a cycle as

\[
  L_K = \frac{T_{draft}(K)+T_{verify}(K)}{\tau_K},
\]

where \(\tau_K\) includes the target's bonus/correction token. For a DFlash
block, draft latency is expected to be much less sensitive to moderate K than
an autoregressive drafter's latency, but target verification and memory/cache
work need not be. The DFlash paper also reports that a model trained at a
larger block size can generalize down to a smaller inference block more safely
than the reverse direction. The installed checkpoint is trained for the
eight-row contract, so K=3--7 is a suffix of the trained block; K>7 is not an
ABI-safe assumption.

Primary references: [DFlash paper](https://arxiv.org/abs/2602.06036),
[vLLM DFlash description](https://github.com/vllm-project/speculators/blob/main/docs/user_guide/algorithms/dflash.md),
and [NVIDIA's DFlash2 training/inference guide](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dflash-speculative-decoding).

For the current pure-chat question, distinguish three quantities:

- **Draft block size:** how many masked positions the DFlash network computes.
- **Proposal K:** how many proposal positions are eligible for acceptance.
- **Physical verify rows:** how many rows the target kernels actually execute.

They are equal only in an implementation deliberately designed that way. In
the current Splash source they are not independently tunable.

## 2. Metal/GEMM implications in the current Splash source

The source checkout used for the Splash evidence has these compile-time
contracts:

- `SPLASH_DRAFT_QUERY_ROWS = 8`;
- `SPLASH_DRAFT_PROPOSAL_TOKENS = 7`;
- `SPLASH_TARGET_VERIFY_ROWS = 8`;
- maximum batch width 4.

This is visible in `/private/tmp/splash-ideal99-50tps/runtime/metal/abi/ExecutionGeometry.h:5-16`
and duplicated in
`/private/tmp/splash-ideal99-50tps/runtime/model/Model.hpp:583-617`, including
the static assertion that query rows equal proposal tokens plus the anchor.

The host linear planner rejects a decode workload unless its row count is a
multiple of eight and constructs `lanes * 8` rows
(`/private/tmp/splash-ideal99-50tps/runtime/ops/Linear.cpp:19-37`). The staged
Metal tile is also explicitly 8, 16, or 32 rows
(`/private/tmp/splash-ideal99-50tps/runtime/ops/LinearGguf.cpp:22-26`). On the
M4/Apple9 path, this means a one-request target projection is naturally an
eight-row decode tile; K=3, 4, 5, and 6 do not automatically select a smaller
GEMM.

Splash's existing logical row selector is still useful. `DraftSelector` accepts
per-lane maximum rows and scores candidate row counts using measured costs
(`/private/tmp/splash-ideal99-50tps/runtime/ops/DraftSelector.cpp:95-128`). The
engine documentation says the same thing operationally: rows after a lane's
chosen verify budget still run the target's fixed-width layers, but verified MoE
routing is suppressed for those rows
(`/private/tmp/splash-ideal99-50tps/DEVELOPMENT.md:1938-1981`). Thus:

- dense projections, attention, normalization, and other fixed-width work are
  mostly unchanged by a logical K reduction;
- MoE router/expert work can fall when suffix rows are not logically verified;
- expert I/O, cache pollution, and route grouping can fall substantially if the
  omitted rows would have required cold experts;
- the exact gain depends on whether rows share expert tiles and on whether the
  target is compute-bound, bandwidth-bound, or waiting for SSD reads.

The local Splash documentation gives a useful scale: a Qwen3.8-Flash-Next
one-lane cycle routes about 43 experts per layer when all eight rows are used,
but about 17 with two rows
(`/private/tmp/splash-ideal99-50tps/DEVELOPMENT.md:1944-1949`). This is why
logical row budgeting can help the MoE target even when the dense Metal GEMM is
still padded.

### What a true K sweep would require

To claim that K=3 is a smaller verification GEMM than K=7, Splash would need to
do all of the following and benchmark them on the M4 Pro:

1. make proposal/target row counts runtime values rather than compile-time 7/8;
2. provide valid attention, GDN, embedding, sampling, KV, and MoE buffer
   extents for K+1 rows;
3. add M4-compatible Metal kernels for the resulting row shapes, or prove that
   padded kernels have the same cost and preserve exact numerical behavior;
4. keep DFlash's anchor/proposal alignment and exact rejection correction;
5. measure the entire cycle, including expert prefetch and state rollback, not
   only one GEMM dispatch.

The expected shape behavior is step-like, not linear. An 8-row tile may make
K=3 through K=7 nearly equal in dense GEMM time, while a MoE/SSD stage can vary
with the number of logically verified routes. Therefore the implementation
must record a cost table rather than extrapolate from K=7.

## 3. Acceptance math at the reported 54.4%

Let (A_i) mean that proposal position (i) survives after all earlier
positions survived. The correct general estimator is the position-wise
conditional survival:

\[
  s_i = P(A_i \mid A_1,\ldots,A_{i-1}),
  \qquad
  \tau_K = 1 + \sum_{i=1}^{K}\prod_{j=1}^{i}s_j.
\]

The leading 1 is the target bonus/correction token. A single aggregate
`accepted / drafted = 0.544` is only a first approximation. If survival is
roughly stationary, (s_i=\alpha=0.544), then

\[
  \tau_K = 1 + \alpha + \alpha^2 + \cdots + \alpha^K
          = 1 + \frac{\alpha(1-\alpha^K)}{1-\alpha}.
\]

| K proposals | Expected accepted proposals | Expected emitted tokens \(\tau_K\) | Gain over K=3 |
|---:|---:|---:|---:|
| 3 | 1.0009 | 2.0009 | 0.0% |
| 4 | 1.0885 | 2.0885 | 4.4% |
| 5 | 1.1361 | 2.1361 | 6.8% |
| 6 | 1.1621 | 2.1621 | 8.1% |
| 7 | 1.1762 | 2.1762 | 8.8% |

If a complete cycle really costs 261 ms, the implied throughput is:

| K | Cycle time assumption | Implied throughput |
|---:|---:|---:|
| 3 | 261 ms | 7.67 tok/s |
| 4 | 261 ms | 8.00 tok/s |
| 5 | 261 ms | 8.18 tok/s |
| 6 | 261 ms | 8.28 tok/s |
| 7 | 261 ms | 8.34 tok/s |

At 50 tok/s, a cycle may consume at most (20\tau_K) ms:

| K | Maximum cycle time for 50 tok/s |
|---:|---:|
| 3 | 40.02 ms |
| 4 | 41.77 ms |
| 5 | 42.72 ms |
| 6 | 43.24 ms |
| 7 | 43.52 ms |

The immediate performance task is therefore to explain the approximately
218 ms gap between the 261 ms observation and the 43.5 ms K=7 budget. Likely
contributors are expert misses/late prefetch, command submission or host
synchronization, target MoE work for discarded rows, and possibly a timing
boundary that includes more than one cycle. K adaptation is second-order until
that gap is removed.

### Break-even cost for increasing K

For two candidate lengths, K+1 is better only when

\[
  \frac{T_{K+1}}{T_K} < \frac{\tau_{K+1}}{\tau_K}.
\]

At \(\alpha=0.544\), the maximum additional complete-cycle cost that still
justifies one more proposal is:

| Change | Required \(\tau\) gain | K+1 may cost at most |
|---|---:|---:|
| 3 → 4 | 4.38% | 4.38% more |
| 4 → 5 | 2.28% | 2.28% more |
| 5 → 6 | 1.21% | 1.21% more |
| 6 → 7 | 0.65% | 0.65% more |

This strongly favors K=7 only when the physical verification cost is flat or
nearly flat. If true variable-row kernels add even 1--2% for the last row, K=6
or K=5 can win at 54.4% acceptance. At higher acceptance the case for large K
gets stronger: the K=6→7 break-even cost is 2.69% at α=0.70 and 5.31% at
α=0.80. At lower acceptance it becomes very strict: 0.39% at α=0.50 and
0.10% at α=0.40.

## 4. Sampling settings for pure conversational chat

### Exactness constraint

Sampling changes must remain on the exact verifier path. For a sampled proposal,
the acceptance probability is based on the target probability (p) and draft
probability (q):

\[
  P(\text{accept proposal }x)=\min(1,p(x)/q(x)).
\]

On rejection, the target residual \(\max(0,p-q)\) is sampled. This preserves
the target distribution but does not make acceptance independent of sampling
settings. Increasing temperature generally spreads both distributions and makes
draft/target disagreement more visible; penalties and different truncation
rules can further separate (p) and (q).

The local Splash implementation explicitly applies penalties and truncation to
the target's verified rows and keeps sampled speculative decoding exact
(`/private/tmp/splash-ideal99-50tps/DEVELOPMENT.md:1089-1125`). The DFlash2 guide
uses temperature 1.0, top-p 0.95, top-k 20 for its quoted evaluation baseline;
that is a compatibility baseline, not a claim that it maximizes acceptance.

### Recommended profiles

| Profile | Temperature | Top-k | Top-p | Min-p | Presence / frequency | Repetition | Reasoning |
|---|---:|---:|---:|---:|---:|---:|---|
| Maximum acceptance / throughput | 0 | 1 or greedy | 1 | 0 | 0 / 0 | 1 | Off |
| Fast conversational default | 0.5 | 16 (also test 20) | 0.90 | 0 | 0 / 0 | 1 | Off |
| More varied but still fast | 0.7 | 20 | 0.90--0.95 | 0 | 0 / 0 | 1 | Off |
| Quality/reference baseline | 1.0 | 20 | 0.95 | 0 | 0 / 0 | 1 | Off |
| Qwen non-thinking style baseline | 1.0 | 20 | 0.95 | 0 | 1.5 / 0 | 1 | Off |

Interpretation:

- **Temperature:** T=0 is the acceptance ceiling for greedy agreement. For
  sampled chat, 0.4--0.6 is the first practical point to test. T=0.7 is a
  quality/variety compromise; T=1.0 is useful as a reference but should not be
  expected to maximize acceptance.
- **Top-k:** the DFlash selector retains 16 candidate tokens per position in
  the current Metal code. Top-k 16 keeps the target's truncation close to the
  draft candidate support; top-k 20 is the published DFlash2-compatible
  baseline and should remain in the A/B matrix. Do not assume that top-k 16 is
  universally better without measuring output quality and acceptance.
- **Top-p:** 0.90 is a good acceptance-oriented starting point; 0.95 is the
  quality/reference point. Lowering top-p can increase concentration, but it
  can also remove tokens that the draft proposes, so the relationship is not
  monotone.
- **Min-p:** leave at 0 initially. Sweep 0.02 and 0.05 only after the
  temperature/top-k/top-p choice is fixed. Min-p can remove low-probability
  draft candidates and reduce acceptance even while making the output look
  sharper.
- **Presence/frequency penalties:** use zero for the speed baseline. Splash's
  normal Qwen recommendation of presence 1.5 is a repetition/style control,
  not a speculation control. It changes the target logits as the answer grows
  and can reduce draft/target alignment, especially in greetings and short
  answers where the same words recur. Add it back only if the quality/style
  requirement needs it, and measure it as a separate profile.
- **Repetition penalty:** keep at 1 for the acceptance benchmark. It rewrites
  prompt and output history and can change both the route and the distribution.

### Reasoning suppression

For standard Q&A, greetings, and explanations whose goal is a direct answer,
disable reasoning at the chat-template/API layer:

```json
{
  "reasoning_effort": "none"
}
```

or, where the template supports it:

```json
{
  "chat_template_kwargs": {"enable_thinking": false}
}
```

Splash documents that `reasoning_effort=none` reaches Qwen templates as
`enable_thinking=false` (`/private/tmp/splash-ideal99-50tps/DEVELOPMENT.md:748-758`).
This is preferable to a long system prompt because it removes the template's
reasoning branch rather than adding more natural-language context. If the
client cannot set the switch, use a short fallback system instruction such as
“Answer directly; do not emit a `<think>` block or hidden step-by-step
reasoning.” Treat that fallback as a different prompt class and measure it
separately. A prompt instruction cannot override a template that always reasons.

## 5. Should K scale dynamically?

### Recommendation

Yes, but adapt the *verification budget* to expected value and measured cost;
do not map `acceptance_rate < X` directly to K without accounting for physical
row padding, cache state, and position-wise survival.

The published batching study reaches the same qualitative conclusion: optimal
speculation length depends on batch size and hardware, and larger batches tend
to prefer shorter speculation because verification becomes compute-bound
([batch/speculation study](https://arxiv.org/abs/2310.18813)). This is relevant
to Splash even in a nominally single-user server because the native engine has
batch width up to four and because target rows share Metal tiles and MoE expert
work.

### Controller inputs

Maintain separate estimates for each `(reasoning mode, physical batch width,
cache regime)`:

1. `reached[i]`: cycles whose accepted prefix reached proposal position i;
2. `accepted[i]`: those cycles accepting position i;
3. a smoothed conditional survival
   \(s_i=(accepted[i]+0.5)/(reached[i]+1)\);
4. median and p90 complete-cycle time for each physical verification choice;
5. compute-ready hit rate, predictor-late rate, demand-read bytes, and draft
   time.

Then calculate

\[
  \widehat{\tau}_K=1+\sum_{i=1}^{K}\prod_{j=1}^{i}\widehat{s}_j,
  \qquad
  score(K)=\widehat{\tau}_K / \operatorname{median}(T_{cycle,K}).
\]

Choose the K with the largest score only if it beats the current K by a
margin, for example 3%, and hold the choice for at least 16 cycles. Update the
estimates every 32--64 cycles. Change K by at most one per decision. This
prevents a single topic transition or a single late SSD read from causing
oscillation.

### Practical policy before a true variable-row implementation

The current source already has most of this design: it records per-position
draft confidence, models conditional acceptance, and chooses verify rows over
measured cycle cost (`DraftSelector::addVerifyRows` and the `VerifyBudget`
described in `DEVELOPMENT.md:1955-1976`). Prefer improving/calibrating that
path over introducing a second raw acceptance-rate controller.

For the fixed eight-row GEMM ABI:

- keep the DFlash block at its native seven proposals for lookahead and route
  prediction;
- use `verify_rows auto` to omit low-survival MoE suffix work when it is
  beneficial;
- keep `verify_rows all` as the correctness/performance control arm;
- include cache readiness in the row cost, because a row that triggers SSD
  demand is not equivalent to a row whose experts are resident;
- only expose a user-visible K=3--6 if it changes target work or reduces the
  amount of draft/prefetch work enough to show a complete-cycle win.

For a future physically variable K implementation, an initial conservative
policy for pure chat is:

| Recent conditional acceptance | Initial K | Rationale |
|---:|---:|---|
| < 0.45 | 3 | Marginal later-prefix survival is too small; avoid speculative/cache waste. |
| 0.45--0.60 | 4 or 5 | This is the reported 0.544 regime; K=7 wins only if added cost is nearly zero. |
| 0.60--0.70 | 5 or 6 | Later positions begin to pay for modest extra verification cost. |
| > 0.70 | 6 or 7 | Long accepted prefixes justify the full native block. |

These are starting bands, not acceptance criteria. The score formula and
interleaved measurements must be authoritative. In particular, if all K values
are padded to the same eight-row target tile, choose K=7 even at 0.544 unless
the extra candidate routes/prefetches measurably hurt the cycle.

### Cache/prefetch interaction

Longer K has two competing effects:

- it gives the expert predictor more future route information and more time to
  stage cold experts;
- it can admit more unused expert reads, evict useful residents, and increase
  host/SSD coordination work when the first mismatch is early.

The live coding receipt's 78.71% compute-ready hit rate and 15,215
predictor-late events show that cache readiness is not a theoretical detail.
The controller must therefore log `K`, accepted-prefix length, predictor-late
events, useful/unused prefetch bytes, and cycle wall time together. A K that
raises acceptance but lowers compute-ready hits can lose end-to-end.

## 6. Measurement plan that can answer K=3..7

Do not infer K performance from accepted-token counts alone. Run an interleaved
ABBA-style matrix on one M4 Pro with one model process:

### Fixed workload

- five prompt classes: greeting, factual Q&A, explanation, short instruction,
  and multi-turn continuation;
- at least 20 prompts per class, each with 128 generated tokens where EOS does
  not end the sample early;
- same prompt/tokenization, seed, reasoning mode, cache directory, and expert
  arena for every arm;
- warmup excluded; alternate K arms rather than running all K values in blocks;
- sampled and greedy profiles measured separately.

### K arms

For each K in 3, 4, 5, 6, 7, record:

- complete-cycle wall time, draft time, target verify time, sampling/rollback
  time, and host wait time;
- physical Metal row shape and every relevant kernel name;
- accepted-prefix histogram and position-wise (s_i);
- drafted, accepted, emitted, and bonus/correction token counts;
- target expert routes, compute-ready hits, late misses, cold misses, useful
  prefetch bytes, and unused prefetch bytes;
- median, p90, and p99 cycle time plus end-to-end tok/s;
- exact greedy output parity, or distribution-equivalence statistics for
  sampled mode.

The decisive comparison is

\[
  \operatorname{tok/s}_K =
  \frac{\text{emitted tokens}}{\text{complete cycle wall time}},
\]

not `accepted / drafted` and not one isolated GEMM timestamp. Require a clear
win over the current arm larger than the observed run-to-run spread before
changing the default.

### Sampling sweep

Use a staged sweep to keep the experiment manageable:

1. Fix penalties at zero, reasoning off, top-k 16, top-p 0.95, min-p 0; sweep
   temperature 0, 0.35, 0.5, 0.7, 1.0.
2. At the best quality/speed temperature, sweep top-k 8, 16, 20 and top-p
   0.80, 0.90, 0.95.
3. Sweep min-p 0, 0.02, 0.05 and presence penalty 0, 0.25, 1.5 as separate
   factors. Do not mix a penalty change into the primary K comparison.

Report both acceptance and output-quality review. A higher acceptance rate is
not a license to silently change the requested distribution; sampled
speculation must remain exact and greedy output must remain verify-identical.

## Configuration recommendation

For the first pure-chat 50 tok/s attempt, use:

```text
reasoning_effort = none
temperature      = 0.5
top_k            = 16       # A/B against 20
top_p            = 0.90     # A/B against 0.95
min_p            = 0.0
presence_penalty = 0.0
frequency_penalty= 0.0
repetition_penalty = 1.0
DFlash block     = native 8 rows / 7 proposals
verification     = verify_rows auto
```

Use `temperature=0`, greedy, and zero penalties as the maximum-acceptance
control. Use the server's published `temperature=1, top_k=20, top_p=0.95`
configuration as the quality/reference control. Do not claim 50 tok/s until
the complete-cycle median is at most about 43.5 ms at the observed 54.4%
acceptance, with a sustained 128-token window and cache/prefetch telemetry.

## References

- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)
- [vLLM Speculators DFlash guide](https://github.com/vllm-project/speculators/blob/main/docs/user_guide/algorithms/dflash.md)
- [NVIDIA NeMo DFlash2 guide](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dflash-speculative-decoding)
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [The Synergy of Speculative Decoding and Batching in Serving LLMs](https://arxiv.org/abs/2310.18813)
- Local exact-sampling notes: `spec/dflash-sampling/spec.md` and
  `spec/dflash-sampling/implementation_notes.md`.
- Local Splash implementation contract:
  `/private/tmp/splash-ideal99-50tps/runtime/metal/abi/ExecutionGeometry.h`,
  `/private/tmp/splash-ideal99-50tps/runtime/model/Model.hpp`,
  `/private/tmp/splash-ideal99-50tps/runtime/ops/Linear.cpp`, and
  `/private/tmp/splash-ideal99-50tps/runtime/ops/DraftSelector.cpp`.
