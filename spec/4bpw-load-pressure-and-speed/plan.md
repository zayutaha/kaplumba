# Technical plan

Implementation was authorized by the user on 2026-10-22. Execute one task at a
time in `tasks.md`, preserve the user's pre-existing working tree, and update
the task and handover records before each task commit. Read the fresh evidence
and limits in [implementation_notes.md](implementation_notes.md) before T1.

## Architecture and data flow

Current interactive startup:

```text
bare TTY --model / --chat
  -> chat=true -> load_from_dir_with_force_load(..., true)
  -> engine GPU lock
  -> inspect_model_dir
       manifest identity cache or full hashes + deterministic payload probes
  -> admission estimate for the configured context, warning/continue
  -> shared read-only shard mmap; small copied arena
  -> mlock selected merged trellis page ranges, including K8 head
  -> per-tensor no-copy Metal views; construct 60 layers and initial KV
  -> residency set excludes full embedding view
  -> prefill/decode/pipelined warmups and cache resets
  -> ready; subsequent prefill grows fixed-bound scratch and KV
```

The intended architecture retains this numerical/residency path. Add accurate
startup/lifecycle observations outside timed token work, eliminate only measured
avoidable demand, and qualify speed experiments after the memory state is
understood. Warning-and-continue remains the interactive policy. An insufficient
memory verdict must describe the unmet target rather than silently changing
the user-selected configuration.

## 1. Freeze the comparison and measure demand

Build a fresh baseline from a frozen source snapshot in its own target directory.
The supplied diagnostic binary was copied from the existing release target; its
hash is archived, but its correspondence to every dirty source file was not
established. Never treat that binary as a reproducible future source build.

Record physical RAM, OS/SDK/toolchain, checkpoint manifest, all applicable env
flags, actual context and token counts, desktop memory state, pipeline IDs, and
binary/source hashes. Do not alter OS settings, close desktop applications, or
reset global caches to manufacture a passing primary run. A cold-cache claim
requires demonstrated coldness; a new process alone is not a cold file cache.

Extend the existing placement census with a typed working-set breakdown rather
than relabeling arena bytes as model memory:

```text
mapped_hot_unique_page_bytes    # union over selected hot file pages
locked_hot_unique_page_bytes   # successful subset, not another allocation
failed_hot_page_bytes
arena_owned_bytes              # copied physical backing, counted once
other_owned_model_bytes        # signs/norms/fixed CPU/device state
kv_owned_bytes / kv_transition_peak_bytes
scratch_owned_bytes / scratch_transition_peak_bytes
cold_mapped_bytes              # address-space description, not hot demand
metal_registered_bytes         # registration/alias ledger, not added again
```

Backing identity and byte intervals must deduplicate cloned buffers and rounded
page overlap. A mapped view and its POSIX lock and Metal residency registration
refer to the same backing. Keep logical allocation, required physical working
set, and observed OS accounting as distinct quantities. Include failed lock
ranges in required demand even when they are missing from successful-lock totals.

Use public, installed SDK definitions in external diagnostic helpers for
`host_statistics64`, `proc_pid_rusage`, and, if necessary, `task_info`. Do not
guess a Rust `task_vm_info` layout. OS tools and an external sampler are adequate
for qualification; no new always-on process sampler is required in the engine.

Repair obsolete memory tests before trusting their results. In particular,
`probe_shared_weights_footprint.rs` currently never asserts its global wire
counter and its sabotage branch panics because the flag is present. Its
`mapped file` parser can also return zero when it recognizes no line. That is
not proof of unwired Metal execution. Ignored `weight_residency.rs` assertions
also describe an older arena-resident layer/head policy. Update those
checkpoint-backed expectations to the current mapped/locked path, including an
exact registered-bytes assertion that fails if the sparse embedding enters GPU
residency. Keep the synthetic `no_copy_view` boundary test as the actual guard
against wrapping an entire shard in a Metal resource.

## 2. Correct supply interpretation and warnings

`host_memory_snapshot()` currently adds textual `Pages free`, `Pages inactive`,
and `Pages purgeable`; inactive pages are not all clean, purgeable pages are not
an independent partition, and active clean file pages can also be reclaimable.
Return raw classes and defensible supply bounds/uncertainty. Cross-check the
installed implementation before changing a formula:

- Mach `free_count` already includes speculative pages.
- Apple's `vm_stat` subtracts speculative pages when printing `Pages free`.
- Mach file-backed counts describe pageable external pages; they must not be
  added to inactive pages as independent pools.

Primary source details and links are in the notes. Do not transfer a formula
between `vm_stat` text and Mach counters without accounting for that difference.
Neither a generous upper bound nor “20% headroom” guarantees green pressure.

Calibrate startup demand and the requested-context forecast separately. The
existing estimate adds a fixed 1 GiB driver/scratch allowance and 20% of total
physical RAM to weights and KV transition peak. It predicts 24,933,226,792 B at
20k, and 26,063,660,092 B at 32k; the latter exceeds the whole 24 GiB machine
before considering its available supply. Keep reserves explicit and compare
measured peaks with predictions. Do not merely lower a guard constant until a
benchmark is admitted.

Warnings should state the requested context, estimated demand and uncertainty,
and actual locking shortfall. The CLI must continue loading when requested,
including partial locking on real OS failure, while clearly marking that state
as outside successful memory qualification. Preserve the server/one-shot
callers' existing policy unless a separately specified change is needed.

## 3. Reduce avoidable memory in bounded steps

### Cold data and verification

The shared mmap, tensor-rounded Metal views, sparse embedding row staging, and
embedding residency exclusion are already implemented. Add a real-loader audit
that they remain effective through warmup and first execution. The new census
must catch full-shard/full-embedding GPU exposure and unreported realignment
copies. Do not reintroduce whole-table `useResource`/residency for CPU staging.

Cold manifest verification streams through an 8 MiB buffer today; it does not
allocate a model-sized `Vec`. Hash reads request macOS `F_NOCACHE` after the
T5 A/B showed a faster full verification and slightly lower file-page peak on
the checkpoint. Cache-hit verification remains metadata-only and hashes zero
payload bytes. Keep all digests, deterministic probes, identity checks,
validation order/security properties and failure detection. These timings came
from a warm-cache, hard-linked checkpoint; they do not represent a cold-cache
first-load result.

Measure temporary pipeline/compiler/metadata lifetime before changing it. The
model-free warm-cache probe built 267 PSOs with approximately 21 MB charged
footprint, with and without an outer autorelease pool. That does not explain a
multi-GiB loading shortage. Existing command-buffer creation already uses a
local autorelease pool. Cold compiler-service peak remains unmeasured; observe
it before creating a pipeline-lifetime task. Never move compilation into decode.

### Scratch liveness

The current 1024-row forward scratch owns 476,401,432 B. Establish a complete
read/write/in-flight liveness table first. Two bounded experiments are:

1. Alias `attn_pass_state` with `raw` when the attention state fits in the raw
   accumulator allocation. Confirm the per-layer lifetime: Q/K/V linears finish
   before attention state writes; the pass chain consumes its state before the
   post-attention/MLP linears reuse raw. Keep tracked Metal hazards, preserve a
   distinct allocation when shapes do not fit, and count aliased buffers once.
   The Gxma 1024-row state buffer is 67,371,008 B; that is the maximum potential
   saving. Compare the production multi-pass attention result bit-for-bit after
   a raw write before and after the pass chain.
2. Let `gated_gelu` produce the activation in a dead gate/up allocation only
   after proving its per-element read/write contract. The declared maximum
   saving is 44,040,192 B. Preserve the checkpoint's distinct gate/up transforms.

These are upper bounds from buffer sizes, not measured savings or two unrelated
gains to assume additive. Even their combined ~106 MiB would be much smaller
than the locked weight floor. Update census deduplication when buffers alias.
Keep the 1024-row chunk; reducing it to make memory graphs improve must undergo
separate speed/exactness approval rather than hiding a pp/s regression.

### KV growth, reset, and failure

Bounded sliding history is already on by default for this model's supported
shape and saves 839,065,600 B compared with the legacy layout after 2k. Protect
that result; do not count it as a newly obtained saving.

At 20k the current estimator reports 2,478,265,600 B steady KV and
2,627,531,152 B transition peak. This is **149,265,552 B extra**, not an
entire-model doubling. Growth already migrates layers sequentially. Measure
actual allocation lifetimes and queue completion before changing growth.
Target only demonstrated old/new overlap, migration, or reset churn; no
preallocation of the full context at startup and no retained KV pool.

For all memory changes, cover lock failure, allocation failure, invalid input,
EOF/page boundaries, cancellation/EOS, output failure, reset, and unload. Clear
pending sparse-embedding/deferred state before releasing resources. A bounded
retry of `EAGAIN` may be considered only after a demonstrated transient resource
has been released; blind retries cannot solve an over-capacity working set.

## 4. Decide whether the requested desktop envelope fits

For the primary checkpoint, use the following initial ledger. It needs actual
runtime corroboration; it is not an OS peak measurement:

| 20k component | Bytes | Interpretation |
|---|---:|---|
| Unique hot file pages | 16,059,351,040 | Required locked layer/head backing |
| Small copied arena | 18,503,396 | Logical payload; device page granularity adds overhead |
| KV | 2,478,265,600 | Existing default bounded-history geometry |
| Maximum forward scratch | 476,401,432 | Existing 1024-row bound |
| Subtotal | 19,032,521,468 | 17.73 GiB; excludes remaining model/driver overhead |
| RAM minus subtotal | 6,737,282,308 | 6.27 GiB for OS, desktop and remaining overhead |

Measure OS/other-app demand as a non-overlapping system budget, including
compression and other GPU clients. Per-process RSS totals are not that budget.
Apps merely remaining open does not make their future page accesses free.
State the observed workload and bounds, not a universal promise for every app
configuration. If measured avoidable demand cannot close the deficit, leave the
green-pressure target unmet and quantify it. Continue independent exact speed
research, without disguising a pressure-limited rate as a qualified baseline.

## 5. Rank speed work from the actual route

Capture unprofiled wall/CPU submission and coarse GPU command-buffer intervals
for the ordinary path first. Per-kernel attribution is a separate diagnostic.
`KAPLUMBA_GPU_PROFILE_DECODE` and decode-profile modes disable deferred sparse
embedding, so their submission behavior is not the default steady-state route.
Avoid a multi-GB Instruments capture; a prior recorder itself used ~5.6 GiB RSS.

| Priority | Candidate / metric | Existing evidence and bounded experiment | Rejection condition |
|---|---|---|---|
| 1 | Physical fit; load, TTFT, sustained tg/s | Eliminate evidenced cold exposure/transition demand, then remeasure both loading and long decode | Partial pins, warning pressure, or new paging still fails the memory target |
| 2 | Caller-specific command submission; TTFT/tg/s | Count effective limits/buffers first; interleave matched chat prefill caps, then separately test deferred decode caps | No route change, no critical-path saving, stale input/EOS work submitted, or increased memory |
| 3 | Existing K4 small-query tiles and SIMD row transforms; short TTFT/pp/s | Reuse opt-in candidates from `4bpw-long-context-ttft`; qualify rendered row boundaries and full model | Any bit mismatch; local gain that disappears in application A/B |
| 4 | Existing exact QKV/finalizer/transform grouping; tg/s | Requalify `4bpw-decode-15_8` opt-in route on actual SUH vectors and missing-V full layers | Unproved transform sharing, extra buffer costs, or no net whole-step gain |
| 5 | K4 long-query GEMM; pp/s | Profile K4 at 1k/2k/8k/16k/20k; test one exact tile/load-schedule change at a time with fixed staging | Compiler reassociation, register/occupancy regression, or no application benefit |
| 6 | Long-history attention; pp/s/tg/s | Profile full/sliding separately; preserve per-output reduction order and bounded online-softmax state | Changed raw/logit bits or growing scratch |
| 7 | Further decode instruction/resource scheduling; tg/s | Recover the actual affected-time budget and compiled-resource evidence before a new K4 variant | Limiter percentages alone, under-noise results, or failed fast-math identity |

Submission details that a future benchmark must verify:

- Ordinary `ChatSession::turn` calls `forward_buffer_into_vec`; its multi-token
  encoder currently inherits `KAPLUMBA_MAX_DISPATCHES_PER_BUFFER` (50 by
  default). It does not call the one-shot greedy prefill encoder in
  `generate.rs`.
- One-shot greedy generation explicitly selects
  `KAPLUMBA_PREFILL_MAX_DISPATCHES` (1024 by default). That override cannot be
  assumed to affect ordinary chat prefill.
- Steady sparse decode with a GPU-produced token enables deferred submission
  and overrides the requested decode cap with
  `DEFERRED_SPARSE_DISPATCHES_PER_BUFFER=500`. The first/profiled step differs.
- Count buffers/dispatches actually used, not comments' old estimates. Do not
  increase batching indiscriminately: earlier small-buffer rolling improved
  CPU/GPU overlap, while deferred work has its own resource-lifetime constraint.

The recent notes' 6.31% SIMD-row weighted synthetic result and 563–578 ms forced
short-turn diagnostics are leads, not an accepted gain. The T13 full-checkpoint
prefill comparison subsequently found 176,844 of 262,144 vocabulary logits
changed when the SIMD-row transform was enabled, while baseline A/A was exact.
This candidate violates the bit-for-bit requirement and must be removed before
further speed timing; its exact dirty patch and failing run are archived under
`evidence/t13/`. The existing 32x64 chat tile remains a separate candidate and
must not inherit the SIMD-row failure or be called fully qualified without its
own real-checkpoint logit comparison. Existing QKV forced screens also lack a
clean application qualification. The K3 REGPIPE prefill improvement and the
already enabled 8k attention crossover are not new K4 work.

T14 subsequently passed a full-checkpoint exactness comparison for the opt-in
fused-QKV route, including traced confirmation that the kernel dispatched.
Three forced release A/B/A pairs showed a 0.99% median decode gain with
0.18% baseline A/A range; prefill and TTFT differences were below 0.2%. The
decode signal is under the 5% retention threshold, so keep the route opt-in.
This forced low-headroom screen is diagnostic and does not qualify the route
for a default or close the memory gate. Raw logits, CLI logs and the comparator
failure check are in `evidence/t14/`.

Do not repeat rejected exact-MCG LUT, packed half2 arithmetic, activation-word
loads, private-storage duplicate, or known losing tile experiments without a
new falsifiable mechanism. Preserve the current compiler math contract: an
unchanged source expression can still acquire different output bits after
load scheduling. High instruction-limiter percentages are not ALU utilization
or evidence of removable time.

## 6. Qualification protocol

### T15 bounded K4 long-query experiment

Profile evidence from T9 already spans 1k–20k K4 prefills but is pressure-
limited. For the next single mechanism, compare the current K4 32x64/4SG tile
with the existing exact K4 64x64/8SG Direct-A tile (variant 12) at query counts
above 64. Its falsifiable claim is that loading one-use activation fragments
directly from the existing transformed-input buffer removes the fixed A staging
copy/barrier while preserving each projection's K traversal and MMA order.
Reuse current buffers only; no prompt-sized scratch, decoded-weight cache,
shader math changes, or runtime default change. Prior cache-distinct synthetic
Q33–51 probes showed 13.7–17.8% gains, but do not establish long-prompt benefit.

First compare full-model 1k-prefill logits/dispatch identity. Any mismatch or
fallback rejects the candidate before timing. If exact and selected, measure
same-binary forced A/B/A prefill at 1k and 2k; continue to 8k/16k/near-20k only
if the small-context signal clears max(5%, A/A spread). All measurements remain
diagnostic while forced memory acceptance fails. Do not add dispatcher/default
changes unless exactness and application speed qualify.

T15 result: the optimized full-model harness confirmed exact logits and route
IDs at all five lengths; tok/s gains were 11.04%, 10.41%, 9.57%, 8.84%, and
8.50%, with baseline A/A drift at or below 0.20%. The near-20k candidate left
57,819,136 B unlocked, so the mechanism remains test-only and no product route
or default changes. This completes the research decision; it does not pass the
physical-fit/lock gate. See `evidence/t15/summary.md`.

### T16 attention work budget before any shader edit

Profile one ordinary K4 decode step after a 19,872-token prefill using the
existing `KAPLUMBA_DECODE_PROFILE=kernel` path and zero warmup. The clean
single-step result attributed 8.572 ms (9.67%) to full attention and 6.515 ms
(7.35%) to sliding attention, 17.02% combined of 88.665 ms stamped kernel-own
time. The profiler wall/span is instrumentation-distorted, not an unprofiled
rate. No exact candidate was justified: the decode-flash alternative changes
summation order and its existing test accepts 5e-3 FP16 tolerance, which fails
the bit-identical-logit restriction; the measured single-pass attention
alternative is beneficial only at 64 keys and is 8.2x slower than split
attention at 1,024 keys; and previous M4 measurements found fewer split-KV
workgroups slower at long history. Keep both production attention paths
unchanged pending a new exact mechanism. The diagnostic labels distinguish
full and sliding layers from the checkpoint config without changing math or
routing. Prefill attention stays online-softmax O(L) and must never materialize
an O(L²) score matrix.

### T17 exact K4 decode candidate audit

Use the clean T16 attribution as the current work budget: down/up/gate
projections account for 43.545 ms (49.1% of stamped kernel-own time); q/o
projections account for another 14.102 ms. Do not start a kernel until one new
mechanism is identified for these measured shapes. Existing results close the
current candidates: SIMD-row changes 176,844 full-model logits; fused QKV is
bit-exact but only +0.99% decode; PV pipeline was +1.0% with overlapping A/B/A
noise; Direct-A is prefill-only and left 57,819,136 B of hot weights unlocked
on its 19,872-token candidate run. The exactness and hot-weight-lock
requirements therefore leave no decode candidate to promote. T17 records this
no-go unless fresh measurements produce a new falsifiable exact mechanism.

### T18 final integration and acceptance

No performance candidate remains eligible for production promotion: T14 fused
QKV is below the measured 5% threshold; T15 Direct-A fails hot-page pinning on
its 19,872-token run; T16 has no exact attention candidate; T17 finds no new
exact decode candidate. Preserve production routes and defaults, keep existing
experiments opt-in/test-only, and keep T16's labels diagnostic-only. Run the
focused admission/CLI regression suite and harness checks, then publish an
AC-by-AC verdict from recorded evidence. Force-load behavior is intentional,
but does not convert swap growth, pressure, or partial pinning into a memory
pass. Current verdict: AC1 fails (T9 swap-outs/6% pressure and a 293,856,316 B
20k peak deficit before reserve); AC2 is inconsistent (T9 observed one partial
hot-page lock, while T16's later baseline run locked all eligible pages); AC3's
backing/alias accounting and supply uncertainty are implemented, but a reliable
process footprint peak remains unmeasured; AC4 has no promoted speed change;
AC5's evidence and per-task commits are complete. Do not imply a speed or
memory fix where measurements do not support one.

Use the same frozen production route and exact weights in A and B. Fresh
processes are necessary for env settings cached in `OnceLock`; in-process
overrides must traverse the same production selector. Record actual dispatch
identity, effective caps, complete rendered prompt count, starting KV position,
and generated-token/forward counts. Restore the baseline after every failed
prototype before another experiment.

Tests before timing:

- Kernel/loader fixtures with nonzero offsets, guards, tails, adversarial values,
  first/last token IDs, per-layer shape differences, and allocation/lock failures.
- Raw FP32 and materialized FP16 equality; then every sampler-input row and all
  IDs for greedy and shipped sampled settings with fixed seeds. Compare more
  than decoded text. Include long history and reset/continuation cases.
- Deliberate selected-shader, route, alias-offset/lifetime, and report/parser
  mutations as appropriate. A forced panic on a sabotage flag is insufficient;
  the normal assertion must detect the changed behavior/data. Record the actual
  failing message, restore, and rerun before claiming coverage.

Application measurements:

| Workload | Measurement |
|---|---|
| Cold/warm load -> ready -> unload | 100 ms or better raw OS sampling, phase markers, pin ledger, OS process accounting; loader time separate from TTFT |
| Short first/subsequent turn | Real CLI chat/TTY first-visible TTFT, rendered rows near 8/16/24/32/64 boundaries, with empty and 8k/16k/near-20k history |
| Cold prompts 1k/2k/8k/16k | Empty KV/prefix state; end-to-end pp/s and first-visible TTFT |
| Near 20k prompt | Reserve reply space explicitly, e.g. 19,872 total rendered prompt tokens + 128 generated slots; report exact actual counts |
| Decode at short/8k/16k/near-20k history | At least 128 generated tokens where the fixture permits; count completed forwards, EOS and any discarded lookahead correctly |
| Growth and lifecycle | Boundary-crossing and reset/cancel/EOS/output-failure loops; process exit releases wires and GPU lock |

For each proposed default, use at least ten valid interleaved pairs across two
independent sessions for its primary application workload, with A/A controls.
Characterize every context in the table with at least three interleaved pairs;
increase repetitions when spread prevents a conclusion. Report paired median,
range/MAD and 95% paired confidence interval. Accept only a positive interval
and a gain larger than A/A apparent-gain noise. Report all required regressions,
even where another metric improves. Do not sum overlapping candidate savings.

Memory qualification requires actual complete locks, normal pressure, and no
new swap activity under the user's forced-warning chat policy. Admission's
Boolean is diagnostic, not a substitute for physical evidence. Conversely, a
passed warning estimate does not waive failed locks or OS pressure. A noisy or
background-paging run is not silently discarded as a candidate success; retain
its exclusion and repeat against the matched control.

## Interfaces and persisted formats

Reuse `WeightPlacementCensus`, admission diagnostics, existing context override,
pipeline audit, and existing opt-in kernel selectors. New census fields should
be explicit about logical bytes, unique backing, and observations. Diagnostic
phase/counter output is opt-in except the existing concise load/warning report.
No per-token polling, dynamic autotuner, scheduler, checkpoint rewrite, or
persisted format is proposed. Temporary experimental selectors must be removed
or documented after a decision; unsupported shapes retain the qualified route.

## File/module touchpoints

| Path | Current behavior | Intended change if authorized and evidence warrants it |
|---|---|---|
| `crates/engine/src/weights.rs`, `crates/engine/src/model.rs` | Shared tensor views, hot-page locking, arena-only `TextWeights::resident_bytes` used by model allocation reports | Accurate unique backing census; use registered unique backing in model allocation reports; protect cold exclusion and full hot locks |
| `crates/engine/src/admission.rs`, `crates/engine/src/model.rs` | Admission sums vm_stat free, inactive, and purgeable counters; reports one requested-context peak; forced chat still requires successful host counters | Use parsed `top` unused supply for diagnostics; report independent vm_stat page classes without adding overlaps; report startup and requested-context peaks; forced interactive chat proceeds with a clear warning if host counters cannot be read |
| `crates/cli/src/main.rs` | Chat forces load; prints a partial placement summary | Print the full mapped/locked/copied/registered census and preserve interactive continuation |
| `crates/server/src/worker.rs` | Server worker loads through the non-forced `load_from_dir` path | Use the forced load path for interactive server chat, matching CLI behavior; memory estimates remain warnings |
| `crates/engine/src/repack_manifest.rs` | Cached identities, full/probe hashing with 8 MiB buffer | Only a demonstrated bounded read/cache improvement |
| `crates/engine/src/model.rs` | Fixed scratch, sparse staging, deferred decode, warmup | Phase observations, proven scratch aliases, actual submission reachability |
| `crates/engine/src/gpu_cache.rs` | Bounded history, sequential growth, old/new replacement | Preserve semantics; reduce only a measured lifetime/migration cost |
| `crates/engine/src/chat.rs`, `generate.rs` | Distinct chat and one-shot prefill/decode callers | Explicit matched submission experiments; correct route-specific measurements |
| `crates/kernels/src/encoder.rs` | General 50, deferred 500, local autorelease pools | Count/qualify actual batching and pending-work ownership |
| `crates/kernels/src/linear.rs`, `linear_prefill_k4.metal`, `linear.metal` | Exact K4 route and opt-in candidates | Qualify existing candidates; one bounded new mechanism only after attribution |
| `crates/kernels/src/attention.rs` and relevant Metal source | Online-softmax full/sliding paths | Only an attributed, exactly equivalent schedule change |
| Focused engine/kernel tests | Mixture of current and stale ignored memory checks | Production reachability, mutation-sensitive assertions and lifecycle tests |

## Sequencing, dependencies and requirement mapping

T1–T4 establish trustworthy demand/supply/phase evidence and protect the
placement contract. T5–T8 test bounded memory reductions. T9 makes the physical
fit decision. T10 establishes a valid speed attribution; T10b makes forced
loading consistent across CLI/server chat; T11–T17 qualify bounded
submission/linear/attention work. T18 integrates only individually qualified
changes and records the final memory/speed verdict. Every implementation task
requires its own tests, immediate checklist/notes update, and commit.

T3 is split into independently verifiable gates. **T3a** repairs the
process-footprint/supply proof, adds opt-in cumulative load-phase timings, and
proves the Metal wired-page probe against a real 64 MiB `mlock` mutation.
**T3b** hardens the archived evidence validator so it verifies phase names and
order, OS sampling, lock reconciliation and raw run identity. **T3c** runs the
updated frozen binary through the actual checkpoint lifecycle with an external
100 ms OS sampler and confirms every phase plus lock/swap observations. T3c
bypassed the host free-memory estimate for this measured forced load. The user's
later clarification makes this the interactive chat policy across CLI and
server; OS estimates and counter failures are warnings, not gates. The load
still uses GPUQ's single-run path and records pressure and swap without treating
successful loading as a memory pass. T4 and later memory acceptance remain
dependent on its evidence.

**T10 attribution design:** add a separate `KAPLUMBA_DECODE_TIMELINE=1`
observation path to `ChatSession::turn_controlled` that leaves
`KAPLUMBA_DECODE_PROFILE` off. The default interactive CLI and server chat share
this entry point. It must not change the chat pipeline predicate or sparse
embedding's deferred-submission gate. The existing command buffers complete at
natural barriers; the encoder may read Metal GPU timestamps only after those
waits, without creating stamped buffers or adding waits. Keep host encode time,
GPU execution time, existing wait time, dispatch/buffer counts, effective cap,
generated output count, and forward submissions as separate fields because
pipelined host/GPU work overlaps. Count any EOS lookahead forward that was
submitted but produced no returned token. Use the existing GEMV route trace and
K4/K8 kernel attribution in separate diagnostic processes; they perturb the
ordinary route and must not be presented as its stopwatch. Since T9 did not
meet memory acceptance, label all resulting performance diagnostics
pressure-limited.

T10 touches `crates/engine/src/chat.rs` and
`crates/engine/src/decode_profile.rs` in addition to
`crates/kernels/src/encoder.rs`: chat owns the production turn/token lifecycle,
and command-buffer timestamps are owned by the encoder. Its focused tests must
prove no coarse mode forces synchronous execution, the timeline counter/parser
is bounded, EOS lookahead is counted separately from emitted tokens, and the
encoder can summarize only already-completed buffers. Existing route and
per-kernel probes are used without altering K4/K8 dispatch logic.

**T10b force-load clarification:** the user clarified that OS memory reports
must not gate interactive chat loading. The CLI already passes `force_load`
for `--chat`; the server worker currently calls the non-forced loader and can
reject based on the host admission estimate. The server must call
`load_from_dir_with_force_load(..., true)`. Route plan validation through a
small `admission_check_for_load(force, plan)` helper so tests can prove that an
insufficient estimate is advisory under force and still rejects normal loads.
Keep the existing host-counter warning path, partial-lock warning, and actual
OS/allocation errors. The memory-fit verdict and lock-failure reporting do not
change.

**T11 chat-prefill cap experiment:** compare bounded 1–500 buffer caps only
through the interactive chat prefill path; one-shot generation and decode caps
remain unchanged. Return actual prefill cap/dispatch/buffer counts to the
opt-in timeline without adding waits. Short and 7.2k-history A/B/A runs found
no gain beyond A/A noise (short TTFT: 510/504/501 ms at cap 50/100/50; long
first-turn TTFT: 114650/114540/114531 ms; second turn: 588/585/588 ms). Remove
the production runtime override; retain the existing cap-50 behavior and
diagnostic telemetry. Keep only an internal test parameter for the ignored
full-model bit-exact logit comparison. Future cap tuning needs a new measured
mechanism and qualification.

**T12 deferred-decode cap experiment:** the default sparse decode path batches
up to 500 dispatches per deferred command buffer and submits its buffers only
after the next embedding row is staged. A temporary bounded 1–500 override
compared 250 against 500 in fresh processes. The deferred-input staging gate,
queue order, pending-buffer limit, cache rollback, and EOS/cancel/reset behavior
were fixed. Greedy per-step logits matched bit for bit across 500/250/500; the
seeded sampled responses also matched. Short decode rates were 13.85/14.04/
14.02 tok/s for 500/250/500; 7.2k-history first-turn rates were 12.78/12.90/
12.82 tok/s and the 19-token follow-up rates 12.39/12.40/12.38 tok/s. The
single B observation is too small to separate from known host/run variability,
and cap 250 increased command buffers by 120 in both primary turns. Remove the
production override and retain 500; do not increase the pending limit or batch
across token-staging boundaries.

| Requirement | Tasks |
|---|---|
| R1 | T1, T3a, T3b, T3c, T4, T9 |
| R2 | T1, T2, T3a, T3b, T3c, T9, T18 |
| R3 | T1, T2, T4, T9, T10b, T18 |
| R4 | T3a, T3b, T3c, T4, T5, T6, T7, T8, T9 |
| R5 | T4, T6, T7, T8, T9, T18 |
| R6 | T10, T12, T14, T16, T17, T18 |
| R7 | T10, T11, T13, T15, T16, T18 |
| R8 | Every task that changes behavior; T4, T10–T18 |
| R9 | T9–T18 |
| R10 | T2, T3a, T3b, T3c, T9, T18 |

## Risks and fallbacks

- **Insufficient physical capacity:** no byte-accounting or batching patch can
  remove the hot-weight floor. Record the deficit and unmet acceptance while
  retaining forced-warning behavior. Do not waive a user constraint implicitly.
- **Global observer/background effects:** use the small SDK sampler and idle
  controls; retain raw failures. Avoid memory-heavy capture as acceptance data.
- **Alias/lifetime races:** require queue ownership, guards and mutation proof;
  keep independent buffers as the fallback if the bound or exactness fails.
- **Fast-math/compiler changes:** identical source-level formulas are
  insufficient. Retain the qualified shader when raw equality fails.
- **Wrong path measured:** explicitly inspect dispatch/cap selection and
  selected-path failure injection. Never infer a route from an env flag alone.
- **Overlapping existing work:** do not overwrite current TTFT/kernel changes
  or mark their historical gates passed. Re-freeze the baseline after any merge.

## 6. Follow-up after T18

The user reopened the workstream after T18. Do not reinterpret the earlier
no-promotion verdict as completion of the product objective. The current 4-bpw
default context is 32,768 tokens, while this request's acceptance workload is
20,000 total tokens. First replay the memory matrix with an explicit
`KAPLUMBA_CONTEXT_LIMIT=20000`; compare exact cache capacities and measured
KV bytes against the prior default-32,768 run. This must not change the product
default. Distinguish this context-dependent KV effect from startup pressure:
the interactive load pins the selected hot weights before the prompt and the
context limit cannot reduce that startup floor. Continue the audit of remaining
app-owned memory after the existing 111 MB scratch alias change, with FP16 KV
and complete hot-page locks unchanged. Use the allocation ledger and
independent OS pressure/swap observations; do not treat process footprint or
`top` unused as a standalone physical-fit proof. If no remaining app-owned
reduction closes the measured desktop deficit, record the model floor and
desktop demand as the result.

After that baseline, requalify the existing K4 64x64/8SG Direct-A prefill
route. It already preserves final FP16 logits and showed 8.5% forward gain at
19,872 tokens, but the longest candidate left 57.8 MB of selected hot pages
unlocked and the harness excludes chat setup and first-visible TTFT. Extend the
existing harness and comparator rather than modifying shader math. The
candidate may be selected in production only if near-20k ordinary-chat TTFT and
repeated A/B evidence all pass with every eligible hot page locked and without
new swap-outs. If load pressure invalidates a trial, retain it as diagnostic
evidence and do not promote it.

New follow-up task mapping:

- R1–R5, R10 / AC1–AC3: T19 compares explicit 20k and default 32k cache
  capacity, rechecks the memory floor, and implements any measured app-owned
  reduction; if none closes the deficit, update the quantified infeasibility
  verdict without relaxing constraints.
- R7–R9 / AC4: T20 Direct-A chat/TTFT qualification, with exact output,
  complete locks, and interleaved controls; promote only if the full gates pass.
- R8 / AC5: both tasks retain mutation-sensitive evidence, commands, and a
  separate task commit.
