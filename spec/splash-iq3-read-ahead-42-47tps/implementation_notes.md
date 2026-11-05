# Implementation notes

## 2026-11-03 — Implementation in progress

- User confirmed proceeding with the existing 42 gate: median of three
  ≥42.0 tok/s and each ≥41.5; 47.0 is the conditional target. Preserve the
  parent's full context/mode, exactness, OS footprint, live guard, swap and
  internal-SSD requirements. User has now authorized implementation.
- This spec supersedes fixed cache splits and the 42-only/refuted conclusions
  of the later cache-split design; it does not establish that 42 or 47 is
  achievable. Existing candidate T1.1b integration remains uncommitted in
  `/private/tmp/splash-tiered-cache-agent`; its synthetic hits do not establish
  a live throughput benefit. Treat temporary worktrees as ephemeral, verify
  state before using them, and do not overwrite unrelated changes.
- As inspected when drafted, `/private/tmp/splash-s2-integrated` is clean at
  `4136bcc42096824c5df0993e49187418beda61f6` and
  `/private/tmp/splash-15-root-build/splash` has SHA-256
  `10f2833ff673fc520885710b1614a6ac49ba87deb173fa40f2eacf8090699336`.
  Recheck both before a run; they are not durable pinning evidence.
- The 2026-11-03 instrumented one-request status, request and swap snapshots
  are preserved in `evidence/t0-existing-screen/`; the original local directory
  `../splash-iq3-cache-split-42tps/evidence/t6-audit-service-timing-20261103/`
  also contains the server log and output. They were produced by:

  ```sh
  SPLASH_EXPERT_SERVICE_TIMING=1 REQUESTS=1 STAGING_LANES=1 \
    ruby spec/splash-iq3-cache-split-42tps/tools/screen.rb \
    spec/splash-iq3-cache-split-42tps/evidence/t6-audit-service-timing-20261103 18791
  ```

  Status deltas: 128 outputs, 13,052.87554 ms wall, 9.806268324 tok/s,
  28,208,431,104 B demand-source reads, 9,381.284685 ms summed demand-batch
  elapsed, 9,693.000363 ms summed host-step work. Request was diagnostic;
  physical I/O and OS footprint were not measured. Swap used decreased by
  24 MiB between its recorded snapshots. Do not equate sums to exposed wall.
- `runtime/metal/MetalBackend.mm` reports command GPU duration as a span;
  decode `ExpertStore.cpp` uses `HostStepGpu::Awake` and deferred host steps
  can overlap useful GPU work. Dispatch profiling suppresses host-step timing.
  Correlated normal-path timing and independent trace-off rates are necessary.
- The saved `warm-requests.out` reports cumulative status rates after requests
  2 and 3. Differencing `decode_wall_ms` yields individual rates about
  9.80 / 9.30 / 9.33 tok/s, not 9.53 / 9.54 / 9.47. The one-lane screen has
  4,385 slots versus 4,073 for four lanes, so that comparison is confounded.
- An independent short replay at the measured 8,669,642,752 B arena cap
  estimated 29.951 GB source payload for 86 L1 slots/block versus 30.290 GB
  for 60 L1 + 1,248 weighted L2; a fitted per-layout allocation reduced the
  baseline by about 1%. Held-out 32-output fits improved roughly 1–2% against
  the current baseline, not a demonstrated speedup. These results are source
  payload estimates and do not establish physical traffic or long-run bounds.
  The 11.96 GB equal-byte layout study and its held-out regression are recorded
  in `../splash-iq3-expert-prefetch-50tps/evidence/t6r-cache-layout-screen-20261103.md`.
- T0 identity and receipt audit is in `evidence/t0-identity.md`. T1 run IDs
  and request deltas are in `evidence/t1-spin-idle/README.md`. T0 is complete
  as an audit; historical metallib identity, physical I/O and OS footprint
  remain unavailable and block only those claims under R1.
- An independent read-only draft review corrected the blanket rejection of
  traffic increases, the up-front full-trace requirement, the circular growth
  gate, missing 2,048-token prefill measurement, ambiguous burn repeats,
  concurrent helper-footprint/swap sampling, and the invalid-timing gate.
  Candidate work may follow a bounded initial held-out capture; full
  context/mode evidence remains mandatory before acceptance.
- **T1 complete — Splash `ed5d3c2`.** Added
  `SPLASH_EXPERT_DECODE_HOST_STEP_GPU=awake|idle`, default `awake`, wired from
  ModelFactory through ExpertStore to decode host steps. `idle` is an opt-in
  diagnostic to remove the GPU spin while retaining the same host read work;
  compare request wall, GPU span, existing host-step pickup/work/resume and
  service timings. Full `make test-engine-cpu
  BUILD=/private/tmp/splash-read-ahead-42-build` passed. Fail-first made the
  `idle` parse return awake; focused `runtime-status` failed with
  `idle diagnostic control was rejected`, then passed after restore. No model
  was loaded during tests. The subsequent live awake/idle diagnostic is
  inconclusive; see the next entry and its receipts.
- **T1 live diagnostic update.** Same-binary 128-output awake/idle screens
  measured 9.785 / 8.156 tok/s, 28.211 / 28.207 GB demand source bytes, and
  9.694 / 9.580 s summed host work. Idle's 0.776 GiB swap increase confounds
  the difference; physical-I/O and OS footprint are invalid/unavailable, and
  command GPU spans still lack useful-work attribution. A repeat was terminated
  at 267 MiB host free memory. No model process remains; do not claim an A/B
  win or loss. See the per-run receipts before attempting another controlled
  repeat.
- **T2a complete — Splash `a971260`.** Added finite, positive, ordered GPU
  timestamp interval validation; the decode trace now reports command span
  validity, exposed host gap validity, and measured `host_step_wait` spin-buffer
  GPU time. `/status` carries last/total host-wait and spin timings with
  explicit validity flags. Missing samples stay invalid instead of appearing
  as zero-duration measurements. Decode trace schema is version 2. These are
  timeline inputs, not shader utilization or proof of physical-I/O overlap.
  `make test-engine-cpu BUILD=/private/tmp/splash-read-ahead-42-build` passed;
  focused `metal-backend` tests passed, including timestamp and spin timing
  checks. Fail-first removed the reversed-interval rejection; the focused test
  failed with `a reversed GPU timestamp interval was clamped into a
  measurement`; restored code passed. `git diff --check` was clean. The live
  trace-on/off instrumentation-cost measurement and OS physical-I/O method
  remain T2b; do not run a model screen until swap returns to its pre-screen
  level. No model process was run during T2a tests.
- **T3 trace capture discovery.** A 1,024-output untraced reference request
  completed at 8.95685 tok/s with 239,439,855,616 B demand source reads; swap
  stayed at 1,068.25 MiB. This is a short diagnostic baseline, not a target or
  physical-I/O result. A first traced 1,280-output pilot captured complete
  route/token/batch/decode streams but hit 128 MiB slot and predictor caps;
  their footers correctly report `truncated:true` and are not complete evidence.
  Raised both caps to 2 GiB and repeated in one native process (PID 70900) over
  two prompts, 1,024 + 256 outputs. All six streams have matching PID and
  `truncated:false`: 682 decode cycles, 684 token events, 806 batches, 36,864
  routes, 29,920 predictions and 4,108,384 slot events. The full uncompressed
  capture is about 2.1 GiB. Per-request rates were 8.249 and 8.254 tok/s;
  total demand source bytes were 238,033,108,992 and 58,473,562,112 B. Swap
  remained 1,065.06 MiB throughout. These trace-on rates include heavy JSONL
  instrumentation and are not comparable to the untraced screen. Engine
  governor and backend allocation values are not OS footprint; `phys_footprint`
  was not measured.
- The existing `dev/tools/expert_predictor_join.rb` rejected the new complete
  trace with `decode trace: missing version-1 begin metadata`; it only accepts
  schema v1 and caps inputs at 512 MiB. T3 was split: T3a updates bounded
  streaming validation for schema v2 and up to 2 GiB inputs; T3b validates and
  records the complete capture. After schema-2 support passed fixtures, the
  real join exceeded its separate 512 MiB output cap. Amend T3a to raise both
  input and output caps to 2 GiB while retaining streaming and bounded line,
  event and pending-feature limits. T3a complete — Splash `b33cade`. The
  focused Ruby suite passes 19 tests / 122 assertions. Fail-first initially
  rejected v2 metadata and the 2 GiB size case; after the implementation,
  sabotaging the validity-check call made the malformed-validity fixture fail
  with `expected Error but nothing was raised`. Restored code passes. The
  streaming join passed: 29,920 pairs, 239,360 rows and 680 real cycles.
  Gzip-aware `iq3_trace_validate.rb` passed on all six archived streams. Token
  IDs and contiguous offsets sum to 1,024 and 256, matching both HTTP usage
  records; all trace PIDs are 70900 and context totals are 1,151 and 304.
  Generic validator tests passed 12/12 (114 assertions). Fail-first disabling
  footer truncation rejection made `test_rejects_bad_limit_count_drop_and_truncation`
  fail with `InvalidTrace expected but nothing was raised`; disabling PID
  comparison made `test_same_process_validator_rejects_pid_mismatch` fail the
  same way. Restored validator passed. Evidence committed as `8c0c04df`; T3b
  initial bounded capture is complete. Full context/mode captures remain
  required for acceptance.

### 2026-11-03 — current SSD vs GPU diagnostic

User requested direct attribution. Ran one 1,024-output T2a profile request with `SPLASH_EXPERT_SERVICE_TIMING=1`, plus concurrent whole-device disk0 sampling; raw before/after, sample and server data are in `evidence/ssd-attribution-20261103/`. Decode 111.815 s / 1,024 tokens (9.158 tok/s); GPU-command span 111.670 s includes 85.216 s host-step gaps. Expert host-step work 81.740 s contains 78.748 s summed demand-batch submission-to-finish elapsed; the demand read finishes synchronously inside host work. System-wide disk reads 271.502 GB over 107.454 s of approximate decode (2.527 GB/s), while source bytes were 233.910 GB demand + 48.949 GB prefetch. Batch elapsed includes queueing and is not an SSD-hardware-only counter. Startup swap rose from 948.56 MiB to 1,108.25 MiB and then stayed flat for the request. Single instrumented diagnostic, not an interleaved speed result or T2b completion. Evidence supports expert read delivery as a major critical-path bottleneck; no claim that GPU command span equals compute time.

### 2026-11-03 — T5 feasibility and future-expert predictions

User requested feasibility tests and ideas for anticipating misses. Added `evidence/t5-feasibility-20261103/` without marking T5 done. Interleaved auto/all/auto/all 256-output screens: 8.931/4.926/9.039/4.935 tok/s; demand 61.905/136.587/60.744/136.587 GB. Full verification loses on this prompt, not a proof against altered verified drafting. Observed text matched; token parity, sampled correctness and OS footprint unproven. First model startup increased swap, then it held at 1,182 MiB; no acceptance claim. Same-trace free-warm clairvoyant same-pool Belady finds 60,923 vs 129,867 route misses, 123.310 GB native payload (120.42 MB/output) at 85.44% trace hit, ignoring leases, staging and timing. Tiny brute-force check and sabotage are documented in the report. A causal association scout using the first routed block on a held-out prompt matched 4.78% of cold-miss bytes with one guess per later block at 24.30% candidate precision, or 26.04% with ten at 13.24% precision; it does not account for deadlines, evictions or actual device reads. Four-block lookahead did not improve the tradeoff. Simple cross-expert XOR plus zlib and causal suffix copying were weak on the sampled data. Reuse the raw evidence; do not interpret these diagnostics as a throughput pass.

### 2026-11-03 — predictor and self-draft exploration

`evidence/deep-exploration-20261103/` preserves exploratory scorer code/results and source-payload replays. Request-1-trained rank-8 residual predictor achieved 70.24% row-wise target expert recall@10 on held-out request 2 vs 66.04% raw; in corrected feature-time-cold replay, top4 had 28.69% miss-byte recall / 79.51% candidate precision vs raw 28.55% / 70.51%, a 10.9% candidate-byte reduction at similar match count. One held-out 256-output prompt, no runtime scheduling, no physical-I/O or live speed claim. Found old `iq3_cold_byte_transfer.rb` snapshots only candidate/history keys when classifying all misses; a noncandidate expert resident at feature time but evicted before use is wrongly counted actionable. Diagnostic copy snapshots all later misses at feature time and uses known exact native per-pool sizes; focused fixture and fail-first sabotage documented. Cache-scale oracle reaches 66.965 MB/output only at 12.916 GB arena, 3.490 GB over current, with free perfect warmup and perfect future; not physically approved, causal or a target pass. MoE route/slot replay finds existing ready experts carry 75.21%/78.00% mean selected router weight in the two requests, but no draft-output or token-accuracy evidence. DFlash rank-based tree and bit-plane compression probes are negative/limited; details in report.

### 2026-11-03 — T3c1 local-error math

Splash `bd63dd7` adds an isolated, opt-in-only helper for the weighted BF16
expert-vector sum, missing vector and residual-plus-MoE output. It does not
change target execution. Focused `make test-moe-resident-error
BUILD=/private/tmp/splash-read-ahead-42-build` and full `make -j6
test-engine-cpu BUILD=/private/tmp/splash-read-ahead-42-build` passed.
Inverting streamed residency made the focused test fail with
`missing/resident routes misclassified`; treating nonstreamed flags as
streamed made it fail with `nonstreamed experts misclassified`. Restored
code passed. Nonstreamed blocks must explicitly be treated as resident:
their slot table holds plain indices, so route tile resident bits are zero.
In Qwen4Exp decode, `Qwen4ExpTarget.cpp` passes `h.zeros` as the MoE
combine residual; the combine-norm ratio is therefore MoE-local, not a
ratio against the full block hidden state. A helper unit result does not yet
establish that the live trace is connected; T3c2 and T3c3 must do that.

### 2026-11-03 — T3c2 diagnostic trace integration

Splash `6e33d67` adds `SPLASH_MOE_RESIDENT_ERROR_TRACE`, disabled by default,
and optional `SPLASH_MOE_RESIDENT_ERROR_TRACE_LIMIT_BYTES` (64 MiB default).
Decode anchor rows read completed BF16 expert output, the route-to-group map,
weights, routing-time tile residency and residual before the existing combine.
Synthetic warmups are excluded; nonstreamed blocks explicitly use all-resident.
This adds a synchronous diagnostic host step only when enabled and must not be
used as a throughput result. Full CPU suite and the existing Metal-validated
hybrid IQ3_S MoE fixture passed. The new Metal-validated on/off fixture runs
the real MoE command, checks file/host-step opt-in, partial verify width and
bit-identical MoE outputs. Deliberately suppressing the actual callback write
made it fail `resident trace callback did not write an event`; restored code
passed. Trace unit checks cover identity, numeric serialization, invalid
geometry, warmup, caps, footer and sink errors. Full-model parity and observed
contributions remain unproven until T3c3.

### 2026-11-03 — T3c3 partial trace-off screen

Work saved on user request before the trace-on and parity half. The trace-off
process emitted 128 tokens on each of two prompts and its token trace has a
complete footer with no drops and contiguous offsets. Swap used rose from
1,070.12 MiB before launch to 1,744.50 MiB after startup and 2,052.75 MiB after
both requests. This disqualifies throughput/memory acceptance; no diagnostic-on
trace, token-ID parity, local errors or speed improvement has been established.
See `evidence/t3c-resident-probe/README.md`; T3c3 remains unchecked.

### 2026-11-03 — Coalesce resident probe callback

First full-model trace-on startup failed during decode warmup with
`Metal command's event steps take more command buffers than its queue holds`.
The probe had added a second host boundary at every MoE block. Splash
`b794cf2` merges local-error measurement into the existing route-trace host
callback, leaving one boundary per block. The GPU fixture now enables both
traces together and checks that they share one event and that target output
stays bit-identical. Restored build passes on/off; sabotaging the resident
record makes the test fail `resident trace callback did not write an event`.
The failed bootstrap's header-only traces and log are retained in
`evidence/t3c-resident-probe/failed-double-boundary/`. Full-model trace-on
and token parity are still pending.

### 2026-11-03 — Bound the resident probe to selected blocks

Even after coalescing, tracing the full model failed in `decode_warmup` with
`Metal command's event steps take more command buffers than its queue holds`.
Amended T3c3 to select blocks through `SPLASH_MOE_RESIDENT_ERROR_BLOCKS`; this
diagnostic is sample-only and cannot be extrapolated model-wide. Splash
`048d7fc` parses a comma-separated unique block list and suppresses the
diagnostic callback for unselected blocks. Parser and Metal on/off parity tests
pass; the latter proves one shared callback writes a trace event and preserves
fixture output, and failing that write makes the test fail.

Live attempts with blocks `0,12,24,36,47` and then only block `0` both still
failed at decode warmup with the identical event-queue limit, before a single
resident record. Evidence is in `evidence/t3c-resident-probe/on-sampled-5/` and
`on-sampled-1/`; each trace has a valid zero-event footer, so neither has local
error or token-parity data. Swap was about 2.21 GiB before the five-block load
and 2.19 GiB before the one-block load; after each failed attempt it fell to
about 2.18 GiB. Both model processes exited and the engine lock is free. The
sample-filter implementation therefore does not solve live bootstrap; T3c3
remains open. Root cause is not isolated: the queue error may reflect graph
event budget pressure beyond this callback, and the unchanged one-block failure
does not establish a per-callback threshold.

Source inspection narrows the likely mechanism. `runtime/metal/MetalBackend.mm`
sets a hard 512-command-buffer limit; each awake host step consumes two buffers.
The resident probe adds one host step on a selected decode block. Since the
trace-off graph starts but a one-block trace graph fails, the added event likely
crosses an already-near-full graph budget. The error currently reports no
required-buffer count, so this is not numerically confirmed. A candidate for a
future T3c3 implementation is to compute a compact diagnostic summary into a
GPU buffer (possibly alongside `moe_combine`) and read it from the command
completion path, avoiding per-block host events. This requires proving that the
added GPU work does not alter target outputs and remains within memory and
timing constraints; it has not been implemented.

### 2026-11-03 — GPU summary path and idle bootstrap check

Implemented an opt-in GPU-side resident-error summary to avoid adding host events:
`MoeResidentErrorSummary`/params ABI, `moe_resident_error_summary` reduction,
fixed per-lane decode-arena storage, command-completion serialization, and
focused all-resident/missing/canceling/zero-norm, output-parity, disabled-path,
and drain-error tests. Focused GPU trace tests (on/off), Metal backend tests,
and the full CPU engine suite pass. Fail-first sabotage of the kernel validity
and completion-drain validation produced the expected failures, then was
reverted. These changes are dirty in `/private/tmp/splash-read-ahead-42-47`.

The full model still fails in decode warmup with tracing disabled on both the
current binary and a rebuilt old `6e33d67` binary. Added backend error details
show **601 command buffers required vs 512 allowed**, so this bootstrap failure
predates the resident diagnostic. `SPLASH_EXPERT_DECODE_HOST_STEP_GPU=idle`
allows a one-prompt 128-output run to finish, but is very slow: 4.3388 tok/s,
29,501 ms decode wall, 36,870 ms reported GPU time, 20,824 ms host work; arena
9.43 GB, 65.74 GB demand reads, 2,300 loads. This run is diagnostic only (one
prompt, `--verify-rows all`, swap used rose to ~2.17 GiB); it neither establishes
parity nor supports a throughput comparison. Evidence is in
`evidence/t3c-resident-probe/off-idle-current/`. The idle workaround does not
meet the goal and must not be treated as a fix.

### 2026-11-03 — T3c2b committed; live GPU summary works under idle mode

Splash commit `57a2537` adds the resident-error GPU summary dispatch, fixed and
planned decode-arena storage, completion drain, command-buffer required/limit
error detail, and GPU/CPU oracle fixtures. Focused GPU trace on/off and Metal
backend tests plus the full CPU engine suite passed before commit; fail-first
checks caught an invalid kernel summary and a drain that ignored invalid data.

With the diagnostic enabled for block 0 and host-step GPU mode `idle`, a live
128-token request completed. The summary trace has 50 records, `dropped=0`,
`truncated=false`; target token IDs are exactly equal to the diagnostic-off
idle run for the same prompt. Sampled block-0 missing-route norm / full MoE norm
has median 0.22299 (mean 0.21861); 3 of 50 cycles had no missing routes. This
is a local block-0 result, not a model-wide estimate. The run measured 4.376
 tok/s, 29.25 s decode wall, 36.62 s GPU and 20.79 s host work under idle mode,
so it cannot establish normal-mode performance. Evidence is in
`evidence/t3c-resident-probe/on-idle-current/` and `off-idle-current/`.

Follow-on queue experiment (exploratory, reverted): temporarily bypassed the
preflight only for a synthetic 300-awake-host-step command (601 buffers by the
current formula). Execution advanced through that submission and reached the
subsequent 511-signal assertion; the overall focused test then failed because
its shared-buffer expected value did not account for the submitted command. This
is evidence that a host-only chain may drain beyond the nominal in-flight count,
not a passing backend test or proof the live event graph is host-only. All
experimental source edits were reverted. T3c2c now requires a clean order/value
fixture and preservation of rejection for potentially blocking signal/wait
chains before any guard change.

### 2026-11-03 — T3c2c queue preflight fix and normal-awake live parity

Splash commit `c50d7cf` permits >512 estimated command buffers only when every
step is a host step or its paired resume. Each host prefix guarantees runner
progress; any graph with a signal/wait keeps the existing hard queue-depth
preflight. Focused Metal backend tests pass: 300 awake host steps preserve order
and exact shared-buffer results, 512 idle host steps drain, long deferred
host-only chains drain, and a 300-awake-step graph with a wait is rejected at
601 required vs 512 allowed. Fail-first restoring the old cap made the 300-step
test fail at 513 vs 512. Full Splash build passes.

With the rebuilt binary and default `awake` execution, both trace-off and
block-0 diagnostic-on live screens complete. Same prompt, 128 output tokens,
`--verify-rows all`: off 5.1807 tok/s / 24,707 ms decode wall / 31,386 ms GPU /
20,726 ms host work; on 5.1134 tok/s / 25,032 ms decode wall / 31,613 ms GPU /
21,014 ms host work. Each read 65.736 GB / 33,283 experts / 2,300 loads. The
128 token IDs are identical. Diagnostic trace: 50 records, zero drops,
not truncated; median missing-route norm/full MoE norm 0.223. This is a single
A-then-B diagnostic pair with all-row verification; speed delta is not a
throughput claim. Evidence: `evidence/t3c-resident-probe/{off-awake-queue-fix,on-awake-queue-fix}/`.
At this note point, the second-prompt capture remained; the next T3c3 entry
records its completion. Model-wide claims remain out of scope.

### 2026-11-03 — T3c3 sampled local-error probe complete

Ran two different 128-output prompts with resident diagnostics off/on under
`--verify-rows all`; each off/on pair has exactly identical token IDs. GPU
summary sampling at blocks `0,12,24,36,47` produced 250 records on prompt 1 and
220 on held-out prompt 2. Both footers are complete (`dropped=0`, not
truncated); all 470 ratios are valid, with no zero full norms. Combined
missing-route norm/full-MoE norm p50/p90/p99 is 10.9%/49.9%/78.7%. Per-block
medians: block 0 22.3%, 12 12.5%, 24 19.2%, 36 15.1%, 47 0%; block 47 was
fully resident in all 94 samples. Sampling is limited to five of 48 blocks and
two prompts; no all-layer estimate is warranted. Large upper-tail local errors
do not justify an unverified cached-only approximation; a candidate must retain
exact verification.

Rates in these all-row diagnostic screens: prompt 1 off/block-0-on/five-block-on
5.18/5.11/5.01 tok/s; held-out prompt 2 5.96/6.04/6.01 tok/s. They are single
runs and only bound instrumentation overhead, not normal chat speed. Evidence,
including request/status/swap/response/token files and binary hashes, is in
`evidence/t3c-resident-probe/`; model and binary identity are in
`current-build.txt`. `screen.rb` now accepts `PROMPT1` to replay a held-out
prompt as the first request.
### 2026-11-03 — T5a equal-byte replay implementation

Added `tools/t5_equal_bytes_replay.rb` and focused fixtures. The existing
`IQ3LayoutCacheOptimizer.parse_block_layout` cannot consume this trace: it
expects `pool_init.arena_bytes` to be a per-block arena, but T3 records the
whole shared per-layout arena (e.g. 2,154,266,624 B for pool 0). The new replay
validates the trace's whole-pool ID, slots, arena bytes and block list against
status before mapping layouts.

The candidate table uses only request 1 (prefill + decode) route history and
greedy marginal source-payload savings per exact aligned arena byte; it is
explicitly a heuristic, not an optimum. Every layout starts at the 512-slot
floor. Request 2 prefill is replayed before its decode for both warm (request 1
seeded) and cold candidate results. T3 run1 used 9,425,928,192 B for its live
arena. Candidate used 9,425,862,656 B (65,536 B slack) and had 66.861 GB of
held-out route-miss payload proxy, versus 64.663 GB observed in the live cache
(3.40% worse); cold candidate was 66.868 GB. Warm reuse across the two prompts
saved only 6,860,800 B. This does not select the table; it is a negative
generalization result on one held-out prompt. Source-payload misses are not
physical SSD reads.

Command: `ruby spec/splash-iq3-read-ahead-42-47tps/test/t5_equal_bytes_replay_test.rb`
(10 tests / 32 assertions) and the replay command recorded in
`evidence/t5-cache-bounds/run1-equal-byte-replay.md`. Fail-first removal of the
block component from the cache key failed with expected `{0=>3, 1=>1}` versus
actual `{0=>1, 1=>1}`; restored code passes. T5b still needs independent
held-out evidence and an explicit policy decision.
### 2026-11-03 — T4 saved memory run audited (partial)

Found the pre-existing `evidence/t4-memory/run1/` capture. Prompts were 1,024,
2,048, 8,191 and a later 1,024 tokens; each generated one token, so all four
status records have `decode.valid=false`. `footprint-samples.log` reports max
current Splash `phys_footprint` 17,360,802,352 B (16.169 GiB), lifetime
`phys_footprint_peak` 18,181,132,632 B (16.932 GiB), and concurrent sampled
Splash + Python harness + `time` total max 17,789,049,720 B (16.567 GiB).
The model high-water is under the 17.5 GiB cap, but this does not measure
steady decode.

Status reports 1,290,518,528 B shared-prefill release, while
`phase_memory.prefill_freed_bytes=0`, `reclaim_bytes=0`, and
`observations_valid=false`. OS process current stayed around 17.356–17.361 GB
through the phases. The expert cache stayed at 4,385 slots / 9,425,928,192 B; `growth_allowed=false`, host headroom was zero, and denied reservations rose from 5 to 14. The reported release was not converted into cache capacity. Count this as zero reclaim. Swap moved from 1,032.31 MiB
before to 1,076.56 MiB after (+44.25 MiB); the 2,048-token phase alone moved
1,024.31 → 1,092.56 MiB (+68.25 MiB). No continuous series exists, so the
zero-growth gate is not demonstrated and source attribution is unknown. Full
calculation is in `evidence/t4-memory/run1-analysis.md`; T4 remains open.

### 2026-11-03 — T5b reverse equal-byte replay

Reversed the existing T3 run1 requests: train the 512-floor greedy allocation on request 2 (256 outputs), score request 1 (1,024 outputs). At an equal 9,425,928,192 B live arena budget, candidate LRU predicts 278.104 GB of held-out source-miss payload versus 262.858 GB for observed live route-miss payload (+5.80%). Warm seeding from request 2 did not change the score. The forward direction was +3.40%. Both are the same two prompts, source-payload proxies, and a greedy heuristic; this is not an independent third sample, physical-I/O result, or proof ARC is optimal. Report/JSON: `evidence/t5-cache-bounds/run1-reverse-equal-byte-replay.md` and `run1-reverse-equal-byte-result.json`. T5b remains open.
# T8 amendment — call-level cold-score predictor (2026-11-05)

Root authorized an opt-in speculative call-level path for the frozen
`cold-score-v1` model. Existing per-row admission is not feature-compatible:
it compacts candidate rows using `verify_rows`, while this checkpoint consumes
the maximum across all eight producing-block score rows. `cache_design` and
source inspection confirmed that the target group kernel skips rows at or
above `verify_rows` for route/miss/load work, but all eight pre-route router
score rows exist before the demand route. The joined validation batch07
contained 2,538 pairs and 32,959 strict miss labels, all in the active-route
union; none arose from inactive rows. Thus all-eight score rows are causal
context for an active-demand label, but require a distinct group-level scorer.

The spec and plan now require exactly eight rows, frozen identity binding,
`p >= 0.05`, masks for resident/in-flight/prior plan, unchanged authoritative
routes, unsupported-geometry fallback and no default enablement. Tasks T8a/T8b
cover implementation and parity/failure probes. No runtime files have been
changed yet. Root requested a separate Splash worktree; the existing checkout
`/private/tmp/splash-read-ahead-42-47` remains untouched.

## T8a implemented (2026-11-05)

Splash branch `agent/t8a-cold-score`, commits `a79d9a7`
(`…: T8a frozen cold-score admission`) and `287f3b4`
(`…: T8a union learned and predicted reads`),
worktree `/private/tmp/splash-t8a-coldscore` (built on read-ahead `c50d7cf`).
No model was loaded and there is no throughput claim.

Files changed in Splash:

- `runtime/model/ColdScorePredictor.hpp/.cpp` — SCM1 reader and scorer.
- `runtime/model/ExpertStore.cpp` — disabled-by-default call-level admission.
- `dev/tests/engine/cold_score_predictor_test.cpp` — focused suite.
- `dev/native.mk` — `test-expert-cold-score` target, in `test-engine-cpu`.

### Frozen artifact facts (verified, not inferred)

- SCM1 layout is `"SCM1"`, u32 version 1, u32 blocks, u32 experts, f32 alpha,
  then `f32 bias[blocks*experts]`. No per-block head files, no half payloads;
  this is not the `KAPEXCP1` per-row format and the `SPLASH_EXPERT_PREDICTOR_*`
  flags must not be pointed at it.
- Geometry is 48 blocks x 512 experts + 1 alpha = 24,577 parameters stored as
  f32: 20 + 98,304 = **98,324 B**, matching
  `selected-cold-score-epoch13.scm1`. Loading it with its frozen SHA-256
  `467fdbed…d89ee9` reproduces **alpha = 2.5531251430511475**, the value in
  `selection-lock.json`.

### Divergence: the frozen rule is softmax, not sigmoid

`spec.md` R3 and `tasks.md` T8a say "sigmoid probability". The trainer
(`train.cpp:scoresFor/objective`) and the locked evaluator
(`evaluate_locked.cpp:threshold`) both compute a **softmax over the eligible
expert set** and admit `p >= 0.05`. All reported offline numbers (63.42%
validation, 64.60% test candidate precision) are softmax-based. T8a implements
the evaluator exactly, including ascending expert order and the inclusive
threshold. The spec text needs amending to say softmax; leaving it as "sigmoid"
would describe a different policy than the one that produced the frozen
result.

### Implementation notes and constraining invariants

- Round-0 early-router scores were only captured when
  `parts.front().capturePrediction` was true, and that flag was
  `tracePredictions || impl.predictor`. A cold-score-only run would therefore
  never have seen a score row. `addLoad` now also sets it from
  `impl.coldScore`.
- Scores are captured at round zero of producer block `b-1` into
  `coldScoreScores` (8 x `routerWidth`), but eligibility is computed at the
  admission boundary at the end of the same load. That is later than feature
  capture and strictly closer to demand, so it can only mask more, never leak
  future state.
- The explicit prior-plan mask comes from `plan.block == demandBlock`
  (`plan.experts`), which is the plan an earlier call already scheduled for
  this block. `ahead` is not used: at this boundary it has already been
  cleared to `kNoSlot`.
- Admission requires `rows == 8` and `routerWidth == experts`; anything else
  returns false and the existing per-row policy runs unchanged. A producer that
  is not `(demandBlock + blocks - 1) % blocks` also falls back.
- Learned admission **unions** with the current policy instead of replacing it
  (commit `287f3b4`). The first implementation made the frozen model
  authoritative, which meant a call whose nominations all fell below `p >= 0.05`
  stopped reading ahead entirely and could only lose hits. Now learned
  nominations keep priority and the existing router-based predictions are
  appended if still eligible and within the experts/bytes budget, so the model
  can only add coverage. The default nomination cap rose from 8 to 12
  (`SPLASH_EXPERT_COLD_SCORE_EXPERTS`) to fit roughly the frozen 3.22
  nominations plus the legacy 6-expert prefetch limit.
- Enablement is `SPLASH_EXPERT_COLD_SCORE_CHECKPOINT` plus
  `SPLASH_EXPERT_COLD_SCORE_SHA256`; optional
  `SPLASH_EXPERT_COLD_SCORE_TARGET_SHA256` binds the loaded target source
  identity, and `SPLASH_EXPERT_COLD_SCORE_EXPERTS` (default 8) /
  `_BYTES` (default 256 MiB) bound the admission budget. Unset checkpoint means
  the feature does not exist at runtime.

### Verification performed

- Focused suite passes: eight-row maximum, inclusive `p == 0.05` at 20 uniform
  experts, `p == 0.025` at 40 rejected, alpha/bias combination, magic/version/
  block/expert/size corruption, digest mismatch, NaN/zero alpha, NaN bias,
  symlink and missing file, nominator guards, environment gating and the
  resident/in-flight/prior-plan mask builder.
- Fail-first sabotage, each restored afterwards: row-zero-only max, exclusive
  threshold, ignored eligibility mask, skipped digest check, ignored prior plan.
  All five failed with the intended diagnostic; the restored source is
  byte-identical.
- `runtime/model/ExpertStore.cpp` compiles clean under `-std=c++20 -O2
  -Wall -Wextra -Werror`.
- Candidate-merge sabotage: deleting the predicted-expert append fails
  "an empty nomination set dropped the existing prefetch"; restored, the
  rebuilt suite passes.
- `make -f dev/native.mk BUILD=<separate> test-expert-cold-score` builds and
  runs the suite. (A first `native.mk` edit broke a `TEST_CPU_TARGETS`
  continuation line; that was fixed and the commit was amended, so no commit
  in this branch carries the broken makefile.)
- The full `test-engine-cpu` suite and `expert_store_test.mm` were **not** run;
  the store-level budget/fallback paths are exercised only through the pure
  helpers above. That gap is T8b's job.

### Why this cannot reach 42 tok/s by itself

The audited receipt in `evidence/t0-identity.md` is 28.208 GB of demand-source
bytes for 128 outputs in 13.053 s: **2.16 GB/s sustained**, which is already at
the measured whole-device read rate (~2.527 GB/s, system-wide). 42 tok/s from
the same bytes per output would require about **9.2 GB/s**. The frozen model
nominates 3.22 experts/call at 64.6% precision on held-out conversations, so it
can remove part of the demand traffic, but a 4.3x traffic reduction is not a
property this predictor has shown. 42/47 still needs a measured, interleaved
T9 screen plus the T10 verified-width work; no result in this evidence set
supports it yet.
