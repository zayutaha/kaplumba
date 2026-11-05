# Handover: IQ3_S 42–47 tok/s read-ahead work

Status checked 2026-11-05. The 42 tok/s sustained floor and conditional 47 tok/s
target are **not met**. No completed run in this evidence set approaches those
rates; the best directly measured native diagnostic rates here are about
9 tok/s. Treat 42/47 as acceptance criteria, not a forecast.

## Objective and constraints

The goal in [`spec.md`](spec.md) is sustained single-user IQ3_S inference on the
M4 Pro, with the pinned target, DFlash draft, tokenizer, 8,192-token total
context, INT8 KV and FP32 recurrent state. The gate requires the context/mode
matrix, ≥1,024 actual outputs per scored cell, three repeats, interleaved
comparisons, exactness, rolling-window stability, measured OS memory and swap.
The 42 gate is median ≥42.0 tok/s with every run ≥41.5; 47 is separately
measured. A short screen, cache-byte replay, acceptance rate, or projected SSD
rate cannot satisfy either gate.

Standing operating rules:

- Use one model process at a time. Launch directly; the engine lock serializes
  model loads and exit 75 means busy. Never use `gpuq` as a gate or wrapper.
- Keep the live 18 GiB process guard enabled (19,327,352,832 B). Scored runs
  must also show total model-attributable OS `phys_footprint` ≤17.5 GiB and no
  run-scoped host swap growth. `getrusage`/RSS and backend allocation are not
  substitutes for `phys_footprint`.
- Capture a continuous footprint and swap series with sampling interval and
  scope recorded. Use `/usr/bin/time -l` or the existing OS footprint sampler;
  don't infer OS memory from `status.memory_actual` or `phase_memory` where
  `observations_valid=false`.
- Interleave A/B runs and report medians and spread. Same-binary decode has
  varied several tok/s between runs; a single pair is not enough.
- For learned-predictor evaluation, reproduce the captured sampler
  (`temperature=.7`, `top_p=.8`, `top_k=20`, `min_p=0`,
  `presence_penalty=1.5`, `repetition_penalty=1.0`, reasoning `none`) and use
  fixed recorded seeds. For the existing native verify screen, the recorded
  sampler was greedy (`temperature=0`, seed 42). Do not conflate those data.
- Target output remains authoritative. No cache/read-ahead or predictor path
  may change target routes, output tokens, or sampled distribution. Do not
  change KV quantization, target weights, context, or draft to claim a gain.

## Source checkouts and commits

Kaplumba is at `/Users/zayaantaha/coding/kaplumba`, HEAD
`587c6243120ccf4fa3daeeea6a6389107c500a6b` (`spec(splash-read-ahead): add
call-level predictor T8`). That commit amended this spec for the opt-in
call-level `cold-score-v1` path. It did not implement runtime predictor code.
The original Splash worktree `/private/tmp/splash-read-ahead-42-47` recorded in
the evidence is now absent. Do not assume its local build still exists.

Relevant Splash code commits recorded by the task checklist/notes:

- `ed5d3c2` T1 awake/idle diagnostic control.
- `a971260` T2a timing attribution.
- `b33cade` T3a trace join/schema validation.
- `8c0c04df` T3b complete held-out traces.
- `bd63dd7`, `6e33d67`, `b794cf2`, `57a2537`, `c50d7cf` T3c resident-error
  diagnostic and queue-preflight work.
- `e84949e4` T5a equal-byte replay; `a0ef038d` reverse replay evidence.

The current relevant Splash checkout found during handover is
`/private/tmp/splash-s2-integrated` at `c7add12ea785f8f10e97d027062d4a89d860918a`
(clean), and `/private/tmp/splash-early-prefetch-one-expert` at
`2863ab6df1a13c8d7e9dfa1fcebc0ec4e902f66f` (clean). These are separate
checkouts; establish which source tree owns a follow-up before editing. The
root has several other Kaplumba worktrees; do not reuse their `target/`
directories for a benchmark. T8a/T8b runtime implementation is pending and
must use its own Splash worktree and build directory.

## Completed measurements and limits

1. **Original receipt audit / T0.** The 128-output receipt recomputes to
   9.806 tok/s, 13.053 s decode wall, 28.208 GB demand-source bytes, and a
   9,425,928,192 B expert arena (4,385 slots). OS footprint and physical I/O
   were not validly recorded. Source bytes are not physical SSD bytes.
   [`evidence/t0-identity.md`](evidence/t0-identity.md)

2. **Awake/idle screen / T1.** Same T1 build, 128 outputs: awake 9.785 tok/s;
   idle 8.156 tok/s. Swap rose 1,013→1,245 MiB on awake and 1,225→2,001 MiB on
   idle. The idle run overlapped high swap; useful GPU work was not separated
   from GPU command span. This is inconclusive, not evidence idle is slower.
   [`evidence/t1-spin-idle/README.md`](evidence/t1-spin-idle/README.md)

3. **Trace capture / T3b.** Two requests, 1,280 actual outputs, six complete
   traces, 29,920 joined causal predictions / 239,360 row records. Trace-on
   rates were 8.249 and 8.254 tok/s; separate untraced 1,024-output request
   was 8.957 tok/s. The comparison was not interleaved and trace overhead was
   not isolated. The accepted trace files are ~1.3 GiB compressed evidence
   under [`evidence/t3-traces/`](evidence/t3-traces/).

4. **Timing and SSD attribution / T2b partial.** A 1,024-output request
   measured 9.158 tok/s, 233.910 GB demand-source bytes, 48.949 GB
   prefetch-source bytes, 85.216 s host gaps and 81.740 s summed host-step
   work. Counters overlap and are not additive. A concurrent whole-device
   counter measured about 2.527 GB/s, but it is system-wide, includes other
   I/O/startup/shutdown and is not process-attributed. Physical-read attribution
   and instrumentation overhead remain open.
   [`evidence/ssd-attribution-20261103/report.md`](evidence/ssd-attribution-20261103/report.md)

5. **Verify-width and offline bounds.** At 256 outputs, interleaved
   `--verify-rows auto` runs were 8.931/9.039 tok/s; `all` runs were
   4.926/4.935 tok/s and used about 2.2× demand bytes. All four response text
   hashes matched, but token-ID/distribution parity was not proven. A
   clairvoyant fixed-access oracle estimated 85.44% hit rate / 120.42 MB per
   output at the observed capacity, but assumes perfect future knowledge and
   free initial fills. Equal-byte training-derived layouts lost against the
   current live-miss payload proxy by 3.40% forward and 5.80% reverse on the
   same two prompts. These are not physical I/O or throughput results.
   [`evidence/t5-feasibility-20261103/report.md`](evidence/t5-feasibility-20261103/report.md),
   [`evidence/t5-cache-bounds/`](evidence/t5-cache-bounds/)

6. **Resident-error diagnostic / T3c.** The original awake host callback
   exceeded Metal's estimated 512-buffer limit (601 required). T3c2b moved a
   compact diagnostic to a GPU summary; T3c2c allowed only host-only graphs to
   exceed that estimate and preserved rejection for graphs containing
   waits/signals. Across two prompts, off/on token IDs matched for 128 outputs;
   470 valid samples from five of 48 blocks had missing/full MoE norm p50/p90/p99
   10.9%/49.9%/78.7%. The sample is local, not a model-wide estimate. Forced
   `--verify-rows all` diagnostic rates were around 5–6 tok/s and are not
   normal-path speed results. `T3c3` is closed; it did not create a cached-only
   draft or a throughput gain. [`evidence/t3c-resident-probe/README.md`](evidence/t3c-resident-probe/README.md)

7. **Memory / T4 partial.** Saved 1,024/2,048/8,191/later-1,024 prompt run
   generated one token each, so it has no valid steady-decode footprint.
   Concurrent sampled footprint peaked at 17.789 GB; model `phys_footprint`
   high-water at 18.181 GB (16.932 GiB); swap increased 44.25 MiB overall and
   68.25 MiB during one phase. Reported prefill release yielded zero measured
   reclaim; observations were invalid. No memory approval or zero-swap claim.
   [`evidence/t4-memory/run1-analysis.md`](evidence/t4-memory/run1-analysis.md)

8. **Current-target score dataset and offline ranker.** The 20-conversation
   capture has 40 two-turn requests, 32 output tokens each, 12 train / 4
   validation / 4 untouched test conversations, 26,555 joined prediction pairs
   and 212,440 row contexts. Trace footers are complete; maximum observed
   physical footprint was 16,160,477,600 B under the 18 GiB guard. Capture
   identity and instructions are in
   [`../splash-shared-expert-cache-efficiency/evidence/route-context-history-20261104/current-target-score-capture-20261104/README.md`](../splash-shared-expert-cache-efficiency/evidence/route-context-history-20261104/current-target-score-capture-20261104/README.md).
   Offline CPU ranker selected epoch 13 and `p >= 0.05`. On four held-out test
   conversations it reported 64.60% candidate precision, 24.34% strict-miss
   byte recall and +10.79 GB equal-byte proxy utility. These logical payload
   sums do not model physical SSD reads, cache effects, timing or throughput.
   The checkpoint is 98,324 B, SHA-256
   `467fdbedfbb8ed751f74997a06ba707ec53644bcf287fcadee29d723f1d89ee9`.
   [`../splash-shared-expert-cache-efficiency/evidence/route-context-history-20261104/current-target-score-capture-20261104/cold-score-v1/README.md`](../splash-shared-expert-cache-efficiency/evidence/route-context-history-20261104/current-target-score-capture-20261104/cold-score-v1/README.md)

9. **Recent uncommitted 128-output probes.** The untracked `t3c-resident-probe`
   directories include auto-width same-prompt requests. Recorded values include
   8.644 tok/s and 8.485/8.694 tok/s in three separate 128-output processes;
   one process with three requests reported cumulative 384-output rate 8.783
   tok/s (per-request values 8.6, 9.0, 8.5 from its log). These are short,
   same-prompt diagnostic receipts, not a clean A/B or sustained result. Keep
   them uncommitted until their comparison intent and complete manifests are
   documented; do not infer causality from directory names.

No evidence currently demonstrates the 15 tok/s interim milestone, much less
42 or 47 tok/s. No run in this handover is a scored acceptance run.

## Predictor integration: leakage and exact validation

The frozen model uses the max of **all eight** score rows from producer block
`b-1` for demand block `b`, followed by frozen alpha/block/expert bias and
`p >= 0.05`. The route-miss labels are active-demand experts that were not
predicted, source-ready, resident, in-flight or on the explicit prior plan.
All eight rows are feature context; labels are restricted to the active target
demand. Existing per-row admission compacts rows according to `verify_rows` and
is therefore not a compatible implementation.

The principal masking/leakage risk is using a **future** cache/route snapshot
to evaluate or create nominations. The offline exporter uses the target demand
block's pre-route snapshot to identify eligible strict misses; the runtime must
use only state available at the actual predictor/admission boundary. Do not
filter candidates with post-route state, later source-ready/publication state,
or target labels. A later cache hit can make an early candidate unnecessary,
but cannot be used as if it were known when the candidate was nominated. Keep
decision-time masks and post-decision outcomes separately timestamped.

Required next validation before any model run:

1. In a separate Splash worktree, implement T8a only: versioned frozen
   checkpoint reader, hard identity and exact 8-row feature contract, fixed
   threshold, disabled-by-default enable, active-demand gating, pre-route
   resident/in-flight/prior-plan filtering, and safe fallback. Do not change
   router output or enable by default.
2. Implement T8b fail-first tests and replay batch 07/08 then the frozen test
   rows from the capture. Compare per-expert probabilities and candidate masks
   against the offline exporter under a declared float tolerance; exact eight
   row order and identity must match. Prove inactive rows may affect score
   context but cannot become demand labels, and verify rows are not compacted.
3. Add temporal adversarial fixtures: expert absent at decision snapshot but
   resident after route; resident/in-flight/prior-planned at decision time;
   incomplete masks; unsupported geometry; wrong block; stale/malformed
   checkpoint identity; rejected/failed read. Fail-first sabotage each safety
   boundary and require a diagnostic failure; restore then rerun.
4. Verify demand priority, byte budget, cancellation/late-read accounting,
   shutdown/drain and exact token/output parity. Only after code review and
   test completion prepare an opt-in live A/B; no model run before that review.
5. For live A/B, use fresh independent prose conversations and 1,000-token
   sampled follow-ups, identical prompt/history/seed and sampler in paired
   baseline/treatment runs. Same binary/model/cache budget, LRU and direct
   launch; alternate A/B order. Baseline disables all predictor/read-ahead
   admission; treatment enables only the reviewed frozen checkpoint path.
   No trace variables during timing runs. Check 18 GiB guard in status, sample
   `phys_footprint` and swap continuously, and compare output token IDs,
   latency, demand/speculative source counters and deadlines. macOS disk
   counters are whole-device and file-cache state cannot be reset reliably;
   report logical counters and physical-I/O limitations separately.

The T8 spec is already committed at Kaplumba `587c6243`; T8a/T8b tasks remain
unchecked in [`tasks.md`](tasks.md). Existing `SPLASH_EXPERT_PREDICTOR_SHADOW_*`
flags refer to a different `.bin` predictor interface; do not use them to load
the SCM1 checkpoint. Runtime enable/identity flag names must be defined by the
integration, not guessed in a harness.

## Evidence locations and reproduction commands

- Main read-ahead evidence: [`evidence/`](evidence/). Biggest durable trace
  artifact is `evidence/t3-traces/` (~1.3 GiB); keep gzip originals and do not
  re-capture completed traces unless a validator proves them unusable.
- Fresh score capture: `spec/splash-shared-expert-cache-efficiency/evidence/route-context-history-20261104/current-target-score-capture-20261104/`
  (~7.2 GiB). Offline ranker and frozen artifacts are under `cold-score-v1/`.
- Prior 144-request capture: `spec/splash-shared-expert-cache-efficiency/evidence/cache-reduction-live-20261104/`
  (~4.0 GiB). These large captures are untracked and shared; preserve them and
  do not `git add`/delete them wholesale. Check hash manifests before use.
- Validate the committed T3 traces from repo root:

  ```sh
  ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_trace_validate.rb \
    spec/splash-iq3-read-ahead-42-47tps/evidence/t3-traces/run1/{decode,tokens,batches,routes,predictor,slots}.jsonl.gz
  ```

- The T3 join was run from the Splash checkout at `b33cade` using
  `ruby dev/tools/expert_predictor_join.rb predictor.jsonl routes.jsonl decode.jsonl --output pairs.jsonl`.
  Inputs are archived gzip JSONL; decompress before replay. Do not run from an
  unrelated Splash revision without checking schema compatibility.
- Score dataset capture is sequential and overwrite-safe via
  `current-target-score-capture-20261104/capture_batch.sh NN`; its README
  records exact identity, trace caps, sampler, guard and validators. CPU-only
  ranker reproduction commands are in `cold-score-v1/README.md`.
- Existing native baseline launch from prior screen evidence:

  ```sh
  SPLASH_FORCE_LOAD=1 SPLASH_EXPERT_CACHE_POLICY=arc \
    SPLASH_EXPERT_SERVICE_TIMING=1 ruby screen.rb /tmp/<fresh-output-dir> 18799
  ```

  `screen.rb` is in `evidence/ssd-attribution-20261103/`; it uses a historical
  temporary model/binary selection. Inspect and update paths before reuse.
  The pinned initial build binary was
  `/private/tmp/splash-read-ahead-42-build/splash`, SHA-256
  `ca7fcd7922612893abc525707579785b25e9be26a1f74db414c8b4a3f87d4e77`; T2a
  binary SHA-256 was `54aed1d9a8ceede046a4971a79bb1f69b433003c45d467383653416ddeebdaaa`.

## Current repository state and next steps

At inspection, Kaplumba tracked changes were in other specs
(`splash-qfn-mtp-25tps` and `splash-shared-expert-cache-efficiency`), not this
handover's source code. The read-ahead spec has untracked new
`evidence/t3c-resident-probe/auto-*` and partial probe directories (~12 MiB);
main `evidence/t3-traces/` is about 1.3 GiB. Shared score-capture artifacts
(~7.2 GiB) and older cache-reduction captures (~4.0 GiB) are untracked. They
contain primary data; preserve intact and do not commit wholesale without a
separate evidence-size decision. The shared working tree also has many
unrelated `.DS_Store`, scratch, and other spec artifacts. Stage only files
owned by the handover task.

Next sequence: (1) complete/validate the newest untracked probe manifests or
label them exploratory; (2) close T2b/T4/T5b with valid evidence or explicit
limitations; (3) implement/review T8a/T8b offline and fail-first, with no model
load; (4) implement demand-first staging/queue work only if tests and offline
replay support it; (5) after review, run guarded interleaved live screens; (6)
prove correctness, 15 tok/s interim milestone, memory/lifecycle and full 42/47
acceptance. Do not mark T9–T13 complete from short diagnostic runs.
