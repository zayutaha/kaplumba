# Qwen3.8 Flash Next: implementation handover

Reviewed again after the 2026-10-24 21:12 handover. This delivery refines
documentation only and runs focused existing checks/minimal CPU probes.
Implementation remains paused; neither speed floor is qualified.

## Project locations and source state

- Authoritative documents, fixtures and evidence:
  `/Users/zayaantaha/coding/kaplumba/spec/qwen38-streamed-mtp/`.
- Implementation code: branch `qwen38-implementation`, worktree
  `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38/`.
- Implementation HEAD inspected: `0cc52741`, plus 23 dirty tracked files.
  Record the dirty diff as well as HEAD before reproducing a run. Main does
  not contain this branch's Qwen source changes. Preserve both checkouts'
  existing dirty files.
- Gemini's router branch/worktree is retained under
  `/Users/zayaantaha/coding/kaplumba/.worktrees/gemini-t9a3a/`; its reviewed
  router implementation was already cherry-picked. Do not apply it again.
- All Qwen specs/evidence were copied into the main project on 2026-10-24;
  the existing Qwen/Gemini worktrees were moved out of temporary storage with
  `git worktree move`. Use project paths for future work. Historical evidence
  logs retain the original paths at which measurements were made.

The main checkout has unrelated dirty code and other-spec changes. Preserve
them. Continue Qwen implementation on its branch, with a separate target
directory under the project, and reconcile documentation back to the
authoritative main `spec/` folder after each step. Do not put new specs,
handover files, evidence or worktrees in `/tmp`.

## Fixed objective

Hardware: 24 GiB unified memory, M4 Pro, 20 GPU cores, 273 GB/s. Text-only CLI;
preserve Gemma. No weight/route/quality changes, KV quantization, external draft
model, or numerical near-tie waiver.

| Item | Required outcome |
|---|---|
| Prefill | >=500 prompt tok/s at exact 8,192 and 16,384 input tokens; 3 prose/reasoning families, cold and warm application caches |
| Decode | >=35 emitted tok/s, 40 target; 3 families x 2 input lengths x greedy/sampled = 12 cells, native MTP engaged |
| Repetitions | >=3 per condition in each of 2 independent sessions; every condition's median must pass |
| Reply | Request 512 tokens, respect EOS, retain underlength failures; >=16,896 total context capacity for the 16k cell |
| Memory | <=18 GiB complete model PID + owned helpers; 16 GiB preferred; guard remains active during force-load |
| Sampling | Non-thinking; temperature .7, top_p .80, top_k 20, min_p 0, presence_penalty 1.5, repetition_penalty 1.0; greedy uses argmax with the same presence semantics |

`spec.md` is authoritative for accounting, exactness, cache state, EOS and
qualification. Prefill includes target plus initial MTP state/logits, I/O,
submission/completion and waits. Model load/render/tokenization are excluded;
prompt-specific reads cannot be hidden in loading. TTFT is measured with no
separate numeric floor. The ~159 ms all-hit target row is a small-prefix
diagnostic, not a measured 8k/16k prefill rate.

## Model and n-gram table are present

```text
~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4/
  kaplumba-download-manifest.json
  ngram_embedding.safetensors
  mtp_hyper_connection_mixer_patch.safetensors
  ... five model shards, index, tokenizer/config and remaining snapshot files
```

Pinned revision: `65c895314393431c09050b2e04e250836b3a6eb4`.
D2 records verification of all 23 files / 62,815,131,785 bytes. The n-gram file
is 26,240,152,672 bytes; receipt SHA-256:
`2c568ee8011a19952215d75aa3207deac8d04097e4c6b9db57a7040fd15e4115`.
This review confirmed its path and existing receipt; it did not rehash 62.8 GB.
The earlier handover's “n-gram path unconfirmed” was incorrect. No download or
no-ngram workaround is needed to unblock exact-model implementation.

## What exists, and what it proves

| Existing work | Limit of the evidence |
|---|---|
| Resident target, HC/GDN/QSA/PLE/MoE and serial token path | Real one/few-token traces at 8k/16k allocated capacity, not full-length prompt execution |
| T5b1–T5b4 GDN primitives and dirty chunk integration | Current GDN regression target fails compilation at six callers after the stride API change; no connected exactness qualification |
| Native MTP executors, real logit chain and exact decision controller | Component/short-chain semantics; no sustained prose acceptance rate or live CLI generation proof |
| T6b4 sampler error rollback (`8bfac50a`, `86ab2b4f`) | CPU history/RNG boundary only; target/MTP GPU state is a runtime owner's obligation |
| Serial driver, parser and concrete dirty CLI/cache adapter | Runtime exists, but PLE upload ownership, cache overflow, MTP prefix, causal draft laws, context headroom and timing require correction/qualification |
| T8a–T8c expert store/cache/I/O | Bounded primitives; T8d production GPU cache path is open |
| T9a3a batched router (`6cac4e54`, `28b6a3db`) | M=2..4 router/top-k/slot seam; not 512-row MoE or throughput acceptance |
| T9a3b/T9b0 component MoE/HC and T9d0 EMA policy | Existing component records are preserved; complete-round HC benefit and time-based depth policy remain open |

The late 35–40 tok/s arithmetic reply and 10.33-GiB claim have no matching
archived source/profile/round/OS-peak records here. They are unqualified.
The same applies to the 40.8 -> 7.74 ms layer number and predicted 960-ms wait
saving. An expected leading logit or `<think>` output is not evidence for the
frozen non-thinking profile. No new full-model measurement was made in this
review. See `plan.md`'s dated audit for confirmed source defects versus tests
still needed to establish their runtime impact.

Evidence worth reading first:

- `evidence/round_costs.md`: target rows ~158–159 ms; sampled/greedy first-round
  component sums ~184–186/~255 ms, each emitting one correction token. These
  are single short-prefix observations, not natural-prose acceptance rates.
- `evidence/dispatch-cap-8k.log`, `dispatch-cap-16k.log`: larger command-buffer
  caps reduced buffers but did not improve timing beyond spread; retain 50.
- `evidence/mrhs-baseline.log`: generic M=2/4 K2/K4 fallback was slower and not
  serial-bit-identical in every full case; rejected for exact verification.
- `evidence/k4-m2-*.log`: exact shared K4 M=2 reuse was slower; no integration.
- `evidence/k2-rank-batching.log`: exact flattened K2 route/rank microbenchmark
  improved about 5–9%; not an end-to-end decode result.
- `evidence/t6b4-sampler-rollback.log`, `t9a3a-batched-router.log`: completed
  focused tests and active-path mutation evidence, with limitations in notes.

## Start here: the revised implementation direction

1. **T5b5d/e/f: recover a trustworthy failing trace.** Repair the six missing
   GDN stride arguments or preserve API compatibility, reject non-finite router
   rows before `0xffffffff` can index logits, then compare frozen serial and
   chunk stages through layer 2 at 1/2/19 rows. The sentinel alone does not
   identify the first bad stage. Qualify actual interleaved strides and nonzero
   coefficient offsets; preserve all four embedding streams.
2. **Repair ownership and capacity before removing waits.** T5b8a gives queued
   PLE row uploads immutable storage through GPU completion and preserves EOS
   history. T5b9a1 handles unions above the 160-slot cap by exact subdivision,
   never active eviction. T8d1 proves completion before CPU workspace/slot reuse
   and propagates GPU errors; T8d2 binds actual allocations/I/O to admission.
   Compare two consecutive chunks; ordered GPU execution does not serialize
   immediate CPU writes. Fix code only in a later implementation session.
3. **T5b5a/b/c, then T5b6–T5b9c: earn each batching change.** The dirty code
   already calls `encode_gemm_with_sign_offsets`; its presence does not prove
   exactness. Compare one actual K4 projection at real offsets before promoting
   it or batching QSA. Any finalized/cast mismatch rejects that dispatcher.
   The current CLI uses 64 rows and its workspace permits at most 256; 512 is
   an upper design bound. Measure admitted sizes and subdivide safely.
4. **T5b10a/T6c4/T5c2a: repair the runtime's state and accounting.** Execute
   real target-tap-derived MTP prompt rows; counter-only prefix advancement is
   invalid. Preserve the actual causal proposal law under presence=1.5 across
   drafts, acceptance and retry. Admit >=16,896 positions using exact IDs and
   timestamp actual first output. Finish T5b10/T5c2 by reconciling the existing
   adapter; do not build a duplicate CLI.
5. **T5b11/T5b12, then T9/T10: measure after correctness passes.** Prove
   actual long-prompt state/lifecycle parity, then measure completed target+MTP
   prefill, full decode rounds, all source traffic and OS peak footprint. At
   500 pp/s a 64-row chunk averages only 128 ms. CPU submission timing cannot
   establish GPU savings. Reopened T9c must use the real 115,673,416-B rollback
   slab; reopened T9d must measure time per emitted token, not only yield EMA.
   Use the plan's falsifying-experiment table before expensive qualification.

For prefill the full wall-time budgets are 16.384 s (8k) and 32.768 s (16k).
Count cache misses across every chunk and layer. The extreme all-miss/full-union
case reads ~30.7 GB of experts per 512-row chunk, ~490.7 GB over 8k, before
padding/ngrams; this is an accounting example, not an observed prediction.
Do not price one chunk and divide the whole prompt by its I/O time. Gemini's
read-only T5b audit completed; its optimistic extrapolations are unverified and
are not adopted as evidence that either speed floor is attainable.

## Operating rules

Use the current user-supplied AGENTS.md: run directly, without `gpuq try/run`
or a prerequisite memory/status check. The engine owns the single-model lock;
exit 75 means busy. Never disable the 18 GiB live process guard or load a
second instance. Older contradictory commands in historical notes are not
current instructions.

Focused rerun commands from the implementation worktree (review results below):

```bash
cd /Users/zayaantaha/coding/kaplumba/.worktrees/qwen38
export CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target
export KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4"
cargo test -p kaplumba-engine --test qwen38_sampling
cargo test -p kaplumba-engine --test qwen38_state_layout -- --nocapture
cargo test -p kaplumba-engine --test qwen38_gdn_metal
```

These are focused component commands, not 8k/16k qualification commands. The
GDN command currently fails compilation as archived in
`evidence/spec-review-20261024-tests.log`. Layout tests inspected pinned headers
and passed; CPU sampling/speculation suites also ran successfully. Minimal
CPU probes reproduced the depth bound and differing row-1 proposal law (see
`evidence/spec-review-20261024-probe.log`). No new mutation/coverage claim is
made, and no model process was loaded. Keep
model runs observable/bounded; preserve exact source/binary/model/fixture hashes
and raw outputs. Use supported process-footprint evidence, not resident pages
alone; a logged sample maximum is not a continuous lifecycle peak.

Open: T5b chunk correctness/performance, T5c2 runtime qualification, T8d GPU cache,
target/MTP GPU lifecycle/rollback, full long-context exactness, <=18 GiB peak
proof, and both final throughput matrices. Task counts are not a percentage of
performance completion. Continue from the revised `tasks.md`; do not waive the
floors or restart already completed component work without new evidence.
