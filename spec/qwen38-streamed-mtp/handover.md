# Qwen3.8 Flash Next: implementation handover

Reviewed 2026-10-24. This delivery refines documentation only. The current
session's implementation goal remains paused; neither speed floor is qualified.

## Project locations and source state

- Authoritative documents, fixtures and evidence:
  `/Users/zayaantaha/coding/kaplumba/spec/qwen38-streamed-mtp/`.
- Implementation code: branch `qwen38-implementation`, worktree
  `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38/`.
- Implementation baseline before this documentation review: `1b019f2b`.
  Inspect `git log` for subsequent documentation commits; do not assume the
  main checkout already contains this branch's Qwen source changes.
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
| T5b1–T5b4 bounded GDN primitives | Sequence recurrence, gate projections/norm, convolution chaining; not wired into full chunk prefill |
| Native MTP executors, real logit chain and exact decision controller | Component/short-chain semantics; no sustained prose acceptance rate or live CLI generation proof |
| T6b4 sampler error rollback (`8bfac50a`, `86ab2b4f`) | CPU history/RNG boundary only; target/MTP GPU state is a runtime owner's obligation |
| Serial driver and CLI argument parser | Driver contract and settings parse; no concrete resident/cache adapter or Qwen CLI dispatch |
| T8a–T8c expert store/cache/I/O | Bounded primitives; T8d production GPU cache path is open |
| T9a3a batched router (`6cac4e54`, `28b6a3db`) | M=2..4 router/top-k/slot seam; not 512-row MoE or throughput acceptance |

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

1. **T5b5a–T5b5c: prove the projection path before integrating it.** Read
   `crates/kernels/src/linear.rs` (`PrefillEncodeRequest`, `encode_gemm`) and
   Qwen's serial `encode_gemv_with_sign_offsets` call sites. Large-row MMA is
   shape-eligible but changes accumulation/dequantization order; Gemma's
   tolerance is not permission for Qwen. Characterize one real K4 projection
   at 128 rows before spending time on scheduler wiring. If it differs, reject
   it and pursue exact row batching/reuse. Production acceptance must use real
   nonzero sign/trellis offsets, cast boundaries, canaries and active mutations.
2. **T5b6–T5b9c: connect bounded, causal chunks.**
   `qwen38/prefill.rs` currently loops over `execute_token` inside a nominal
   512-token group. Replace this with chunk-then-layer execution, batching
   token-local projections/HC while preserving GDN recurrence, causal QSA
   pooling/selection/tails, PLE history and original MoE combine order. Reuse
   one layer's union/I/O workspace and preserve exact demand-miss execution.
3. **T5b10, then T5c2: finish MTP state and wire the live runtime.** Prove
   target/MTP prefix alignment and terminal logits, then implement the concrete
   CLI/session adapter. Functional chunk evidence enables this step; the CLI
   must not wait for the final speed pass that needs its own overhead measured.
   Keep T8d production cache integration and error/rollback controls explicit.
4. **T5b11–T5b12: run actual long prompts and measure the whole pipeline.**
   Compare complete serial/chunk state and logits at chunk edges and
   1k/2k/8k/16k. Use 16k+512 capacity, measured peak footprint, all chunks/layers'
   expert/ngram traffic and real cold/warm state. Then run the R9a matrix;
   retain every failed/noisy run and continue exact optimization.
5. **T9/T10: qualify decode and final resource/lifecycle acceptance.** Actual
   native-MTP yield and complete round time decide speed. Four drafts plus
   bonus produce at most five tokens: a fully accepted round must be
   <=142.857 ms for 35 tok/s or <=125 ms for 40. Current ~159 ms rows do not
   establish those round times. No fixed “MTP multiplier” is accepted.

For prefill the full wall-time budgets are 16.384 s (8k) and 32.768 s (16k).
Count cache misses across every chunk and layer. The extreme all-miss/full-union
case reads ~30.7 GB of experts per 512-row chunk, ~490.7 GB over 8k, before
padding/ngrams; this is an accounting example, not an observed prediction.
Do not price one chunk and divide the whole prompt by its I/O time. Gemini's
read-only T5b audit completed; its optimistic extrapolations are unverified and
are not adopted as evidence that either speed floor is attainable.

## Operating rules

Use the user-supplied AGENTS.md GPU discipline: `scripts/gpuq status`, then
`scripts/gpuq try --`. Host available-memory warnings must not gate authorized
force-load; the engine alone holds the single-model lock, and exit 75 means
busy. Never disable the 18 GiB live process guard or load a second instance.
The branch's on-disk AGENTS.md retains earlier direct-run wording; the newer
in-session instructions govern this review and these commands.

Future commands, from the implementation worktree (not executed in this review):

```bash
cd /Users/zayaantaha/coding/kaplumba/.worktrees/qwen38
export CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target
export KAPLUMBA_QWEN38_MODEL_DIR="$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4"
cargo test -p kaplumba-engine --test qwen38_sampling
scripts/gpuq status
scripts/gpuq try -- cargo test -p kaplumba-engine --test qwen38_gdn_metal
```

These are focused component commands, not 8k/16k qualification commands. Keep
model runs observable/bounded; preserve exact source/binary/model/fixture hashes
and raw outputs. Use supported process-footprint evidence, not resident pages
alone; a logged sample maximum is not a continuous lifecycle peak.

Open: T5b chunk prefill, T5c2 concrete CLI/runtime, T8d production GPU cache,
target/MTP GPU lifecycle/rollback, full long-context exactness, <=18 GiB peak
proof, and both final throughput matrices. Task counts are not a percentage of
performance completion. Continue from the revised `tasks.md`; do not waive the
floors or restart already completed component work without new evidence.
