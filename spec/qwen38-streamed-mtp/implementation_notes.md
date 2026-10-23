# Handover: Qwen38 streamed native MTP

## 2026-10-23 — Scope and current delivery

- User requested feasibility for the linked 2.05 bpw checkpoint on this 24 GiB
  unified-memory M4 Pro, initially budgeting 16 GiB and then allowing 18 GiB.
- User set a 35-40 tokens/s MTP objective for general prose/reasoning at 8k-16k.
- Clarification answers: >=35 hard minimum / 40 target, greedy AND sampled speed
  floor, <=18 GiB complete peak / 16 preferred, text-only CLI first, preserve
  Gemma, keep searching after failed exact mechanisms, measure TTFT/prefill with
  no numeric floor.
- User reviewed the summary and explicitly replaced thinking-mode defaults with
  Instruct/non-thinking: temperature=.7, top_p=.80, top_k=20, min_p=0,
  presence_penalty=1.5, repetition_penalty=1.0. This correction is binding.
- Initial authorization was limited to download and documentation. The user has
  now authorized implementation in this session. Implementation must follow the
  task ledger, preserve Gemma, and stay text-only CLI. The user handles model
  acquisition; do not restart the deleted transfer or overlap their download.
- Scope amendment was committed as `4d4db3ea` (`spec/qwen38-streamed-mtp:
  authorize implementation`). The pinned model directory was absent when checked.
  To make useful progress without the model, T3a's synthetic-input CPU semantics
  are explicitly independent of D2/T1/T2; no model or throughput claim is made.
- T3a adds `crates/engine/src/qwen38/sampling.rs`, exported through
  `qwen38/mod.rs`. It wraps existing sampler primitives to keep the Qwen defaults
  separate from Gemma, applies presence subtraction once per distinct generated
  token before temperature/filtering, and exposes both target distributions and
  seeded draws for later MTP work. Callers must pass generated reply history only;
  prompt IDs are excluded by the API contract. Greedy uses temperature 0 after
  penalties and returns a point mass. No GPU or checkpoint was needed.
- T3a verification: 8/8 focused integration tests passed; 7 existing sampler
  unit tests passed. Before reporting coverage, inverting the membership branch
  caused `presence_is_once_per_generated_token_and_does_not_include_prompt_history`
  to fail with `[1.0, 2.0, -1.0]` vs expected `[2.5, 2.0, -2.5]`; the branch was
  restored and the full focused suite passed again. Rustfmt check passed. Task
  commit: `61b373ff` (`spec/qwen38-streamed-mtp: T3a presence sampler`).
- T3b adds an explicitly constructed
  `kaplumba_kernels::qwen_sampling::QwenSamplingKernels` with its own small Metal
  library. `qwen_sample_topk_presence`
  reads separate repetition and reply-presence bitmaps and subtracts presence
  before repetition. `qwen_sample_presence_clear` resets state at reply start;
  `qwen_sample_presence_update` records each sampled ID. It reuses the existing
  generic top-k geometry and draw stage. A first draft added these PSOs to
  `ElementKernels::new`; that would compile Qwen pipelines on every Gemma load,
  so it was discarded before commit in favor of explicit Qwen construction.
- T3b's Metal integration test compares ranked IDs and the seeded sampled token
  with a CPU reference over the same fp16 logits, then checks cleared/prefilled/
  post-draw presence bits. The test passed. Three actual-source mutations were
  observed failing: changing subtraction to addition changed the top-k list;
  replacing atomic OR with AND removed the sampled bit; making clear write all
  ones retained an extra ranked token. Each mutation was restored and the final
  test passed. No checkpoint was loaded; no throughput claim is made.
  Task commit: `6d5716b9` (`spec/qwen38-streamed-mtp: T3b GPU presence sampler`).
- T2a can proceed without the shard download. The pinned upstream `config.json`
  was read directly from revision `65c895314393431c09050b2e04e250836b3a6eb4`;
  SHA-256: `d4a35225fc5236c8a2d64d01fd273f2f41192be5ff43e5c50ef1ef50e28ccda2`.
  It identifies `qwen4_exp` / `qwen4_exp_text`, 48 layers (36 linear-attention,
  12 full-attention), hc_count=4, hidden=2560, hc_lowrank=320, vocab=248320,
  and MUL1 EXL3 summary bits=2.05/head_bits=4. T2a uses only these config fields;
  actual tensor shapes, offsets and rates remain T2b after the full snapshot.
- T2a implementation is in `crates/engine/src/qwen38/config.rs`; it rejects
  unsupported model types before parsing Qwen-specific fields, then checks the
  pinned 48-layer cadence and Qwen geometry. The exact upstream config is checked
  in as `crates/engine/tests/fixtures/qwen38_config.json`, and its tests check
  the expected geometry. It does not stand in for the shard tensor index.
- T2a verification: 5/5 parser integration tests and 7/7 existing Gemma config
  unit tests passed; rustfmt check passed. Inverting the active root model-type
  guard made the minimal `{"model_type":"gemma4"}` rejection test fail; the
  guard was restored and both suites passed. No model or GPU was loaded.
  Task commit: `3c5911ac` (`spec/qwen38-streamed-mtp: T2a Qwen config boundary`).
- T2a dtype follow-up: the exact fixture declares `text_config.dtype=bfloat16`.
  `Qwen38Config` now exposes `QwenActivationDType` and rejects unsupported dtype
  strings, so kernel setup cannot silently assume fp16. The parser suite is now
  6/6; Gemma config unit tests remain 7/7 and rustfmt passes. Deliberately mapping
  the pinned `bfloat16` branch to `Float16` made the pinned-config assertion fail
  (`left: Float16`, `right: BFloat16`); restored and reran the suite successfully.
  No model was loaded. Follow-up commit:
  `cc36f08590f573d40d7f8170d6f53f2f837a91c7`.
- T2c scheduling split: the pinned non-thinking template can be rendered without
  the model tokenizer. `tasks.md` now separates a pure text renderer/media guard
  (T2c0) from the checkpoint-tokenizer encoding, ID, and streaming checks (T2c),
  which remain gated on T1b and the user-provided snapshot. This keeps an
  independently testable CLI boundary without claiming real tokenizer parity.
  Documentation amendment commit:
  `5fb44310df29901f40075d2ce313f6f3c07dfa30`.
- T2c was split again: a generic local `tokenizer.json` loader/encode/decode API
  can be validated with a synthetic tokenizer while D2 is pending; checkpoint
  token-ID parity remains T2c and still requires T1b plus the user's snapshot.
  This is an implementation sequencing change only; text-only CLI scope is
  unchanged. Amendment commit: `b7724a88`.
- T1c is split: T1c0 adds only a scalar HC oracle using synthetic BF16 data
  and the checked-in Apache-2.0 reference; T1c remains responsible for real
  tensor and whole-model semantics after the complete snapshot. Amendment commit:
  `2b8581373b310c91b295c64a9896865f698f19e7`.
- T6c is split: T3c0 implements and tests only the explicit-distribution CPU
  accept/correct reference; proposal generation, speculative state history, and
  rollback integration remain gated on the native MTP tasks. Amendment commit:
  `5f438a9f45a4dd2134a3108d074e8b1feca7abb9`.
- T3c0 speculative sampling reference: `qwen38/speculative.rs` accepts with
  `min(1,p(y)/q(y))`, then on rejection samples the normalized positive
  `max(p-q,0)` residual. It takes explicit draws so deterministic fixtures can
  check thresholds and correction without coupling to a particular RNG stream.
  Sparse rows are checked for duplicate IDs, invalid masses, normalization and
  proposal support. Four tests cover threshold, correction, point-mass greedy,
  identical distributions and malformed inputs. Reversing residual subtraction
  made the first correction return 20 instead of 10; restored. No model or GPU
  was loaded. Task commit: `182978a7cac48f3c22ba5388c381acbad44b336c`.
- T1c0 reference: `qwen38/reference.rs` implements per-stream centered RMS
  scaling, BF16 residual writes, `2*sigmoid(logit/hc_count)`, and gated stream
  mean. Formula comparison sources in Apache-2.0 `reference/omlx`:
  `omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:1074-1091`
  (grouped RMS, centered scale and BF16 output), `:1766-1850` (mix, gates,
  stream collapse), and `:3029-3031` (residual write). The Rust fixtures use
  four distinct streams and synthetic BF16 values; they do not claim real
  checkpoint equivalence. All 5 tests pass. Removing division by stream count
  from the injection gate caused a diagnosed failure (`0` vs
  `2.7739588e-11`); restored. Task commit:
  `0e2e02e17360bba1f6c6ae4658c3a12c96e3070d`.
- T2c0 renderer: `qwen38/tokenizer.rs` currently exposes only a pure text
  renderer. Its non-thinking prefix matches the upstream Qwen3.8 template at
  <https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/21a7c3ca68484a9987d62fd51b78130d9b9a11f8/chat_template.jinja>;
  the exact EXL3 checkpoint's tokenizer/template IDs are still pending the
  user's complete local snapshot. Rendering trims outer whitespace as the
  template does, keeps internal Unicode/newlines, and rejects known vision,
  image, audio, and video markers. Four synthetic renderer tests pass. Changing
  the empty line in the non-thinking block caused the exact-string test to fail;
  it was restored. No checkpoint was loaded.
  Task commit: `94f0e4af82c9f0b8e5b79bd5625bbdf75f70e16a`.
- T2c1 generic tokenizer boundary: `QwenTokenizer::from_model_dir` loads
  `tokenizer.json` and optional media IDs from `tokenizer_config.json`; prompt
  encoding uses the T2c0 renderer, and `QwenDetokenizer` streams decoder chunks
  plus flushes any final suffix. Unknown generated IDs are checked with
  `id_to_token` because the tokenizer library's decode stream does not reject
  every unknown ID itself. Synthetic unit tests cover loader/config, control
  tokens, media IDs, Unicode, stream completion and unknown IDs. A mutation that
  dropped configured IDs failed the loader assertion; restored. Integration
  suite 4/4 and unit suite 4/4 pass. Real checkpoint token IDs remain unverified.
  Task commit: `61179324b22d3bd03601f3684ccc11cd65f01606`.
- Post-commit focused regression: Qwen config (6 integration tests), CPU
  sampling (8), renderer integration (4), tokenizer unit tests (4), Gemma
  sampler tests (7), and the Qwen GPU presence test (1) all passed. No model
  process was started; the user's destination still had no files at the last
  read-only inventory check.
- Four documents created in order: `spec.md`, `plan.md`, `tasks.md`, this file.
  D1 document validation passed before the documentation commit; its hash is
  `2a426d7ecaf5c59bae9f470b57f4a33e80565ece` (recorded in this immediate ledger
  follow-up). D2 remains incomplete until all 23 source files are downloaded and
  verified.

## Checkpoint identities and actual header inventory

Source: `turboderp/Qwen3.8-Flash-Next-exl3`, branch `2.05bpw_h4_ng4`, immutable
commit `65c895314393431c09050b2e04e250836b3a6eb4`.

Destination:
`/Users/zayaantaha/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4`.
Full upstream snapshot: 23 files, 62,815,131,785 bytes (58.50 GiB). No model
weights were downloaded into the repository or `reference/`.

The initial feasibility investigation fetched only the JSON headers of all five
model shards via HTTP Range, not their tensor payloads. Header lengths and sizes:

| Shard | File bytes | JSON header bytes (not the 8-byte prefix) |
|---|---:|---:|
| 00001 | 8,336,836,652 | 8,189,220 |
| 00002 | 8,397,310,276 | 9,880,388 |
| 00003 | 8,397,310,276 | 9,880,388 |
| 00004 | 8,397,310,276 | 9,880,388 |
| 00005 | 2,880,152,226 | 2,456,550 |
| Total | 36,408,919,706 | 40,286,934 |

Including five 8-byte prefixes, payload total is **36,368,632,732 bytes**.
The index's `metadata.total_size` is **36,434,312,092**, overstating actual shard
payload by **65,679,360 bytes**. Allocate from validated tensor ranges; do not
treat that aggregate index field as authoritative or silently alter the source.

All 48 target expert layers have 638,982,144 bytes each. One native expert is
1,248,012 bytes (3 x 409,600 packed bytes + 19,200 sign bytes + 12 marker bytes).
All routed experts total 30,671,142,912 bytes. Top-10 x 48 layers is 480 expert
instances and 599,045,760 bytes per target position, before cross-row reuse.

Other groups: backbone 2,957,383,648 B; output head 318,351,364 B; token embedding
1,271,398,400 B; MTP 700,846,632 B in the model shards; vision 449,509,776 B.
The n-gram file is separately 26,240,152,672 B.

The separate 13,128,048-byte MTP patch contains 13,127,680 payload bytes:

```text
mtp.hyper_connection_mixer.hc_norm.weight                 F16 [10240]
mtp.hyper_connection_mixer.input_mix_weight_down.weight   F16 [320,10240]
mtp.hyper_connection_mixer.input_mix_weight_up.weight     F16 [10240,320]
```

These names are absent from the main model index. The target final mixer is
under `model.language_model.hyper_connection_mixer.*`. Preserve the patch and
resolve native head readout semantics explicitly in T6a; copying the target's
mixer without evidence is not a valid shortcut. Complete MTP + patch payload is
713,974,312 B, about 0.665 GiB, slightly above the initial analysis's 0.653 GiB
estimate that omitted the patch. No live MTP result is implied by either number.

Pinned `generation_config.json` says temperature=1/top_k=20/top_p=.95; this is
**not** the requested benchmark profile. The user explicitly chose the model
card's non-thinking profile instead. `README.md:341-343,584-587` records those
recommended profiles. Pass the chosen values explicitly and record effective
settings; do not inherit defaults by accident.

## Acquisition process and handoff commands

- `~/.local/bin/hf` exists but is broken: its interpreter
  `~/.hf-cli/venv/bin/python` is missing. No environment repair or Python
  installation was made. Acquisition uses existing Node + system curl outside
  the repository.
- Metadata queried from the immutable Hugging Face model API with `blobs=true`.
  Small files are verified by Git blob SHA-1 when available; LFS files by their
  upstream SHA-256. Every verified file also gets a local SHA-256 in the receipt.
- Initial available space changed from 45 GiB to 83 GiB while other work was
  active. Rechecked before downloading: 89,053,974,528 bytes available, enough
  for the complete snapshot plus an 8 GiB reserve. This agent deleted no models
  or user data. Recheck before any future derived expert sidecar: the remaining
  space after this download may not hold another roughly 31 GB copy.
- The detached 16-range transfer (PID 82714) reached 5,033,213,589 bytes
  (8.01%) at 2026-10-23 03:06:15 UTC. The user then explicitly requested its
  deletion. I stopped the process and removed the dedicated partial model
  directory, including range state and helper scripts. No model files remain from
  that transfer. D2 is pending until the user-provided snapshot is verified.
- The user can download to the pinned destination listed above. Do not start a
  second writer or inspect `.part` sizes as progress. Verify the pinned source
  revision, every file hash and size, and absence of partial files before any
  task that needs actual checkpoint bytes. No GPU/model run has been made.

## Existing repository and reference constraints

Initial repository HEAD: `894a27d4` (`docs: record speed probe limits`). Existing
unrelated modifications included CLI args, engine admission/model, attention and
weight-residency tests, K4 prefill shader, server API/assets/worker, and the
4bpw-long-context-ttft ledger. `scratch/` and prefill research results were
already untracked. Do not stage/revert these. Keep commits scoped to this spec's
task; do not stage unrelated changes. Give any isolated build a task-specific
`CARGO_TARGET_DIR`.

Observed environment: Darwin 27.0.0 arm64 T6041; Xcode 27.1 / 27A9275; user target
is 24 GiB unified memory, M4 Pro 20 GPU cores. System curl is 8.7.1. No model was
loaded and no GPU benchmark was run in this delivery.

Important existing boundaries:

- `crates/engine/src/config.rs:174-184`: Gemma-specific model-type gate;
  `:243-246`: explicit MoE refusal. Add a separate backend, do not erase gates.
- `crates/engine/src/config.rs:764-769`: supported average-rate gate rejects
  2.05. A Qwen parser must distinguish average bpw from actual module rates.
- `crates/kernels/src/linear.rs:5570-5576`: specialized MRHS falls back unless
  rate=K3 and codebook=MCG. This checkpoint uses MUL1/K2/K4, so dispatch reuse
  alone cannot deliver a fast small-row verifier.
- `crates/engine/src/sampler.rs:43-53`: advanced settings include min-p and
  repetition penalty; no presence penalty implementation was found in this
  sampler/CLI path. Presence=1.5 is new required behavior, including greedy and
  speculative row-prefix/rollback handling. Preserve Gemma's neutral defaults.
- `crates/engine/src/tokenizer.rs:36`: tokenizer/template assumptions are Gemma-
  specific. Use pinned Qwen rendering, not Gemma turn markers.
- `crates/engine/src/safetensors.rs:302,497,1158`: low-level header/index readers
  exist, but `inspect_model_dir` is tied to the current architecture.
- CLI metric formatting also lives in `crates/cli/src/report.rs`; inspect it
  before assigning metric changes to `main.rs`/engine metrics.
- `crates/kernels/src/encoder.rs:25-39`: grouped GPU dispatch infrastructure is
  reusable; avoid introducing unconditional per-layer CPU waits for cache hits.

Read-only reference checkouts verified present:

| Checkout | Observed revision | Relevant source / limitation |
|---|---|---|
| `reference/exllamav3` | `3a513ac9f91aae777f317ca2341b8e445b62c64e` | `exllamav3/modules/arch_specific/qwen4_exp_mtp.py:13-23`: four-stream tap; head wiring is described as empirical, not an official semantic proof |
| `reference/omlx` | `3f2d07e8dff257119329e0a2e9821df81182f05d` | `docs/MoE_Expert_Offload.md:147-166`: positioned reads vs page-faulting gathers; different model/M5 synthetic benchmark |
| `scratch/sushi` | `70dc0e807e4113179389377253fe8270d5a3333b` | `docs/engine-expert-streaming.md:124-139`: GPU cache-map/deferred successor path and rollback ownership |
| `/tmp/kaplumba-refs/strata-qwen-feasibility` | `011c9e600a93bbc9fd451c563501b5831c32bbca` | `metal/src/engine/stream.h:4-15`: unchanged expert bytes, shared arena, 48-segment host handshake; `stream.cpp:149-159`: record-sized prefetch policy experiments |

`/tmp` checkouts are ephemeral; verify existence/revision before citing or
porting. Check licenses before copying code. Do not modify `reference/` or
vendor AGPL code without the required separate user approval.

Useful measured results and negative evidence to inherit honestly:

- Strata's M4 Pro 48 GB community report is about 26 tokens/s at a different
  quant/workload, not a 24 GB / exact-checkpoint / non-thinking-profile result.
  Source: https://github.com/Niko1221/Strata/pull/3012.
- `scratch/sushi/docs/qwen4-perf.md:275-295`: exact streamed M1 Max results about
  17-20 tokens/s; one warm prompt, kv8 and 20 GiB budget. Not our memory/quality
  acceptance. Its GPU-map/deferred scheduling improvement is a port candidate.
- `scratch/sushi/docs/qwen4-perf.md:370-389`: M2 Max additional verify row costs
  about 47% of a serial forward; MTP gain around 1.1-1.35x. Prose/story can be
  much slower than code. Do not assume two accepted tokens means double speed.
- `scratch/sushi/docs/qwen4-perf.md:395-404`: vectorized affine reader improved a
  microbenchmark but lost 2-4% end to end; grouped Qwen expert GEMV lost about
  0.8-1.3%. Do not rebrand those generic ideas as assured wins.
- Current upstream Sushi docs are newer than the local checkout; record the
  exact source revision if using the newer prepared-HC/GDN-replay results.
- Regolith's public 24 GB M5 numbers use M5-specific cooperative tensors and
  cache-aware altered routing. They do not prove exact target speed on M4.
- SpecPrefetch (`https://arxiv.org/abs/2607.24787`) separates transfer prediction
  from execution routing. Evaluate only its exact-routing variant here; its
  published gain is not a Qwen38/M4 guarantee.

## Measurements, proof boundaries and next owner

- All byte counts above are source/header observations; resident allocations,
  real cache hit rates, MTP yield and complete round latency remain unmeasured.
- 50 ms non-I/O / 2.3 emitted tokens / 3 evaluated positions / 3 GB/s SSD were
  illustrative assumptions. They are not a validated M4 forecast.
- With yield 2.3, the total allowed round time is 65.714 ms for 35 tokens/s and
  57.5 ms for 40. Actual round accounting must include presence transforms and
  rejected proposal work, plus any exposed I/O/host waits.
- At the original D1 documentation-only checkpoint, no live model, speed or
  memory acceptance run had occurred. Later CPU/kernel tests and mutation checks
  are recorded above; none make Qwen runnable or establish throughput.
- Current handoff: implementation is authorized, but the expected model
  destination was empty at the 2026-10-23 check, and no downloader was active.
  `scripts/gpuq status` reported 0.4 GiB top-unused and warned below the 14 GiB
  load reserve. No model process was started. The current Qwen code has no weight
  loader, forward path, or CLI dispatch, so even a snapshot at another path could
  not yet be benchmarked by this branch. Resume with D2 and backend tasks; run a
  no-n-gram comparison only as a labeled non-acceptance diagnostic after a
  supported behavior exists. Do not stage unrelated dirty files.

## D1 document validation

Validated all four document files, required specification/plan sections, 36
unique task identifiers, R1-R12 presence/mappings, referenced task identifiers,
relative Markdown links, final newlines, 16/18 GiB byte caps, expert/MTP byte
arithmetic, 16k generation headroom, non-thinking profile/presence settings and
absence of completed future implementation tasks. `git diff --check` passed.
These are document/inventory checks, not runtime tests or test-coverage evidence.

## 2026-10-23 — Active handoff review

- Reconciled the plan's file-state table with the already committed Qwen config,
  tokenizer, HC reference, sampler and speculative-sampling code. Those pieces
  do not constitute a loader, forward path, or CLI backend.
- Added a no-n-gram diagnostic boundary: skipping the table/PLE is not exact
  checkpoint behavior and cannot count toward speed acceptance. A diagnostic is
  conditional on an explicit supported mode; no silent zero-row fallback.
- Current environment check: expected model directory is empty, no Qwen download
  process is active, and `scripts/gpuq status` reports 0.4 GiB unused. No model
  load was attempted. A no-ngram performance test cannot run yet because there
  are no local checkpoint files, no runnable Qwen backend, and insufficient
  currently reported free memory for a safe load.
- `D1r` updates documentation only; no product code or test suite was changed.

## Exact validation / acquisition commands used

```sh
git status --short
df -h "$HOME/.kaplumba/models"
node --check /tmp/kaplumba-qwen-ranged-download.mjs
```

Acquisition metadata endpoint:
`https://huggingface.co/api/models/turboderp/Qwen3.8-Flash-Next-exl3/revision/65c895314393431c09050b2e04e250836b3a6eb4?blobs=true`.
The durable helper in the model directory supersedes the temporary scripts.
Its final stdout/log must say `complete:true` and the receipt must contain
`completedAt` before D2 can be marked done. Future build/test/benchmark commands
are deliberately not fabricated for interfaces that have not been implemented;
the relevant T tasks must add exact executable commands as they land.
