# Implementation notes

## D1 — Specification research, 2026-10-16

User confirmed: native Gemma 31B MTP with the installed `~/.omlx` assistant;
current Gxma-repacked target; >=30% at 8k/16k/20k, greedy and sampled; exact
target behavior; documentation only. EAGLE/DFlash and other drafting schemes
are excluded. Earlier EAGLE research in the conversation is abandoned for
this task and supplies no performance premise here.

Decision: worth a **bounded native-MTP pilot**, not yet worth unconditional
product implementation. Reasons: small local checkpoint, shared target KV,
existing loader/kernel/standalone-forward footholds, and observable unnecessary
host copies and per-operation waits. Neither corrected assistant acceptance
nor an exact, fast complete native round has been measured at the target
contexts. G0-G3 must answer those questions before product wiring.

Authoring source anchor: HEAD `98a197bd7d9d977502cbb05b8e695887a9f27230`.
The shared working tree was already dirty, including engine, examples, tests,
chat/server and unrelated prefill-spec work. Source line numbers changed
during read-only inspection as other edits appeared; functions and file hashes
must be re-pinned before future benchmarking. HEAD alone does not identify
those uncommitted contents. This task edits only this new spec directory.

No model loaded, no shader edited, no harness added, no runtime tests or
benchmarks run by D1. No new test-coverage claim is made. The prior read-only
`scripts/gpuq status` observation reported 1.1 GiB top-unused and 1132 MiB
existing swap; that is an environment observation, not a claim about model
load success or steady-state performance. No new load was needed for a spec.

## Verified local checkpoint facts

Assistant directory:
`/Users/zayaantaha/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit`.
The config and Safetensors header were read directly with Ruby/JSON; no
Python and no GPU were used.

| Item | Observed value |
|---|---|
| shard file size | 264,141,359 bytes |
| tensor payload | 264,131,080 bytes, 94 tensors |
| model class | `Gemma4AssistantForCausalLM` / `gemma4_assistant` |
| quantization | affine 4 bit, group size 64 |
| target interface | backbone hidden 5376; pre-projection input 10752 |
| assistant hidden / FFN | 1024 / 8192 |
| layer types | sliding, sliding, sliding, full; all four share target KV |
| sliding Q / KV | 32 query heads, 16 KV heads, head dim 256, window 1024 |
| full Q / KV | 32 query heads, 4 KV heads, head dim 512 |
| assistant positions | configured maximum 131072; not a 4k-limited candidate |
| assistant own cache | none in installed native reference |
| own tied head | logical [262144,1024], packed U32 [262144,128] |
| own head payload | 134,217,728 packed + 8,388,608 scales + 8,388,608 biases = 150,994,944 bytes |
| all remaining payload | 113,136,136 bytes |
| post-projection | logical 1024 ->5376, packed [5376,128] |
| ordered embeddings | false; do not introduce centroid/vocabulary shortcuts |

The head is tied to the assistant's own 1024-wide embedding, not the target's
5376-wide embedding. Target embeddings feed the assistant's input concat.
Confusing these two uses would create the wrong head and cost model.
264 MB of weights does not imply a 1 ms complete step: the actual affine
kernel, long-context attention, head, synchronization and reductions matter.

SHA-256, rechecked during D1:

```text
assistant config.json
b4023f8991570a8e92fc164f72b0952b4d8afb1fa597c16a06690b69637a026e
assistant model.safetensors
2c0252eb9b57efe6dd9005c83863e16a3e58b9a21ce25e3880e2cc324f64aead
installed mlx_vlm/speculative/mtp.py
d5493d8c90925c78573a8c98801c4151dcd8b1c4fd109245f0211c112ac98826
installed mlx_vlm/speculative/drafters/gemma4_assistant/gemma4_assistant.py
5cef7c031e3b4fd325211a156188426d36a1f5e8b7ebea81d49fcd9264e94a85
```

## Read-only references and native semantics

Installed reference root (exists at authoring):
`/Users/zayaantaha/.local/share/uv/tools/mlx-vlm/lib/python3.13/site-packages/`.
All following installed paths are relative to that root. They are reference
source, not permission to introduce Python project code.

- `mlx_vlm/speculative/drafters/gemma4_assistant/gemma4_assistant.py:67`:
  `bind` selects the assistant's own tied head and the target's scaled input
  embeddings. `:104` returns no assistant cache. `:169` runs the four shared-
  KV layers, own final norm and 1024 ->5376 post-projection. `:217`/`:224`
  define `draft_block`, fixed positions and autoregressive input pairing;
  the recurrence uses the post-projection hidden and own-head token.
- `mlx_vlm/speculative/mtp.py:584`: slice final prefill hidden, normalize with
  `_mtp_draft_hidden`, set shared target KV and `kv_valid_len-1` position, then
  use `first_bonus` as pending b. `:620` verifies `[b,drafts]`. `:664` selects
  normalized target hidden row `accepted`; `:670` rolls back and `:679` refreshes
  shared KV/position. `:714` defines `_mtp_draft_position`.
- `mlx_vlm/speculative/mtp.py:182`: deferred native target-draw/equality walk.
  It only reaches later target rows after earlier proposals match. `:737`
  requests greedy draft proposals when the sampler supports positioned target
  draws. This supports deterministic assistant proposals for sampled target
  generation; no assistant draws need consume target RNG.
- `mlx_vlm/speculative/common.py:46`: installed target/draft RNG separation.
  The proposed deterministic assistant uses no draft RNG; the target's own
  output-position cursor must still remain consistent with ordinary decode.
- `mlx_vlm/speculative/drafters/gemma4_assistant/masks.py:68`/`:99`: full and
  sliding masks use valid lengths and key offsets. Our ring layout differs;
  preserve absolute positions, not a renumbered host slice.
- `mlx_vlm/models/gemma4/language.py:666`: target logits/softcap and
  `speculative_draft_hidden` normalize the target hidden. Do not double norm
  the engine's already-final-normalized `scratch.last_hidden`.
- `transformers/generation/candidate_generator.py:1232`/`:1362`: independent
  single-position native MTP structure. Its current `input_ids`/position
  boundary is expressed differently from installed MLX (`position_ids` uses
  the sequence's last ID). T1 must reconcile rather than assume identical
  offsets. This source inspection alone does not prove our current probe
  numerically wrong on every fixture.

These references establish algorithm/contract provenance, not a local speedup.
Do not modify installed reference files or `reference/`.

## Current engine findings and historical evidence limitations

Pointers refer to the working tree during D1; locate functions after unrelated
formatting changes rather than treating line numbers as stable revisions.

- `crates/engine/src/drafter.rs:29`, `DrafterWeights::load`: already loads the
  local affine shard and converts BF16 auxiliary tensors to F16. A new EXL3
  conversion task would duplicate the wrong work. It lacks the proposed full
  native config gate; future validation must pin supported shapes/settings.
- `crates/engine/src/drafter_model.rs:103`, `DrafterModel::forward`, and
  `:253`, `gemv_named`: host-vector intermediates, allocation and copies. Own
  head at `:245`, `logits`, takes the normalized 1024-wide assistant hidden.
- `crates/kernels/src/affine.rs:105`, `gemv_buffers`, ends encoding, commits
  and waits (`:141-142`). Composing this diagnostic path into a native MTP
  round retains many unnecessary barriers. No D1 timing attributes how much
  wall time these barriers actually cost.
- `crates/engine/examples/mtp_acceptance.rs`, `build_kv_slice` (`:127`) drops
  returned absolute target positions and sets `positions=(0..len)` (`:150`).
  Its own comments/state choose an extra target forward of pending `b`
  (`:247`), followed by `[embed(b),hidden(b)]` and that newer shared KV
  (`:281-283`). Installed MLX instead drafts before processing b, using
  `[embed(b),hidden(previous processed token)]` and the frozen prior KV.
  This is a substantive contract difference; repair and independently check
  it before interpreting low acceptance as intrinsic checkpoint quality.
- Same example stops at `context.len()>=900` (`:388` after formatting), so it
  cannot establish an 8k/16k/20k gate. It uses one sampler for target and draft.
  `target_pass_ms=89.5` (`:409`) feeds `achieved_tps` (`:420`): the reported
  implied rate is arithmetic, not measured batched native-MTP throughput.
- `crates/engine/tests/drafter_forward.rs`: oracle files live in an ephemeral
  `/private/var/folders/.../opencode/drafter_golden` directory, and missing
  checkpoint/golden files return early. A historical passing test count does
  not prove that a current required native oracle was exercised. D1 did not
  rerun this test or certify its sensitivity.
- `crates/engine/src/model.rs`, `forward_verify`/`forward_with_hidden`/
  `layer_kv_to_host`: useful existing diagnostic entry points. Current
  `forward_verify` returns all-row logits; target hidden/cache access needs a
  well-defined production interface. Native generation is not wired into
  `generate.rs`/`ChatSession` by the standalone assistant modules.
- `spec/mtp-40tps/tasks.md`, T4: old mean accepted 0.883 greedy and 0.600
  sampled at K=5. Its corrected +1 token accounting fixed one error, but
  converting `accepted+1` with an assumed one-row target cost still excludes
  measured K-step assistant and B-row verifier costs. Preserve these as
  historical observations, not a >=30% gate or a 40 tok/s proof.
- `spec/dflash-round-30tps/implementation_notes.md:1166`/`:1174`: batched
  target rows and repeated accepted-pattern replay eventually diverged at
  output 77, with a small logit gap. This is a verifier numerical warning,
  not a native assistant performance result. DFlash runtime stays excluded;
  reuse only the lesson that row-local greedy tests do not certify later
  cached state or exact sampled target behavior.
- `spec/decode-17tps-16k/implementation_notes.md:5`/`:39`: historical plain
  13.76 tok/s near 8k and 13.05 near 16k. Used only for illustrative budget
  arithmetic; neither is a new production baseline for this spec.

## Cost checks performed for drafting

These are arithmetic checks on cited historical inputs, not benchmarks:

```text
+30% throughput -> allowed seconds/token = baseline /1.30
required token-latency reduction = 1 -1/1.30 = 23.076923%
historical 13.05 tok/s -> 76.62835249 ms/token
relative +30% -> 16.965 tok/s
L=1.600 -> maximum full round 94.31181845 ms
L=1.883 -> maximum full round 110.99322134 ms
L=2.000 -> maximum full round 117.88977306 ms
L=3.000 -> maximum full round 176.83465959 ms
```

Production ratio uses `sum(new emitted tokens)/sum(full round seconds)`,
compared with paired plain runs. A prior pending token is already counted;
one unprocessed-anchor B-row round has at most B new outputs. At acceptance
A, retain A+1 target input rows and retract `K-A`. Do not accidentally use
the processed-anchor `(B+1)/verify_time` ceiling without charging its extra
target forward.

## Commands and reproducibility

Executed read-only during D1: `git status --short`, `git rev-parse HEAD`,
targeted `rg`/`sed`/`cat`, local header read with Ruby `File#read`/`JSON.parse`,
and these content hashes:

```bash
shasum -a 256 "$HOME/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit/config.json" \
  "$HOME/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit/model.safetensors" \
  "$HOME/.local/share/uv/tools/mlx-vlm/lib/python3.13/site-packages/mlx_vlm/speculative/mtp.py" \
  "$HOME/.local/share/uv/tools/mlx-vlm/lib/python3.13/site-packages/mlx_vlm/speculative/drafters/gemma4_assistant/gemma4_assistant.py"
```

Future build/check examples, **not executed by D1**:

```bash
cargo build --release -p kaplumba-cli
cargo test -p kaplumba-cli --bin kaplumba
scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_DRAFTER_DIR="$HOME/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit" \
  cargo test --release -p kaplumba-engine --test drafter_forward -- --nocapture
scripts/gpuq status
scripts/gpuq try -- /usr/bin/time -l ./target/release/kaplumba \
  --model "$HOME/.kaplumba/models/Gxma-repacked" --prompt-file /absolute/path/to/frozen-prompt.txt \
  --max-new-tokens 256 --temperature 1 --top-k 64 --top-p 0.95 --seed 42 --metrics
```

Check package targets/arguments before use. The existing `drafter_forward`
command is diagnostic only until T1 removes required-fixture false greens.
Future MTP CLI flags and `native_mtp_*` test binaries in this plan do not yet
exist; implementation must record exact working commands in this log, not
retroactively present proposed commands as executed. A worktree must set its
own `CARGO_TARGET_DIR`. Never launch another target to investigate an active
run; inspect GPU ownership first and treat exit 75 as scheduling.

## Implementation authorization update — 2026-10-16

The user instructed “impl it” after reviewing the documentation-only draft.
Implementation is now authorized within the native Gemma MTP scope and gated
sequence. No runtime acceptance is implied by this authorization. Initial
memory readings were below the 14 GiB warning threshold; after the user
explicitly directed a forced load, one short probe succeeded (see
`evidence/load_probe.txt`). Long-context baseline timing remains unmeasured.

## T0a — Code and model provenance, 2026-10-16

Pinned source commit `2d091bb2574134739503154014862aa5f93f1b4b` and release
binary SHA-256 `86674aaef67964820e18e32118033b1fb330829e429b33fb5bcc74628b86cb87`
in `evidence/provenance.json`. The binary predates the capture and is not
proven to have been built from that commit. At capture the tracked tree was
clean; three unrelated untracked prefill-research files existed and are listed
in the manifest. The target is the local 3.0-bpw EXL3 Gxma-repacked checkpoint
(two shards, 16,028,388,994 bytes); the requested local assistant is the
264,141,359-byte affine-int4/group64 Gemma 4 assistant. Shard, index, config,
tokenizer, template and generation-config hashes are pinned in the manifest.

The target and assistant `tokenizer.json` SHA-256 values differ. Token-ID
mapping has not been compared, so compatibility remains an explicit G0 gate;
no assistant proposal has been used. The manifest parses, its target config
hash matches disk, and a deliberately altered expected hash was rejected.

No model process was started. `scripts/gpuq status` before file hashing showed
2.0 GiB top-unused and 1100 MiB existing swap; after hashing the two target
shards it showed 0.1 GiB top-unused and the same swap. A subsequent status
still showed 0.1 GiB unused. These readings are recorded in the manifest; the
14 GiB load threshold was not met at T0a. T0b fixture/baseline work remains
pending; the later one-token load probe is logged separately and does not
satisfy this task.

## Handover / outstanding work

All runtime gates and AC1-AC6 remain unmeasured/unmet. T0a provenance is
complete; next is T0b fixture freeze and measured plain baseline, followed by
independent native conditioning. Do not begin by
downloading a new drafter, porting EAGLE, enabling existing DFlash, trusting
the old "implied" rate, or adding another full KV cache.

After the user directed a forced `kaplumba` load, a one-token production-path
probe passed with 12,046,221,312 model-page bytes locked and zero process
swapouts (`evidence/load_probe.txt`). The CLI's fixed 2k `--benchmark` smoke
then failed before timing with packed-buffer length 16,515,392 vs expected
16,515,072; it uses `run_benchmark`/`TextModel::forward`, not the production
`generate_gpu` encoder path. The post-run system swap reading increased by
about 693 MiB (`evidence/benchmark_smoke.txt`). Do not use or repeat this
diagnostic result as a baseline. The production generation path remains to be
tested on frozen fixtures.

## Production-path long-context smoke — 2026-10-16

At the user's direction, ran the existing `kaplumba` release binary through
`generate_gpu` with a spec-derived prompt. It completed at 7,546 prompt tokens
and emitted 162 tokens before EOS: prefill 83.970 tok/s, decode 13.907 tok/s,
TTFT 89.873 s. The generated answer identified numerical drift/cached-state
divergence and G3 as the product gate. This confirms that a multi-thousand-token
production-path run can complete; it does not establish the exact 8k cell or a
paired baseline. Full command, prompt hash, raw metrics and limitations are in
`evidence/long_context_probe_7546.md` and
`evidence/long_context_probe_7546.txt`.

System swap rose from 1,721 MiB before the run to 1,935 MiB after it; record
this as a contaminated memory observation. The executable hash was taken after
the run and is not proven to identify the exact file image used at launch.
Repo HEAD advanced through concurrent local-chat documentation commits while
this work was in progress, so the smoke is not attributed to a clean named
source revision. No MTP path was exercised. T0b remains open.

D1 review completed: required headings and R1-R8/AC1-AC6 definitions present;
all plan task references resolve (including the T7/T8/T14 task groups); code
fences balance and no trailing whitespace was found. An independent local
header read rechecked shard bytes, 94 tensors, total/head/remainder payload.
Round budgets rechecked as 94.312/110.993/117.890/176.835 ms. There are 18
acceptance cells and at least 180 timing arms in the final schedule; this
cost is deferred until the cheaper gates pass. Source/package review caught
and corrected a proposed `--lib` CLI test command: this crate has a binary
target, so the documented command is `--bin kaplumba`.

Validation used one-off Ruby document/header/arithmetic checks, without adding
project scripts. No model runtime or mutation-tested coverage is claimed by
these document checks. Staged `git diff --cached --check` passed. D1 was
committed as `93ada92` (four files, this directory only). This ledger-only
follow-up records that resulting hash; all implementation tasks remain open.

## T0b1 — Frozen exact tokenizer fixtures — 2026-10-16

Added `crates/engine/examples/mtp_fixture_tokens.rs`. The tool loads only
`GemmaTokenizer`, renders prompts with the exact `GemmaTokenizer::encode_prompt`
chat wrapper, and uses tokenizer byte offsets plus local re-encoding to find an
exact context boundary. It can independently count prompts and verify the
manifest. Hash checking shells out to macOS `shasum -a 256`; no crate or script
dependency was added. `GemmaTokenizer::encode_prompt_with_offsets` exposes
offsets for this CPU-only fixture workflow while the production encoding path
continues to return IDs without allocating offsets.

`evidence/fixtures.json` pins the installed tokenizer JSON hash, each prompt's
exact encoded token count, byte length and SHA-256, and aggregate source hashes.
There are nine nonempty prompts: three lengths (8,192/16,384/20,480) across
repository prose/conversation, Rust engine source, and technical-document Q&A.
The source collections and generation requests are recorded in the manifest.
Some requests needed wording changes because a particular source-prefix
boundary skipped the desired token count; the final prompt text is frozen and
all lengths were independently verified. No synthetic token padding was used.
The fixture tool strips trailing whitespace on each source line before prompt
search, avoiding irrelevant source whitespace while keeping the frozen prompt
hash as the definitive baseline input.

Validation:

- `cargo test -p kaplumba-engine --example mtp_fixture_tokens`: 2/2 pass for
  UTF-8 boundary selection and positive target parsing.
- `KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-repacked" cargo test
  -p kaplumba-engine --test tokenizer_sampler --test chat_render --
  --include-ignored`: 9/9 pass against the installed target tokenizer/chat
  wrapper; these tests do not load model weights.
- `cargo run -q -p kaplumba-engine --example mtp_fixture_tokens -- --verify
  "$HOME/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit"
  spec/native-mtp-decode-30pct/evidence/fixtures.json`: verified all 9 hashes,
  byte lengths and exact tokenizer counts. Tokenizer-only; no model weights or
  GPU were loaded.
- Mutation: changed the first expected prompt SHA-256 to 64 zeroes in a copy of
  the manifest. Verification exited 2 with `prompt hash mismatch for ...`,
  identifying the changed fixture before accepting the manifest.
- Error probes rejected a missing source, an empty source, `<|image|>`, and a
  zero-token target with exit 2 and specific diagnostics.

The first exact-boundary search scanned too many complete prompts. Tokenizer
offsets reduced the search to a local neighborhood; offsets are an estimate,
so every emitted prompt is still re-encoded and checked exactly.

## T0b2 — Plain long-context baseline — 2026-10-16

All 18 frozen cells completed through production `generate_gpu`, each requested
and emitted exactly 256 tokens without EOS. `evidence/baseline.csv` preserves
hashes, source/binary identity, TTFT/prefill/decode, `ru_maxrss`, and resource
readings. Medians across prompt families: 8k greedy 13.680 and sampled 13.764;
16k greedy 13.042 and sampled 12.990; 20k greedy 12.824 and sampled 12.542
tok/s. Every cell is marked contaminated: pre-run swap was already 3.1–5.2
GiB and stayed elevated. These values characterize the plain path but cannot
pass the clean-resource acceptance gate. The baseline used a separate binary
in `/tmp/kaplumba-mtp-target`; benchmark command and inputs are frozen in
`evidence/baseline/meta` and raw output in `evidence/baseline/raw`.

## T1a — Native assistant config validation — 2026-10-16

`DrafterWeights::load` now reads and validates `config.json` before reading the
safetensors shard or allocating Metal buffers. The accepted contract is the
installed Gemma 4 assistant: 5376-wide target interface; 1024 hidden; 262144
vocabulary; four layers (three 1024-window sliding, one full); 32 Q heads,
16/4 sliding/full KV heads and 256/512 head widths; shared KV on all four
layers; Gemma4 split RoPE settings; GELU-tanh 8192 MLP; tied head; no ordered
embeddings; affine 4-bit/group-64 in both quantization config fields.

The installed config SHA-256 is
`b4023f8991570a8e92fc164f72b0952b4d8afb1fa597c16a06690b69637a026e`, matching
`evidence/provenance.json`. Pinned read-only MLX-VLM source hashes for T1b are:
`mlx_vlm/speculative/mtp.py` `d5493d8c90925c78573a8c98801c4151dcd8b1c4fd109245f0211c112ac98826`,
`.../gemma4_assistant/gemma4_assistant.py`
`5cef7c031e3b4fd325211a156188426d36a1f5e8b7ebea81d49fcd9264e94a85`, and
`.../gemma4_assistant/masks.py`
`c2770ee38b81c321197dc85756bf01db29019364fb964307794b812941285916` under
`~/.local/share/uv/tools/mlx-vlm/lib/python3.13/site-packages/`.

`KAPLUMBA_DRAFTER_DIR="$HOME/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit"
CARGO_TARGET_DIR=/tmp/kaplumba-mtp-t1-target cargo test -p kaplumba-engine
drafter::config_tests --lib -- --include-ignored` passed 4/4, including the
actual installed config. The CPU-only synthetic boundary test independently
mutates 27 supported settings. For the required mutation check, the sliding
window validation was temporarily removed; the unsupported-boundary test
failed because validation returned `Ok`. The check was restored and the 4/4
run passed. No model weights or GPU were loaded by T1a.

T1 was split into T1a (CPU-only config validation) and T1b (runtime numerical
oracle). The plan allows T1a to overlap T0b2: the benchmark binary is built in
`/tmp/kaplumba-mtp-target`, while these tests use
`/tmp/kaplumba-mtp-t1-target`; neither shares build artifacts with the other.

## Pilot implementation and no-go — 2026-10-16

A bounded native assistant prototype was encoded using retained target GPU KV
views, caller-encoder affine projections, one-command-buffer assistant drafting
and a target block verifier. Frozen single-step assistant outputs passed the
installed MLX-VLM fixture oracle at early and wrapped positions (max hidden /
post-projection / head-logit errors at most 0.03125). This does not establish
round exactness.

The first 8k full-run attempt crashed in `TextModel::forward_with_hidden` while
copying `prompt_tokens * hidden_size` elements from a one-row `last_hidden`
scratch buffer after chunked prefill. The DiagnosticReports stack named
`forward_with_hidden` -> `generate_native_mtp`; `memmove` faulted on an invalid
address. The method now returns only the final hidden row, matching
`forward_chunk_pick`'s actual buffer contract. The following full run completed
without the crash, so the fix was exercised at 8,192 prompt tokens.

The completed 8k prose / greedy / 256-token / K=3 run is in
`evidence/pilot_decision.md`. Plain generated 256 tokens in 117,237.848 ms
request-wide; MTP generated 256 in 170,069.038 ms request-wide, across 248
rounds with 7 accepted proposals and 255 verified rows. These timings include
separate 8k prefills and are not decode-rate claims. The MTP stream differed
from plain output. This first exactness failure violates R2 and invokes G3's
hard-stop rule; no 16k/20k or sampled cell was run, and no 30% claim is made.

The experimental `mtp.rs` generation runner and comparison example were
removed. No engine/CLI/chat/server MTP route remains. The separately scoped
long-prefill `forward_with_hidden` safety fix remains as a code change. The
encoded single-step assistant path passed its experimental early/wrapped
fixture run before cleanup. After cleanup, the attempted durable test was
redirected to the older host-controlled path; that path failed the wrapped
hidden fixture (max absolute error 0.96875 against a 0.05 bound) and its source
was restored. The fixture data remains for future use, but there is no durable
passing oracle test in the final tree. The assistant mutation suite and target
verifier divergence's exact root cause remain unresolved and are waived by this
no-go; do not claim the native assistant is incompatible or the verifier alone
is responsible. The final-row copy fix is committed as `e866e0b`.

## Reopened investigation — 2026-10-16

User authorized a follow-up to fix the exact-output mismatch and target 95%
proposal acceptance. User confirmed the metric is accepted proposal tokens /
all proposals issued, including proposals beyond the first rejection; report
per workload/context/mode. No production MTP code has been restored or changed.

Read-only tokenizer comparison of the pinned target and assistant
`tokenizer.json` files found identical 262,144-entry base vocabularies and
identical added-token ID/content pairs except target-only `<|video|>` at ID
258884. The frozen inputs are text-only, so a vocabulary ID mapping mismatch
does not explain this run. The differing tokenizer hashes alone were not
sufficient evidence of incompatibility.

Recovered the removed experimental `mtp.rs` runner from the local Codex session
transcript for inspection; did not put it back into the repository. It uses the
expected pending-token conditioning `[target_embed(pending), previous target
hidden]` at `next_position - 1`, drafts K tokens, then calls
`forward_verify_with_hidden([pending, drafts...])`. That verifier had been
implemented via `HeadPick::Rows` (multi-row target forward) and the pilot only
compared the completed stream. It did not capture the first mismatch or compare
each verifier row and retained cache with sequential decode. Therefore a
batched-vs-sequential numerical/state discrepancy is a credible suspect, not a
confirmed cause.

Ran the existing GPU regression on the installed Gxma-repacked target:

```bash
scripts/gpuq status
scripts/gpuq try -- env \
  KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-repacked" \
  CARGO_TARGET_DIR=/tmp/kaplumba-mtp-investigate-target \
  cargo test --release -p kaplumba-engine --test dflash_verify_head \
  batched_m3_matches_sequential_at_dflash_prompt_token_77 \
  -- --ignored --exact --nocapture
```

Result: pass. At the test's short natural prompt, all three M=3 batched greedy
rows matched sequential decode (row max-logit deltas 0.080078, 0.062500,
0.044922); retracted continuation matched, and repeated one-accepted/two-
rejected M=3 rounds matched through output token 79. This disproves the blanket
claim that M=3 batched verification always changes target decisions, but it
does not cover the pilot's 8k prompt, native assistant cache views, or complete
MTP rounds. The 95% acceptance target remains unmeasured.

Post-run `scripts/gpuq status`: no holder, queue empty, 1.3 GiB top-unused,
3,244 MiB swap. Do not start another model process until the resource snapshot
improves or the user explicitly directs a forced diagnostic run. T17 must add
per-round traces and a sequential-vs-batched comparison at the failing 8k
fixture; fix only the first fault that comparison identifies.

Subsequent source audit of the recovered prototype found a concrete candidate
for the long-context mismatch: its `DrafterScratch` sliding-position buffer
contained 1,024 entries, but the engine sliding cache can reach
`sliding_window + prefill_chunk` = 2,048 slots at current defaults. It does not
grow to the 8k prompt length; `key_count(false)` is capped by capacity. The
assistant online-attention kernel indexes positions through `key_count`, so a
2,048-slot view can exceed that buffer and read invalid position metadata. The
isolated reconstruction now
passes the live `kv.positions` buffer and uses the real `n-1` query position;
it compiles with `cargo check --release -p kaplumba-engine --example
native_mtp_compare` using `CARGO_TARGET_DIR=/tmp/kaplumba-mtp-debug-target`.
This has not been exercised on the 8k GPU fixture and is not yet confirmed as
the first divergence. Current `gpuq status` reports 0.9 GiB top-unused and
3,228 MiB swap, so the full diagnostic remains gated by the repository's GPU
resource rule. The experimental runner now counts all generated proposals,
including proposals left unverified after a first mismatch.

## Reopened diagnostic result — 2026-10-16

Committed the opt-in diagnostic scaffold as `2b25c7d` on the user's current
branch. It adds shared GPU KV views, a caller-encoded assistant forward, target
verification hidden rows and `native_mtp_compare`; ordinary generation, chat,
CLI and server do not select it. Corrected the recovered assistant's
1,024-entry sliding key-position array to use the target cache's actual
`positions` buffer. The affine encoded call must use `dispatch_groups_params`
with three separate 4-byte constants because `affine4_gemv` declares three
independent constant slots. Packing them in one slot yielded `[0,0,0,0]`; the
focused test failed against `[15872,15872,15872,15872]`, then passed after the
fix. Restored `affine_gemv` suite: 2/2 passed; CPU `mtp::tests`: 2/2 passed;
release example build succeeded.

At the frozen 8k prose fixture, greedy K=3, 33 tokens, and
`KAPLUMBA_NO_PIPELINE=1`, exact output matched serial target decode across 17
rounds (15 accepted, 47 proposed = 31.91%). This is below the confirmed 95%
gate, but is provisional pending validation of the assistant recurrence.
The same prefix under default pipelined `generate_gpu` first differs at output
index 32 (pipeline: 600; serial/MTP: 532). Replaying the accepted prefix
sequentially produces 532, and batched row zero equals a sequential step on the
same cache through the run. The default pipeline discrepancy is a separate
unresolved issue. T17 remains open because assistant recurrence vs pinned
oracle, exact cache-state comparison and row/order mutations were not
completed. Detailed commands/results:
`evidence/followup_8k.md`.

### Evidence correction — KV fixture layout, 2026-10-16

This evidence correction supersedes the earlier interpretation. The earlier
assistant-vs-oracle harness transposed the frozen K/V
fixture arrays. The files are already in engine order
`[position][kv_head][head_dim]`. With raw layout, host assistant hidden output
differs from the frozen oracle by max absolute `0.015625` (within the existing
`0.05` bound); the earlier `0.96875` wrapped error was a harness artifact, not
evidence that the assistant recurrence is wrong. A temporary GPU comparison
test was drafted against the corrected layout but was not run: the current
`gpuq status` reports 3.8 GiB top-unused, below the 14 GiB load gate. The test
file was removed without running it. Thus the encoded assistant oracle,
recurrent multi-step oracle, and acceptance after correct conditioning remain
unverified.

The 8k result remains a valid observation about the diagnostic run:
15/47=31.91% under the user's denominator, and exact token output versus
serial non-pipelined target decode. It is not yet a valid final claim that the
installed assistant fails R9, because its recurrence has not passed the
correctly laid out oracle and the default production pipeline diverges from
serial decode at token 32 (600 vs 532). The recovered 1,024-slot position
buffer was too short for the 2,048-slot long-prefill view, but no controlled
before/after isolates it as the original cause. The affine scalar-binding bug
was introduced in the diagnostic reconstruction, not proven present in the
removed original prototype.

Next discriminating steps, in order: (1) when the GPU load gate permits, run
the corrected early/wrapped encoded oracle using raw K/V and verify hidden,
post-projection and logits; (2) compare several recurrent assistant steps,
including the exact target-hidden/token pairing and absolute positions, against
the pinned MLX reference; (3) compare the same prefix's pipelined production
target rows/cache with serial target decode at and around token 32; (4) only
after those pass, remeasure accepted/proposed counts at K=3 and then inspect
per-depth survival for K=1..5. If the assistant oracle passes but acceptance
remains low, the likely remaining problem is proposal quality/conditioning,
not target verification. Do not broaden to throughput until target exactness
and assistant recurrence are established.

### T17 diagnostic harness work — 2026-10-16

Added `crates/engine/tests/native_mtp_assistant.rs` with mandatory early and
wrapped frozen fixtures. It uses the fixture KV arrays in raw engine layout
`[position][kv_head][head_dim]`, applies the recorded target embedding scale,
and compares GPU plus host hidden, post-projection and assistant logits to the
oracle. The prior temporary draft had this corrected layout but was never run;
this durable version is likewise not yet run. It compiles with:

```bash
CARGO_TARGET_DIR=/tmp/kaplumba-native-mtp-target cargo test --release \
  -p kaplumba-engine --test native_mtp_assistant --no-run
```

Added `crates/engine/tests/native_mtp_pipeline.rs` to compare the frozen 8,192-
token prompt under default pipelined and serial greedy target generation in
one process and one binary. It records both token streams and the first
mismatch. It compiles with:

```bash
CARGO_TARGET_DIR=/tmp/kaplumba-native-mtp-target cargo test --release \
  -p kaplumba-engine --test native_mtp_pipeline --no-run
```

Both no-run builds passed. `rustfmt --edition 2024 --check` passed after
formatting. No model process was launched: the latest `scripts/gpuq status`
reported 3.8 GiB top-unused, below the required 14 GiB load gate. T17 is still
open; no oracle, pipeline comparison, mutation, or acceptance result is
claimed.

Capacity audit correction: `PREFILL_CHUNK=1024`; sliding growth asks for
`sliding_window + prefill_chunk` (2,048 slots for Gemma) and
`key_count(false)` never exceeds cache capacity. The recovered 1,024-entry
position array was too short, but the earlier 8,192-entry overrun description
was incorrect. `shared_kv_views()` exposes the actual ring positions buffer;
the diagnostic scaffold uses it. The available evidence still does not
establish that this defect caused the token divergence.

### Wrapped assistant mask correction — 2026-10-16

The durable raw-layout assistant oracle passed early but failed wrapped when
both attention implementations used the RoPE query position as the mask
position. Wrapped errors were GPU hidden/projection/logits `1.0/0.8046875/0.91796875`
and host `0.96875/0.8125/0.91796875`. The fixture has 1,024 sliding keys at
absolute positions 3072..4095 and `kv_valid_len=4096`; MLX assistant source
`~/.local/share/uv/tools/mlx-vlm/lib/python3.13/site-packages/mlx_vlm/speculative/drafters/gemma4_assistant/masks.py`
uses a local sliding query offset capped at `kv_len`, separate from the RoPE
position. With local q=1024 and local keys 0..1023, strict `< window` masks
key 0. The pinned source hashes are in `evidence/native-assistant/manifest.json`.

Changed `DrafterModel` to preserve RoPE position `position` while supplying
`valid_end` / `position + 1` as the attention mask position. GPU input now
requires `position + 1 == valid_end`. The wrapped case then passed on both
host and GPU: hidden/projection/logit max errors `0.03125/0.03125/0.03125`
(GPU) and `0.03125/0.03125/0.025390625` (host). Early remained within the same
pinned tolerances (`GPU 0.0234375/0.026367188/0.03125`; host
`0.015625/0.03125/0.02734375`).

Mutation proof: temporarily set the GPU attention mask position back to
`position`; the oracle failed specifically at wrapped hidden max abs `1.0`
(exit 101). Restored `valid_end`; the oracle passed. Command:

```bash
scripts/gpuq try -- env CARGO_TARGET_DIR=/tmp/kaplumba-native-mtp-target \
  KAPLUMBA_DRAFTER_DIR="$HOME/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit" \
  cargo test --release -p kaplumba-engine --test native_mtp_assistant -- \
  --ignored --exact encoded_assistant_matches_early_and_wrapped_oracle --nocapture
```

The frozen 8k plain-target pipeline-vs-serial test also reran and still failed
at token 32: pipeline chose 600, serial chose 532. It completed both 40-token
greedy streams in 218.27s with the target model loaded once. This is a separate
unresolved target path issue; the assistant mask change cannot affect that
comparison.

Acceptance was rerun after the mask fix using the same 8k prose prompt,
greedy K=3, 33 outputs, and serial target path: 13 accepted / 51 issued =
25.49%, exact output, 19 rounds. This is lower than the earlier 15/47
measurement; the former assistant mask let one extra oldest sliding key into
the wrapped window. The short-context gate was then run as requested. The
starter prompt ended at EOS after 4 outputs with 3/6 accepted (50%), too few
proposals to judge. A fixed open-ended prompt (`Write a short story about a
lost robot who finds its way home. Begin:`), 40 outputs, issued 55 proposals
and accepted 20 (36.36%); output exactly matched plain decode. Plain took
3.296s / 12.14 tok/s and MTP took 6.398s / 6.25 tok/s, diagnostic timings
under paging and not a throughput claim. The short-context 95% gate fails, so
per the updated R9 workflow do not rerun 8k or broaden the matrix until that
gate is met. The current installed assistant and correct recurrence do not
approach 95%; no denominator, prompt, or proposal-count change is justified.
All model runs used `scripts/gpuq status` and `scripts/gpuq try --`.

### Sampled acceptance diagnosis — 2026-10-16

The short fixed prompt was rerun at target temperature 1.0/top-k 64/top-p .95
with the installed assistant. An initial sampled MTP implementation proposed
assistant argmax tokens and compared against target sampled tokens; it was
wrong for sampled exactness. Sampling assistant tokens with a cloned target RNG
made fixed-seed output identical but reached only 16/65 = 24.62% at K=3, so it
was not retained as the sampled algorithm.

Replaced the sampled walk with distribution-exact p/q acceptance and
`max(p-q,0)` residual correction. `Sampler::distribution` applies target or
assistant temperature/top-k/top-p and normalizes the retained support.
Assistant RNG is independent and configurable (`draft_temperature`,
`draft_top_p`); target temperature/top-k/top-p remain unchanged. Fixed-seed
sampled tokens are not expected to equal ordinary decoding under rejection
sampling, though the marginal target distribution is preserved. Algebraic
tests verify accepted mass plus residual correction reconstructs target p.
Mutation proof: swapping p-q to q-p failed the residual test with two tokens
instead of one; restoring p-q passed. A statistical end-to-end distribution
test is still outstanding.

Measured acceptance/results are recorded in
`evidence/sampled_acceptance_2026-10-16.md`. Longest short-context result is
K=1, assistant draft temperature 0, 87/168 = 51.79% over 256 outputs; K=1
avoids the unverified proposal suffix. The MTP arm ran at 7.61 tok/s versus
14.39 tok/s plain in that run. Short 40-token runs ranged from 26.98% to
77.27%; they are too small for a stable rate. Assistant temperature 0/.1/1
and top-p .95/1 did not approach 95%. The durable one-step early/wrapped MLX
assistant oracle passed at max errors <=0.03125. Since K=1 only uses one
assistant step per round, a within-round recurrent-state error cannot explain
the K=1 result. The specified assistant/target pair currently misses the 95%
short-context bar; do not proceed to 8k or claim this objective passed.

### Proposal sweep and pair mismatch evidence — 2026-10-16

An opt-in sweep over assistant temperature/top-k/top-p found estimated overlap
at most 0.6725 on 37 issued proposals; the temperature-only sweep topped out
at 0.5429 on 82 proposals. The best 256-output actual run was K=1,
draft temperature .5/top-k 64/top-p 1.0: 93/162 = 57.41%; plain 14.33 tok/s,
MTP 7.92 tok/s. Tuning the sampler policy is not closing the gap or producing
a decode win. See `evidence/sampled_acceptance_2026-10-16.md` for the full
commands and limits of the overlap estimate.

Root-cause lead: the installed assistant README says it was split from
`google/gemma-4-31B-it-qat-q4_0-unquantized-assistant`; the active target is
the 3-bpw `Gxma-repacked` checkpoint, whose config and local provenance do not
record its upstream model ID. Google's Gemma docs pair each assistant with its
corresponding target and list the QAT assistant with the QAT target. The
original Gxma checkpoint is absent locally, so whether this is a true weight
lineage mismatch remains unproven. Historical `spec/mtp-40tps/tasks.md` had
already measured the same installed assistant against Gxma: target temp 1/top-k
64 reached only .600 accepted proposals/round, with the first draft in target
top-5 only 63% of the time. That older harness is corroborating proposal-
quality evidence, not a directly comparable rate due to its older algorithm.

The current p/q sampler audit found the target distribution follows configured
temp/top-k/top-p and correction is normalized `max(p-q,0)`. No 8k run should
occur before the short-context threshold. The matching QAT target is not
installed; testing it would require the spec's current download/target-change
restriction to be lifted. User approval requested asynchronously.

### Fixed-seed sampled stream and sequential verifier — 2026-10-16

The user's explicit requirement is byte-identical sampled token IDs for a fixed
seed, so T21's p/q path is superseded. `generate_native_mtp` now clones the
target sampler's current RNG state per round, changes only the clone's proposal
policy, samples proposals from the same uniform sequence, then advances only
the target sampler while verifying. The clone is recreated next round, which
discards RNG draws for unverified draft suffixes. The comparison example now
requires sampled ID equality as well as greedy equality.

The batched target verifier cannot establish this invariant: the short 48-token
diagnostic measured row-zero batched-vs-sequential logit differences up to
0.107422 and sampled-token differences at position 55 (506 vs 1061) on the same
RNG state. The 256-token batched run first diverged at generated token 40. For
valid acceptance/exactness measurement, `mtp.rs` now verifies targets one row
at a time through `forward_with_hidden`; it exactly matched plain sampled IDs
for 256 outputs. This path is a diagnostic correctness route and is slower
than plain decode. The exact-seed policy sweep estimates at most 52.67% agreement
for draft temp 0 on its reached rows; the actual rate was 87/168 = 51.79%.
At draft temp 1 the actual was 84/171 = 49.12%. 95% remains unmet.

The local cache scan found only the assistant checkpoint, not its matching QAT
target. Gxma's source checkpoint is absent; don't claim mismatch proven. No 8k
run is allowed before short context reaches 95%. Commands/results are in
`evidence/sampled_acceptance_2026-10-16.md`.

### Calibration path authorized by active 95% objective — 2026-10-16

The active objective is at least 95% accepted/proposed while preserving exact
sampled IDs. Sampler-only tuning is exhausted at 51.79% actual / 52.67%
estimated common-uniform agreement. The native-MTP spec's earlier blanket ban
on retraining would make that objective unreachable with the measured base
assistant, so the scope is amended to allow a low-rank target-calibration
adapter on the *installed assistant only*. Gxma-repacked and the base assistant
files remain fixed and read-only; no alternate model or target-forward proposal
shortcut is allowed.

The adapter is `z = z_assistant + c + (h*A)*B`, where `h` is the assistant's
existing 1024-wide normalized pre-head hidden and `c` is a trainable per-token
offset. Training labels are sparse exact
target distributions from Gxma at temp1/top-k64/top-p.95, captured on target-
generated histories. The held-out gate is same-RNG acceptance plus exact token
stream equality. T24-T27 cover export, scratch MLX training, Rust inference
application, and the short-context gate. Scratch trainer code stays outside the
repository; project-side code stays Rust/Metal. No 8k run until held-out short
context reaches 95%.

### Calibration exporter and trainer scaffold — 2026-10-16

Added `crates/engine/examples/native_mtp_calibration_export.rs`. It runs the
installed target and assistant on short prompt continuations, recording the
assistant's 1024-wide final-normalized feature, target top-k/top-p probability
support, and raw assistant logits over the target/assistant raw top-256 union
(maximum 512 candidates). Prompt IDs are split at an explicit
`--train-prompts` boundary in the data header, so held-out prompts are excluded
from training. Record schema is KCAL1: 8-byte magic, five little-endian u32
header fields (feature width, vocab width, prompt count, training-prompt count,
record count), then per-row prompt/position u32s, 1024 f16 features, candidate
count u32, and `(token u32, assistant_logit f32, target_probability f32)` rows.
No full-vocabulary logits or target corpus labels are written.

`CARGO_TARGET_DIR=/tmp/kaplumba-native-mtp-target cargo check -p
kaplumba-engine --example native_mtp_calibration_export` passes (pre-existing
workspace warnings remain). `/tmp/train_native_mtp_calibration.py` parses this
schema and implements rank-r soft-target calibration plus same-uniform held-out
agreement evaluation; it passed a synthetic KCAL1 smoke dataset with MLX 0.32.0
(rank 2, two train/two held-out records). This is scaffold validation only,
not model evidence. The exporter and trainer have not yet processed real model
records. Last GPU status: 1.1 GiB top-unused and 4.26 GiB swap, below the
required 14 GiB threshold; no model was loaded for this stage. No 8k run.

The calibration exporter schema was revised to KCAL2 before T24 completion:
records now include `pending_token` and `sampled_next_token` before the 1024
f16 feature. Initial EOS prompts emit no row. The trainer checks per-prompt
position continuity, previous-sample/current-pending identity, sampled-token
membership in the target support, candidate uniqueness, target probability
normalization, finite values, and exact file length. Deliberate truncation,
broken-chain, unsupported-sample, and bad-magic mutations all failed. A 128-row
real export passed parsing; the full 66-prompt export then passed all checks
with 6,268 records (3,004 train/3,264 held out). Evidence and hashes are in
`evidence/calibration_2026-10-16.md`.

Real held-out optimization remains a no-go for the 95% gate so far. Initial
same-seed agreement was 64.48%; rank16 + per-token offset reached 65.12%, rank64
reached 65.81%, rank256 reached 64.78%, rank512 did not improve, and rank64 GELU
reached 65.30%. Distribution maximal-coupling overlap was 66.66% before
adaptation. The best adapter is not integrated, and no 8k run was made. The
installed assistant README says its weights were split from
`google/gemma-4-31B-it-qat-q4_0-unquantized-assistant`; the live Gxma checkpoint
does not record its upstream source. The user fixed Gxma as the target; no
paired QAT target may be substituted. The current low-rank adapter only
consumes assistant hidden state. T28 broadens calibration to the proposal-time
target embedding and prior target hidden already present in the MTP input, while
preserving the fixed checkpoint pair. KCAL3 reached 65.5% held-out at best from
64.64% base despite 16,283 rows; rank64, nonlinear rank256, and rank512 did not
improve it. Next, include `DrafterStep.last_hidden` (the 5376-wide state used by
the tied vocabulary projection) in KCAL4; the current exporter only writes the
1024-wide assistant final norm.

Additional rank-256 in-sample diagnostic reached 83.47% on training records but
64.51% on held-out records at step 2,500; best held-out checkpoint was 64.90%.
This confirms overfitting rather than enough latent capacity in the current
adapter. It does not prove the assistant itself cannot reach 95% with a paired
target or a different training method.

### KCAL4 metric audit and continued short-context work — 2026-10-16

The user's active instruction is to continue short-context work until exact
accepted/proposed reaches 95%; no 8k run is authorized before that. Updated
R9/T19 to continue in-scope data/calibration experiments after a miss. Added
T30 for independently seeded target continuations on training prompts while
retaining the original held-out prompt/seed rows.

Acceptance diagnostics were separated: held-out shared-uniform agreement was
63.99% base and 65.01% with rank-128 GELU; p/q maximal-coupling overlap was
66.12% base and 67.19% with the adapter. Neither is the required end-to-end
accepted/proposed count. The actual exact-stream run remains 87/168 = 51.79%.
Assistant top-64 support contains 97.12% target mass, so support alone is not
the limiting factor. Rank128 train/held overlap was 72.23%/67.19%; rank256 was
85.02%/67.06%, indicating overfit.

Sample-conditioned rank64 trained for 500 steps with 8 uniforms/row reached
64.61% held-out same-uniform matching. A second 2,000-step fit with 16
uniforms/row, uniform feature scale 20, GELU and LR 3e-4 reached 64.48% best
(initial 64.04%). Per-block feature scaling using measured standard deviations
(pending embedding 1.5886, prior target hidden 4.7279, assistant post-projection
3.5168, assistant norm 4.3057) did not improve rank128 GELU held-out overlap:
best 67.07%, same as the unnormalized run. Scripts and adapters remain in
`/tmp` and `~/.kaplumba/drafters/`; no project decode path was changed.

Tokenizer audit found the target and assistant tokenizer model, pre-tokenizer,
normalizer and decoder identical. The sole `tokenizer.json` added-token
difference is target-only `<|video|>` at ID 258884, irrelevant to these text
fixtures. Both configs have vocab size 262,144 and compatible Gemma4 text
dimensions; this does not disprove target weight-lineage mismatch.

The KCAL4 merge tool `/tmp/merge_kcal4.py` passed a self-merge/parser check and
preserves held-out rows only from the base export. Additional model exports
have not run: `scripts/gpuq status` repeatedly reports 4.9-8.8 GiB top-unused,
below the required 14 GiB. Retry `scripts/gpuq status` before loading either
checkpoint. Do not bypass this gate. Next productive step once memory is
available: export at least two more seeds for the first 32 training prompts,
merge them with the original held-out half, train a same-uniform sample head
and an unconditioned target-distribution head, then evaluate on the untouched
held-out half. No 8k run or adapter integration until the short-context gate
passes.
