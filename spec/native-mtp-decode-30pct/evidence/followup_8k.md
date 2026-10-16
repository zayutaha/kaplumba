# 8k native MTP correctness and acceptance follow-up

Date: 2026-10-16. Diagnostic code commit: `2b25c7d`.

## Finding

### Corrected oracle-fixture interpretation

The large host assistant/oracle errors reported in an earlier follow-up were
caused by the diagnostic harness transposing the frozen K/V arrays. The
fixtures already use the engine's `[position][kv_head][head_dim]` layout. With
the raw layout, the host hidden-state comparison reports max absolute error
`0.015625`, within the existing `0.05` diagnostic bound. Therefore the earlier
wrapped-position error `0.96875` is invalid evidence against the assistant.
The encoded GPU path has not yet been rerun with this corrected fixture
interpretation, so a passing assistant oracle is not established.

The newly recovered 1,024-entry position buffer was too short for the
engine's sliding-cache view, but the earlier description of an 8,192-entry
view was wrong. With defaults, `ensure_sliding_capacity` grows the sliding
cache only to the window plus the incoming prefill chunk (2,048 slots), and
`key_count(false)` is capped at that capacity. The metadata read still
overruns the 1,024-entry prototype array; passing the live positions buffer
fixes that structural defect in the diagnostic scaffold. No controlled
before/after run isolates it as the cause of the original stream divergence.
The packed affine-constant binding was a separate bug in the reconstructed
encoded diagnostic and is not evidence about the original prototype.

### Acceptance probes that cannot be used as evidence

An older acceptance probe is documented in `crates/engine/src/model.rs` as
reading target embeddings through an incorrect host mirror. The embedding
table can be offloaded or BF16; direct indexing produced invalid
`-inf`/`NaN` assistant inputs and a reported zero acceptance.
`TextModel::embedding` now reads using the actual buffer offset/type and
applies `sqrt(hidden_size)` scaling. Treat the old zero as a probe failure,
not assistant quality evidence. The earlier acceptance example also
renumbered retained KV positions and used the wrong pending-token/hidden
pairing, so its nonzero rates are not trustworthy either.

There is a separate metric/contract concern for sampled decoding. The current
round runner greedily proposes but independently draws target tokens; it only
accepts when those IDs match. For a target distribution `p`, the first
proposal's match probability is `p(argmax(p))`, which is not generally close
to 1.0. This path preserves the target draws, but a 95% sampled acceptance
requirement may be incompatible with deterministic argmax proposals. User
confirmation is pending on whether R9's 95% bar includes sampled mode. Do not
alter the sampling contract or reinterpret the metric while that is open.

The removed assistant prototype allocated 1,024 sliding key-position entries,
but a long-prefill target cache can expose 2,048 slots at the default chunk and
window sizes. The online-attention kernel indexes positions through
`key_count`; the old prototype therefore had an out-of-bounds metadata read
and could apply invalid attention masks. The diagnostic now borrows the
cache's real `positions` buffer and passes query position `n-1` directly. This
confirms a structural defect in the recovered prototype. It does not, by
itself, prove that this defect caused every previous output mismatch.

The first diagnostic run also found a reconstruction error in the new encoded
affine GEMV call: it bound the three scalar constants as one packed buffer,
while `affine4_gemv` declares separate constant slots. The result was draft
token `0` on every step. A focused kernel test failed under this mutation with
`left: [0, 0, 0, 0]`, `right: [15872, 15872, 15872, 15872]`. Binding the three
slots separately restored the test. The corrected `affine_gemv` suite passed
2/2 tests. This was a diagnostic reconstruction fault, distinct from the
recovered prototype's position-buffer defect.

## Exactness and acceptance

Using the frozen prose fixture `fixtures/prose-8192.txt`, K=3, greedy decoding,
and 33 requested output tokens:

- `KAPLUMBA_NO_PIPELINE=1`: plain decode and corrected diagnostic MTP returned
  identical 33-token streams over 17 rounds. It issued 47 proposals, accepted
  15, and left the remainder rejected or unverified: **15/47 = 31.91%**.
- This diagnostic rate is 63.09 percentage points below the confirmed 95%
  threshold. It is **not yet a valid final R9 verdict**: the corrected encoded
  assistant-vs-oracle run has not passed, and the target comparison was made
  against serial decode while the production pipeline differs at token 32.
  Do not call the installed assistant intrinsically incapable based on this
  measurement.
- With default pipelined plain decode, the stream differs at output index 32:
  pipelined plain selected token `600`, while the serial target/MTP route
  selected `532`. A one-row batched-vs-sequential comparison within the MTP
  cache was exact through the run; a sequential replay of the same accepted
  prefix also selected `532`. The default pipeline discrepancy is therefore
  separate from the long-context assistant-position read and remains
  unresolved. No ordinary decode change was made.
- These runs were correctness diagnostics under elevated system swap. Their
  elapsed times are not throughput evidence. No 30% speedup is claimed.

## Commands and validation

The model-loading comparison used the mandatory queue and the isolated
worktree binary:

```bash
scripts/gpuq status
scripts/gpuq try -- env KAPLUMBA_NO_PIPELINE=1 KAPLUMBA_MTP_TRACE=1 \
  /tmp/kaplumba-mtp-debug-target2/release/examples/native_mtp_compare \
  --prompt-file spec/native-mtp-decode-30pct/evidence/fixtures/prose-8192.txt \
  --max-new-tokens 33 --proposals 3
```

Result: `mtp generated=33 rounds=17 proposed=47 accepted=15
acceptance=0.3191`; final line `token stream exact: true`. The default-pipeline
comparison was the same command without `KAPLUMBA_NO_PIPELINE=1`, using 40
tokens; it first diverged at output index 32. The complete no-pipeline run log
with round traces and both token streams is in
`followup_8k_nopipeline.log`.

Kernel mutation validation and restoration:

```bash
scripts/gpuq try -- /bin/zsh -c 'cd /tmp/kaplumba-mtp-debug && \
  CARGO_TARGET_DIR=/tmp/kaplumba-mtp-debug-target2 cargo test --release \
  -p kaplumba-kernels --test affine_gemv \
  affine4_gemv_encoded_binds_each_scalar_constant_separately \
  -- --exact --nocapture'
```

With the packed-constant mutation, the test failed on the zero output shown
above. After restoring separate constant slots, both affine tests passed.
The engine example built in release mode; its two CPU-only `mtp::tests` passed.

The check `dflash_verify_head::batched_m3_matches_sequential_at_dflash_prompt_token_77`
also passed earlier, but it does not cover the 8k assistant path or default
pipeline discrepancy. T17's full recurrent assistant oracle comparison and
raw cache-state mutation suite remain incomplete. The diagnostic is not
product-integrated. The decisive next experiment is to compare every assistant
step and logits against the pinned MLX oracle using raw, position-major K/V,
then measure proposal agreement against a stable target path. At the time of
this update `scripts/gpuq status` reports 3.8 GiB top-unused, below the
repository's 14 GiB model-load gate; that oracle run was not started.

## Corrected wrapped mask and short-context gate — 2026-10-16

The assistant oracle is now validated at early and wrapped positions on both
host and GPU. At wrapped position 4095 (`kv_valid_len=4096`), the old path used
4095 for RoPE and attention masking, retaining sliding key 3072. MLX's local
window mask maps the query to offset 1024 and masks local key 0. The corrected
engine keeps RoPE at 4095 and uses mask offset 4096. See the matching pinned
source in `~/.local/share/uv/tools/mlx-vlm/.../gemma4_assistant/masks.py` and
the full numerical/mutation record in `implementation_notes.md`.

After that fix, the 8k greedy K=3 diagnostic produced an exact target token
stream but only 13 accepted proposals out of 51 issued (25.49%). This differs
from the earlier 15/47 (31.91%) because that run preceded the wrapped mask
correction. The pipeline-vs-serial target comparison remains divergent at
output index 32 (`600` vs `532`).

Per the user's updated sequence, the acceptance gate now starts with short
context. The starter prompt ended after four outputs due to EOS, producing only
6 proposals and 3 accepted (50%), which is too small to assess. The fixed
open-ended short prompt, 40 output tokens, generated an exact stream and issued
55 proposals, 20 accepted (36.36%). It did not reach the 95% threshold, so no
additional 8k run or broad context matrix should be started until a short
context cell reaches 95%.

Exact command for the meaningful short-context sample:

```bash
scripts/gpuq status
scripts/gpuq try -- env CARGO_TARGET_DIR=/tmp/kaplumba-native-mtp-target \
  KAPLUMBA_NO_PIPELINE=1 KAPLUMBA_MTP_TRACE=1 \
  /tmp/kaplumba-native-mtp-target/release/examples/native_mtp_compare \
  --prompt 'Write a short story about a lost robot who finds its way home. Begin:' \
  --max-new-tokens 40 --proposals 3
```
