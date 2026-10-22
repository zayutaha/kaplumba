# T14 — Exact K4 fused-QKV qualification

The opt-in K4 fused-QKV decode route is bit-exact on the verified checkpoint
for this fixture, but its release CLI decode gain did not reach the 5% minimum
for retaining a speed change. Keep it opt-in; do not change the default.

## Exactness

Checkpoint: `~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020`.
Prompt: `Hey` (14 tokenizer IDs). K4 exact GEMV and transform reuse were enabled
for both arms; only `KAPLUMBA_K4_FUSED_QKV_EXPERIMENT` differed. The checkpoint
was loaded with `KAPLUMBA_FORCE_LOAD=1` because admission reported
`safe_context=0`; requested unique hot pages all locked (16,059,351,040 B,
zero evictable). The fused arm also ran with `KAPLUMBA_TRACE_GEMV=1`, which
printed `linear_gemv_ishizuki_k4_fused_qkv_exact`.

The baseline and candidate produced identical prompt logits, all nine captured
decode rows of 262,144 logits, and all ten greedy token IDs. This is exact
FP16-logit equality for this checkpoint run. The evidence arrays are
`baseline-transform-reuse.json` and `fused-traced.json`. The comparator test
passed; changing one candidate prefill logit made it fail with
`prefill logits differ`, and the restored data passed again. The existing
five `model::qkv_sign_tests` passed, covering opt-in guards, exact K4 descriptor,
prepared transform rows, missing V, precomputed-norm exclusion, and invalid
shared signs. Prior routing sabotage evidence is in
`spec/4bpw-decode-15_8/implementation_notes.md` (F11b/F11c).

A separate release CLI run used temperature 0.7 and seed 7129; the 32 generated
sampled tokens matched exactly. Full output is in `sample-baseline.log` and
`sample-fused.log`.

## Forced-load application screen

Release binary SHA-256:
`658b4a8f02e8f3aeb21393a03b4b0f86cac2aa83fdd4a0fcbfb5e677ab336ed2`.
All six runs used the same binary, checkpoint, 23-token prompt, 16,384 context
ceiling, 200-token maximum, greedy decoding, exact K4 GEMV and transform reuse.
Each arm was started via `scripts/gpuq try --`; force loading was intentional
per the user's instruction. Three A/B/A samples are stored in `speed-*.log`.
All generated the same 127-token response and stopped on EOS.

| Metric | Baseline median | Fused median | Difference |
|---|---:|---:|---:|
| Decode | 13.563 tok/s | 13.697 tok/s | +0.99% |
| Prefill | 16.226 tok/s | 16.239 tok/s | +0.08% |
| TTFT | 1,418.590 ms | 1,416.764 ms | −0.13% |

Baseline decode readings were 13.543/13.567/13.563 tok/s (0.18% range relative
to the low reading). Paired decode gains were +1.40%, +0.80%, and +0.99%. The
decode improvement is repeatable in this small forced screen, but is below the
spec's 5% minimum; neither prefill nor TTFT moved meaningfully. No default
change is justified.

This is not normal-admission or 20k qualification. GPUQ pre-run snapshots showed
about 0.8–1.0 GiB top-unused and approximately 3.2 GiB system swap; swap snapshots
after the repeated runs were about 3.19 GiB. Process-level swap was not measured.
The run therefore supports a forced diagnostic comparison only. It does not
close the memory acceptance gate.

## Reproduction

Build and test:

```sh
cargo build -p kaplumba-cli --release
cargo test -p kaplumba-engine --lib model::qkv_sign_tests -- --nocapture
KAPLUMBA_QKV_BASELINE_EVIDENCE="$PWD/spec/4bpw-load-pressure-and-speed/evidence/t14/baseline-transform-reuse.json" \
KAPLUMBA_QKV_CANDIDATE_EVIDENCE="$PWD/spec/4bpw-load-pressure-and-speed/evidence/t14/fused-traced.json" \
cargo test -p kaplumba-engine --test k4_fused_qkv_full_model \
  full_model_qkv_prefill_and_decode_logits_match_exactly -- --exact
```

Model runs use the ignored `emit_full_model_qkv_decode_logits` test from
`crates/engine/tests/k4_fused_qkv_full_model.rs`, once per process, with
`KAPLUMBA_FORCE_LOAD=1`, `KAPLUMBA_K4_COLMAJOR_W2_EXACT=1`, and
`KAPLUMBA_K4_TRANSFORM_REUSE=1`; add
`KAPLUMBA_K4_FUSED_QKV_EXPERIMENT=1` only for the candidate. Run
`scripts/gpuq status` before every load, then execute through `scripts/gpuq try --`.

The release speed invocation for each log was:

```sh
env KAPLUMBA_K4_COLMAJOR_W2_EXACT=1 KAPLUMBA_K4_TRANSFORM_REUSE=1 \
  KAPLUMBA_FORCE_LOAD=1 KAPLUMBA_CONTEXT_LIMIT=16384 \
  ./target/release/kaplumba \
  --model "$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" \
  --prompt 'Why does the sky look blue? Explain briefly.' \
  --max-new-tokens 200 --temperature 0 --metrics
```

For A, unset `KAPLUMBA_K4_FUSED_QKV_EXPERIMENT`; for B, set it to `1`. The
sampled-output check used the same command with `--max-new-tokens 32
--temperature 0.7 --seed 7129`. A future acceptance run still needs the larger
sample count and normal workload admission defined by R9/R10.
