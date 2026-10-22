# T16 long-history attention attribution

The ignored release probe `crates/engine/tests/k4_long_history_attention_profile.rs`
prefills exactly 19,872 tokens with the Gxma 4-bit checkpoint, then runs one
ordinary one-token forward at position 19,872. It explicitly force-loads the
checkpoint. The successful run pinned all 16,059,351,040 eligible weight bytes;
the OS admission estimate printed `safe_context=0` and the force warning, but
the request completed. The profile was reset after prefill so the report
contains exactly one recorded decode step.

The command was:

```sh
KAPLUMBA_TEST_MODEL="$HOME/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020" \
KAPLUMBA_CONTEXT_LIMIT=20000 \
KAPLUMBA_DECODE_PROFILE=kernel \
KAPLUMBA_DECODE_PROFILE_WARMUP=0 \
KAPLUMBA_FORCE_LOAD=1 \
scripts/gpuq try -- /usr/bin/time -l cargo test --release -p kaplumba-engine \
  --test k4_long_history_attention_profile \
  profile_attention_after_19872_token_prefill -- --ignored --exact --nocapture \
  --test-threads=1
```

Kernel-own total was 88.665 ms. Full-attention layers (10) took 8.572 ms
(9.67%); sliding-window layers (50) took 6.515 ms (7.35%). Together attention
took 15.087 ms (17.02%). The other largest categories were down projection
14.949 ms, up 14.304 ms, and gate 14.292 ms. The report's GPU span was 217.726
ms and is distorted by per-kernel instrumentation; do not treat it as an
unprofiled token latency. No existing mechanism qualifies under the exact-logit
restriction: `crates/engine/tests/attention_decode_flash_matches_split.rs`
explicitly permits 5e-3 FP16 tolerance because its simdgroup MMA changes the
summation order; `spec/decode-18tps-sustained/implementation_notes.md` reports
the query-head single-pass candidate is 8.2x slower than split-combine at
1,024 keys and that fewer split-KV workgroups were slower at long history. The
currently measured split schedule remains the production route.

The profile label is taken from each layer's `full_attention` flag and does
not change kernel selection or arithmetic. The checkpoint config identifies
full layers at indices 5, 11, ..., 59 (10 total), with the other 50 using a
1,024-token sliding window.

The first unreset run reported two accumulated steps and a 10.04% aggregate
attention share, so it is retained only as a harness diagnostic. The clean
single-step run is `profile.log`. It passed with one profile step and both
attention categories present. The test output also recorded `peak memory
footprint 45,253,184` from `/usr/bin/time -l`; this platform field is not the
Metal-inclusive budget metric and is not used as a model footprint claim.
