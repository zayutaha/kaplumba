# T3 initial held-out trace capture

Date: 2026-11-03. This bounded capture uses the native T2a build from Splash
`a971260` (build ID `src-d6cd869d721ef124cc1261ee0a2367bf6207650e01d6cdf6fe3463cbad24c511`,
binary SHA-256 `54aed1d9a8ceede046a4971a79bb1f69b433003c45d467383653416ddeebdaaa`,
`splash.metallib` SHA-256
`394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`,
`host-step.metallib` SHA-256
`9f94af73a1a7ab440d381268281989cb80698b3921ebec95772e2b889fc54ffb`), the
pinned model and draft in [`../t0-identity.md`](../t0-identity.md),
the one-lane bounded-read-ahead profile, 8,192 context limit, INT8 KV and FP32
state. The trace headers identify native process PID `70900`. Two requests ran
in the same process: the existing 127-token field-guide prompt (1,024 outputs)
and an independent 48-token cache-design prompt (256 outputs), for 1,280 actual
outputs total. Both fit the 8,192-token context.

## Validation

The six raw traces end with `truncated:false`, zero dropped records, and carry
the same PID. Streaming `iq3_trace_validate.rb` counts:

| Trace | Records | Uncompressed bytes |
|---|---:|---:|
| Decode cycles | 682 (680 real + 2 bootstrap) | 950,437 |
| Token batches | 684 | 63,939 |
| Batches | 806 | 139,862 |
| MoE routes | 36,864 | 128,616,342 |
| Predictor events | 29,920 | 1,368,465,583 |
| Slot events | 4,108,384 | 780,054,904 |

Token IDs in the token trace sum to 1,024 for request 1 and 256 for request 2;
offsets are contiguous, and both streaming responses report those same
completion counts. The predictor/route/decode join passed: 29,920 causal pairs,
239,360 rows, 680 real decode cycles and 2 ignored bootstrap cycles. The joined
file was 1,387,640,840 bytes with SHA-256
`73a25af63bc172bb5276c1e405e92e21266394de08e548f5ada9155c2e4cd3dc`; it is a
reproducible derived artifact, not an independent trace.

The trace validator command ran from the Kaplumba checkout:

```sh
ruby spec/splash-iq3-sustained-42-47tps/tools/iq3_trace_validate.rb \
  spec/splash-iq3-read-ahead-42-47tps/evidence/t3-traces/run1/{decode,tokens,batches,routes,predictor,slots}.jsonl.gz

```

The join ran from the Splash checkout at `b33cade` because the tool is not in
Kaplumba. Its inputs are gzip archived here; the original run used the
corresponding uncompressed `.jsonl` paths. To reproduce the join after
decompressing the archived sources:

```sh
mkdir -p /tmp/t3-traces
for name in predictor routes decode; do
  gzip -dc \
    "/Users/zayaantaha/coding/kaplumba/spec/splash-iq3-read-ahead-42-47tps/evidence/t3-traces/run1/${name}.jsonl.gz" \
    > "/tmp/t3-traces/${name}.jsonl"
done

# From the Splash checkout at b33cade:
ruby dev/tools/expert_predictor_join.rb \
  /tmp/t3-traces/predictor.jsonl \
  /tmp/t3-traces/routes.jsonl \
  /tmp/t3-traces/decode.jsonl \
  --output /tmp/t3-pairs.jsonl
```

The join uses same-PID headers, exact score bits, row/lane/request identities,
verify masks and timestamp order to establish prediction causality. The generic
validator was tested with deliberate truncation and PID-mismatch sabotage; the
expected failure messages were observed and the original checks restored.

## Rates and limits

The trace-on requests measured 8.249 and 8.254 tok/s, with demand source reads
of 238,033,108,992 and 58,473,562,112 bytes. A separate untraced 1,024-output
request measured 8.957 tok/s and 239,439,855,616 demand source bytes. This is
not an interleaved trace-cost A/B: trace output is large and likely perturbs
execution. None of these short rates establish the 42/47 target. Swap stayed
at 1,065.06 MiB during the traced run. The engine governor and backend
allocation counters are not OS `phys_footprint`; footprint and OS physical-I/O
were not measured.

A first pilot with 128 MiB slot/predictor caps demonstrated truncation (702,344
slot events; 2,935 predictions and 27,337 dropped predictions). It is retained
under `cap-pilot/` as a rejected sizing run. The accepted capture uses explicit
2 GiB slot/predictor caps and is about 2.1 GiB uncompressed. All raw traces are
kept for replay as gzip JSONL. The archived files and compressed SHA-256 are:

| File | SHA-256 |
|---|---|
| `run1/decode.jsonl.gz` | `3dc55acad5a0178193f4b50ee273950d84e2b0186f4a5981c6bc70bc2e989dd6` |
| `run1/tokens.jsonl.gz` | `5671828ea35ae2a5b407ad66503902a94d44e8c2fc5cd94a00140291c69ac6e4` |
| `run1/batches.jsonl.gz` | `7ed2dcde334b2b1ad5268444ba4b55d7d05cbc278e6362a6a68601814bed0746` |
| `run1/routes.jsonl.gz` | `1e67f83063a4ac0e8aa7af8cd1fe4fc72a0bfdcca0325dc902572144ddd6b47d` |
| `run1/predictor.jsonl.gz` | `5ef0409a005e7934a387723d44bd221b5b04bc3129a61d6a5ba6b5b98fa0e7d3` |
| `run1/slots.jsonl.gz` | `d8811f5d287cd9bf761bb4bc1c57160e0deeedfc1fd710bbbbd4a7765882bd90` |
| `run1/pairs.jsonl.gz` | `034c6cffaac620e94b0b9013cb6eaa1169b91dc3ea75f52dd7f5ba4954b690e6` |
