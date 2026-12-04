# Strata Qwen4 Metal screen (2026-12-05)

- Release: Strata 0.2.26 / engine component `strata-q4-lite` 0.1.74, build `4b13772d7b0ac6873d93cef763019504d57fece5+metal`.
- Official DMG SHA-256: `a6ece5facc9b8d46c77ed753eb51f477daa2fc432609072595fb8ee4c236f41e`.
- Engine component SHA-256: `1930c30f1d7c63700839d595c3119cb26e6110bffc6ca289472f9099fdaa9340`.
- The run was attempted with the same two local UD-Q4_K_XL GGUF shards, 2K context, greedy decoding, and the required 12,000,000,000-byte physical-footprint guard.
- The CLI warned that its Metal engine stores KV as int8 even when `--kv fp16` is requested. This violates the standing no-KV-quantization constraint. It then fell back to `pack/full`, which lacks `native_experts.txt`, and refused to run the canonical Q2 expert path because this Mac lacks AVX-512. The target model did not load; no speed or output result is accepted.
- No Strata files were installed or added to Studio. The downloaded app image was mounted read-only and ejected after inspection.
- Current Splash checkout (`reference/splash`, `1744cfa`) cannot be compiled here: `xcrun --find metal` reports no Metal compiler. Its `Qwen4Exp.cpp` identifies that architecture as Qwen3.8-Flash-Next, so it is not a direct engine comparison for this Qwen4-35B checkpoint.
- The existing Splash Studio model was restored and verified at `/v1/models` as `local/inkling-2-mini`.

Attempt command (no weights loaded):

```sh
strata --native Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --ple-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --tokens-file semantic-input.tokens --max-context 2048 --max-new 256 \
  --kv fp16 --greedy --stats
```

This failed before model load; do not treat it as a benchmark.
