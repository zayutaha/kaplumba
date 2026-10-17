# T107 prioritization profile

Command:

```sh
scripts/gpuq try -- env KAPLUMBA_GPU_PROFILE=1 KAPLUMBA_GPU_PROFILE_DECODE=1 \
  ./target/release/kaplumba --model "$HOME/.kaplumba/models/Gxma-repacked" \
  --prompt "Tell me a detailed story about an adventurous astronomer." \
  --max-new-tokens 16 --temperature 0 --metrics
```

This was an instrumented diagnostic run, not an acceptance benchmark. The
profile's one-row decode report measured 64.687 ms summed GPU own time and
60.623 ms summed over the 60 layers. Stage totals:

| Stage | Total GPU ms | Count | Mean ms |
|---|---:|---:|---:|
| gate_up_gelu | 24.753 | 60 | 0.4126 |
| down_proj | 12.712 | 60 | 0.2119 |
| qkv_proj | 8.360 | 50 | 0.1672 |
| o_proj | 7.019 | 60 | 0.1170 |
| head/gemv | 4.030 | 1 | 4.030 |

Gate/Up remains the largest stage, so T107 pairs a Gate tile with its matching
Up tile in the same dispatch. The model generated 16 tokens at 14.218 tok/s in
the instrumented run; that throughput is excluded from the acceptance record.
