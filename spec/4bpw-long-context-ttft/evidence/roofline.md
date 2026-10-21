# 32k decode bandwidth lower bound

This is a derived physical upper bound, not an observed benchmark. It assumes
the full packed weight set is read once per autoregressive token and exact
attention reads both FP16 K and V for every visible position in each global
attention layer and the full sliding window. It excludes activation traffic,
attention arithmetic, command submission, output projection overhead, and any
contention; actual throughput must be lower.

## Inputs

- Verified checkpoint census: 411 packed trellis matrices,
  **16,052,649,984 B** per model step. Auxiliary per-tensor scale/metadata and
  activation traffic are omitted, so this understates total traffic and makes
  the calculated ceiling optimistic. Source: the direct `jq` census below and
  `spec/4bpw-decode-15_8/implementation_notes.md`, packed byte census.
- Text config: **10** global/full-attention layers (4 KV heads, dimension 512)
  and **50** sliding-attention layers (16 KV heads, dimension 256, 1,024-token
  window). Source: `text_config.num_global_key_value_heads`,
  `global_head_dim`, `num_key_value_heads`, `head_dim`, `sliding_window`, and
  `layer_types` in the verified checkpoint config.
- KV representation: FP16 (2 B) for K and V. Per position this is
  `10 × 4 × 512 × 2 B × 2 (K,V) = 81,920 B` for global attention and
  `50 × 16 × 256 × 2 B × 2 = 819,200 B` for sliding attention. At long context,
  sliding attention reads its full 1,024-position ring window.
- Apple M4 Pro rated unified-memory bandwidth: **273 GB/s**. Source: the Apple
  specification link recorded in
  `spec/4bpw-decode-15_8/implementation_notes.md`; this is a peak rating, not
  measured sustainable bandwidth.

## Calculation

```text
KV_read_bytes(L) = min(L,1024) × 50 × 16 × 256 × 2 × 2
                 + L × 10 × 4 × 512 × 2 × 2
total_bytes(L)   = 16,052,649,984 + KV_read_bytes(L)
ideal_tok_s(L)   = 273,000,000,000 / total_bytes(L)
```

| Context | Exact KV bytes per decode step | Weights + KV bytes | Ideal upper bound |
|---:|---:|---:|---:|
| 31 | 27,934,720 B | 16,080,584,704 B | 16.98 tok/s |
| 16,384 | 2,181,038,080 B | 18,233,688,064 B | 14.97 tok/s |
| 32,768 | 3,523,215,360 B | 19,575,865,344 B | 13.95 tok/s |

The agreed 15.8 tok/s short target plus R3’s maximum 2% 32k decline requires
at least **15.484 tok/s** at 32k, which exceeds the **13.95 tok/s** ideal
bandwidth-only bound by about **11.0%**. Therefore R3 and R4 cannot both be met
at 32k with this checkpoint, exact full attention, and the stated hardware
bandwidth. Even perfect use of rated bandwidth predicts at least a 17.9% drop
from the short 31-token bound to 32k.

This does not rule out substantial improvement over the current 13.36 tok/s
short baseline or holding 32k near that *current* baseline; it proves the
confirmed combined 15.8/≤2% criteria are mutually infeasible under the stated
traffic model. Any future interpretation that changes either criterion must
be recorded as a user-approved spec amendment. No kernel change can remove the
exact K/V reads without changing the model’s attention semantics.

## Reproduction

Read-only census and model-geometry checks:

```sh
jq '[.tensor_storage | to_entries[] |
  select(.key == "lm_head" or (.key | startswith("model.language_model.layers."))) |
  .value.stored_tensors | to_entries[] |
  select(.key | endswith(".trellis")) | .value.n_bytes] |
  {count:length, bytes:(add)}' \
  ~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020/quantization_config.json

jq '.text_config | {global_kv_heads:.num_global_key_value_heads,
  global_head_dim, kv_heads:.num_key_value_heads, head_dim, sliding_window,
  layer_types:(.layer_types | group_by(.) | map({type:.[0],count:length}))}' \
  ~/.kaplumba/models/Gxma-4-bit-split-repacked-verified-20261020/config.json
```

The calculated byte counts were independently recomputed with `awk` using the
equations above; output: 16.98, 14.97, and 13.95 tok/s at contexts 31, 16,384,
and 32,768 respectively. No model process or GPU was used.
