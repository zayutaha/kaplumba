# T105 Gate/Up and FFN intermediate assessment

Date: 2026-10-17

## Profile

Command:

```sh
scripts/gpuq try -- env KAPLUMBA_GPU_PROFILE=1 ./target/release/kaplumba \
  --model "$HOME/.kaplumba/models/Gxma-repacked" \
  --prompt "Tell me a detailed story about an adventurous astronomer." \
  --max-new-tokens 1 --temperature 0 --metrics
```

The profile was instrumented, so it is diagnostic only. At 23 prompt rows across 60 layers it reported: `up_proj=101.661 ms`, `gate_proj=101.538 ms`, `down_proj=98.317 ms`, `q_proj=52.031 ms`, `o_proj=50.295 ms`, and `gated_gelu=0.959 ms`. A separate initial row set included 27.391/26.459/26.697 ms for Up/Gate/Down. The finalizer is a small share relative to the projections; deleting its intermediate traffic alone cannot explain an 8 ms/token improvement.

For hidden width 21,504, raw Gate+Up buffers contain `2 * 21,504 * 4 = 172,032` bytes per layer. Across 60 layers that is 10,321,920 bytes written and the same volume read (about 20.6 MB of logical transfers before cache effects). At 273 GB/s, the ideal bus time is below 0.1 ms/token.

## Split-K2 A/B

All runs used the same 23-token prompt, greedy decoding, and 64 generated tokens. `scripts/gpuq status` preceded every load. Each load locked all 12,046,221,312 eligible weight bytes. System swap remained flat at 1782 MiB across the sequence.

Interleaved order and results (tok/s):

```text
A default 15.463
B KAPLUMBA_USE_SK=1 14.801
A default 15.618
B KAPLUMBA_USE_SK=1 14.797
A default 15.591
B KAPLUMBA_USE_SK=1 14.795
A default 15.569
```

Default median: 15.580 (4 samples, range 15.463–15.618). Split-K2 median: 14.797 (3 samples, range 14.795–14.801). Reject Split-K2 as a throughput route for Gate/Up.

## Unroll and finalizer findings

The active K3 loop already covers 32 K tiles per outer iteration: `tk` and `tk + 16` each process two adjacent tiles, and the outer increment is `2 * (SG * 2) = SG * 4 = 32`. For K=5,376 (`tiles_k=336`), each simdgroup runs ten paired iterations plus the one-trip remainder, then the tail. Do not change its partition mapping based on a duplicate unroll request.

Existing co-GELU alternatives are recorded in `implementation_notes.md` / T65–T66: the original path failed production-shaped fp16 parity by one ULP; the exact ordered split-K variant passed parity but was 14.7% slower than active GEMV plus finalizer. No new direct-output kernel was retained in T105.
