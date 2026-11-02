# T7.3af.1 — Fresh-process shared versus isolated expert pools

Date: 2026-11-02. Diagnostic greedy workload, 83-token prompt, 128 outputs,
seed 42, IQ3_S, DFlash/refit-8. This is a same-binary A/B/A/B/A/B screen, not
the R8 acceptance workload.

## Method

Alternated three fresh isolated-pool servers and three fresh shared-pool
servers. Each server used the pinned binary and model, explicit 9,200M expert
memory, 32M PLE, 8K context, INT8 KV, FP32 state, DFlash/refit-8, ARC,
overlap/staged, bounded:1 read-ahead, prefetch limit 1, eight ahead readers,
`SPLASH_WEIGHT_NOCACHE=1`, and auto verify rows. The only intended arm change
was `SPLASH_EXPERT_ISOLATE_BLOCKS=1` (isolated) versus `0` (shared).

Each fresh server first generated a one-token prefix prime, then a 128-token
measurement request. The prime is excluded from throughput. Per-request rate
is the capture helper's isolated native `/status` delta,
`decode_output_tokens / decode_wall_ms`; all requests returned exactly 128
native output tokens and had 64 cached prompt tokens. No decode trace, disk
counter, or other model process was active. Order: A/B/A/B/A/B.

Source: `/private/tmp/splash-s2-integrated` commit
`a26a4184a91ebd3d992ebe801f81039880fc3086`. Binary SHA-256
`c76315728f6f2ce8daba62031a7dd1a137d4b9f50c0c5c2a819547dd9719508b`;
metallib SHA-256
`394aab6e0ed99a9362b2a7e7a48d02a272dd570c48c0dea934b3248820e834d1`.
The target shards are the verified 54,817,524,224-byte and 28,800,138,432-byte
IQ3_S artifacts from the frozen resolved layout.

## Results

| Order | Pool mode | Native tok/s | Decode wall (ms) | Demand source bytes¹ | Decode resident-hit fraction² | Swap delta |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Isolated | 11.7342 | 10,908.3 | 24.281 GB | 75.7% | 0 MiB |
| 2 | Shared | 8.4838 | 15,087.6 | 33.568 GB | 66.5% | −81 MiB |
| 3 | Isolated | 11.3673 | 11,260.4 | 24.300 GB | 76.0% | 0 MiB |
| 4 | Shared | 8.2849 | 15,449.8 | 33.573 GB | 66.5% | +81 MiB |
| 5 | Isolated | 11.4924 | 11,137.8 | 24.320 GB | 76.1% | 0 MiB |
| 6 | Shared | 8.4392 | 15,167.4 | 33.560 GB | 66.5% | −16 MiB |

The isolated median is **11.492 tok/s**; shared median is **8.439 tok/s**,
26.6% lower. The two shared runs without positive swap growth average
8.461 tok/s, still 26.4% below the isolated median. Both arms show reported
memory pressure `warning`; process `phys_footprint` ranges 17.151–17.381 GB,
under the live 18 GiB guard. The one positive-swap run is retained and
explicitly excluded in the sensitivity calculation.

All six generated visible texts are identical, 715 bytes, SHA-256
`a628c0f7430e7466a047ec72ddb84a0f7019007e5fc9b1a4ed977eb69401cb16`.
Token IDs were not captured in this trace-off experiment, so this does not
establish full native-ID equality.

¹ Status `demand_read_bytes` delta over the measured request. For A1 the
before-snapshot was taken after its prime; other snapshots start at Ready, and
the engine's decode-phase counter excludes prompt prefill. Source bytes are
engine file-read counters, not physical-device bytes. Shared runs read
33.56–33.57 GB versus 24.28–24.32 GB isolated, about **38% more demand bytes**.

² Calculated from the same request-scoped `resident_hits / routed` deltas.
Shared pool counters report
52,822–52,881 routed edges, compared with 53,739–53,785 for isolated. Despite
fewer route edges, shared mode reads substantially more demand bytes and has
about 9.5 percentage points lower resident-hit fraction. This is consistent
with cross-block cache interference reducing reuse; the screen does not
separate cache interference from any unobserved runtime effect of the flag.

## Interpretation

This balanced fresh-process comparison identifies shared expert pools as a
real regression for this workload. Keep `SPLASH_EXPERT_ISOLATE_BLOCKS=1` in the
tested performance configuration; do not use shared pools to chase 50 tok/s.
The best measured isolated median remains 11.49 tok/s, so this finding is a
configuration guardrail, not a solution to the 50 tok/s goal. The main remaining
lead is reducing or hiding timely demand reads within the isolated cache
budget; the trace counters show roughly 190 MB of demand source reads per
output token, before speculative bytes.

Limitations: short greedy workload; three runs per arm; system memory pressure
warned for all runs; one shared run grew system swap by 81 MiB; visible text,
not native token IDs, was compared. Whole-device I/O was deliberately not
sampled. A longer acceptance workload and exact token-ID comparison remain
separate requirements.

Raw captures, receipts, ready/after status snapshots, process footprints,
startup logs and memory/swap samples are in this directory. `matched-campaign.jsonl`
contains the six measured rows and their separate prefix-prime rows. The older
`campaign.jsonl` and `*-retry*` files preserve three failed/setup-only harness
attempts; they are not included in the matched analysis. A one-token prime is
produced during prefill, so it has zero native decode-counter delta and must
not be passed through `--native-status`.
