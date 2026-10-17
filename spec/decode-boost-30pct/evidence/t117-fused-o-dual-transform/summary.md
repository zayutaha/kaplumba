# T117 — O-projection finalization and dual Gate/Up transform fusion benchmark

Measured on Apple Silicon M4 Pro via `scripts/gpuq try --`, 64 generated tokens, greedy
decode (`--temperature 0`), model `~/.kaplumba/models/Gxma-repacked`, prompt:

> Tell me a detailed story about an adventurous astronomer.

## Measurements (A/B/A/B/A/B interleaved)

| Run | Route | Sustained tok/s | Decode latency | Peak resident pages |
|---:|---|---:|---:|---:|
| 1 | Baseline (`KAPLUMBA_NO_FINALIZE_O_DUAL_TRANSFORM=1`) | 15.968 | ~62.6 ms/tok | 12.598 GB |
| 2 | Candidate (Fused O-proj + dual Gate/Up transform) | 16.164 | ~61.9 ms/tok | 12.589 GB |
| 3 | Baseline (`KAPLUMBA_NO_FINALIZE_O_DUAL_TRANSFORM=1`) | 15.933 | ~62.8 ms/tok | 12.595 GB |
| 4 | Candidate (Fused O-proj + dual Gate/Up transform) | 16.131 | ~62.0 ms/tok | 12.603 GB |
| 5 | Baseline (`KAPLUMBA_NO_FINALIZE_O_DUAL_TRANSFORM=1`) | 15.901 | ~62.9 ms/tok | 12.594 GB |
| 6 | Candidate (Fused O-proj + dual Gate/Up transform) | 16.137 | ~62.0 ms/tok | 12.595 GB |

## Statistical Summary

- **Baseline median:** 15.933 tok/s (spread: 15.901 – 15.968 tok/s, range: 0.067)
- **Candidate median:** **16.137 tok/s** (spread: 16.131 – 16.164 tok/s, range: 0.033)
- **Median gain:** **+0.204 tok/s (+1.28%)**
- **Candidate peak:** **16.164 tok/s**
- **Paired wins:** 3 of 3 candidate wins with non-overlapping distributions (lowest candidate 16.131 > highest baseline 15.968).
- **Parity:** All 6 runs produced 100% bit-exact generated text across all 64 tokens.
- **Memory & Swap:** Mlock locked 12,046,221,312 bytes. Swap usage remained fixed at 1763.75 MB throughout all runs (zero swap growth).

## Decision

The candidate clears all correctness, fail-first sabotage, and non-overlapping benchmark criteria. Promoted to default with `KAPLUMBA_NO_FINALIZE_O_DUAL_TRANSFORM` preserved as opt-out for comparison.
