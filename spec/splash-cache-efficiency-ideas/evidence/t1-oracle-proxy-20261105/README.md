# T1 oracle proxy — 2026-11-05

Purpose: answer R0/T1 (is expert read time exposed?) without the exact
oracle-pinning control, which needs the whole 52.8 GB expert set resident and
cannot be built on a 24 GiB host. The proxy is a prompt whose output repeats one
token: routing repeats, so cache hits and draft acceptance approach their
maxima with no code change. Comparing it to prose separates "the machine can go
fast" from "prose can go fast".

## Setup

- Source: `/private/tmp/splash-t8a-coldscore`, HEAD `287f3b4` plus the
  `Makefile` fix that adds `runtime/model/ColdScorePredictor.cpp` to
  `ENGINE_SOURCES` (T8a otherwise links only in the test target).
- Binary SHA-256 `38942cbeefb944463761223e83be75f4fcf1fa7c007320151f3de0d4fa47b28d`;
  metallib SHA-256 `f687bd07a81958043833bef413755382910b97314465d4ee772068dfd2aeea0a`.
- Model `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`: 48 layers,
  512 experts, hidden 2,560, 13.6 GB target + 0.52 GB draft. Expert arena
  8,989 MiB in 4,385 slots (1.85 MB average payload).
- One native process, 18 GiB live guard enabled, `--expert-memory 9200M`,
  `--kv-format int8`, `--state-format fp32`, `--verify-rows auto`,
  `SPLASH_EXPERT_EXECUTION=overlap`, `SPLASH_EXPERT_CACHE_POLICY=arc`,
  `SPLASH_EXPERT_READ_AHEAD=bounded:1`, `SPLASH_WEIGHT_NOCACHE=1`,
  `SPLASH_MOE_TILE=staged`, `SPLASH_EXPERT_STAGING_LANES=1`.
- Five requests in one process, in order. All greedy, seed 42.

## Result

| Request | tok/s | tok/cycle | draft acceptance | hit rate | MB/token | MB/cycle | cycle ms | effective GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A prose, cold | 9.6 | 2.2 | 71.9% | 70.77% | 226.5 | 546.9 | 249.6 | 2.19 |
| A2 prose, warm prefix | 10.0 | 2.3 | 79.5% | 70.01% | 218.1 | 558.3 | 253.7 | 2.20 |
| B repetition 256 | **49.9** | 8.0 | 100% | 88.19% | 38.1 | 304.4 | 158.9 | 1.92 |
| B2 repetition 512 | **56.4** | 7.8 | 97.7% | 90.94% | 30.4 | 238.9 | 138.2 | 1.73 |
| A3 prose after repetition | 6.0 | 2.6 | 29.3% | 67.17% | 433.2 | 1,108.9 | 420.4 | 2.64 |

`tok/s` is the server's per-request figure; `tok/cycle`, acceptance and cycles
come from the SSE `speculation` block; hit rate is `1 - read/routed` on the
decode counter deltas; MB/token is `demand_read_bytes / output_tokens`.

## What it establishes

1. **The wall is bytes, not compute.** Each cycle's time is its demand bytes at
   the host's effective rate: prose 546.9 MB / 249.6 ms = 2.19 GB/s; repetition
   304.4 / 158.9 = 1.92 GB/s. The same binary ran 8-row cycles in 138–159 ms and
   sustained 49.9–56.4 tok/s, so the compute ceiling is at least 56 tok/s. The
   earlier `1000/108.3 = 9.23 tok/s` "compute ceiling" was the measured cycle
   time restated, not an independent bound.
2. **Prose is 226.5 MB/token at 70.77% hit.** At the committed clairvoyant
   85.4%, prose falls to `226.5 × 0.146 / 0.2923 = 113.1 MB/token`, or
   **19.1 tok/s** at 2.16 GB/s. That is the prose ceiling under the current
   capacity and router, before any policy imperfection.
3. **42 needs 51.4 MB/token → 93.4% hit; 47 needs 46.0 MB/token → 94.1%.**
   Both are above the clairvoyant bound at 4,385 slots, so no cache, admission,
   or prefetch change under the standing restrictions can reach the gate on
   prose.
4. **Wider verification does not help prose.** It accepts 71.9–79.5% of the
   proposals it drafts, but the online budget drafts only 1.7 rows/cycle because
   each extra row adds roughly 300 MB of reads. Forcing width 8 was previously
   measured at 4.9 tok/s, consistent with bytes growing almost linearly in rows
   while tokens grow only with accepted rows.
5. **Interference is real and worth fixing, but small.** A3 fell to 6.0 tok/s
   and 433.2 MB/token after the repetition workload polluted the arena. A
   scan-resistant admission policy is worth about 1.6x on mixed workloads, not
   the 4.4x the gate needs.

## Limits

Diagnostic, not scored: 128–512 outputs per request, one prose prompt, no
held-out prompt set, logical source counters rather than physical I/O, and the
host already carried ~5.1 GB of swap before the run. The guard stayed active and
only one model process ran. This does not measure 1,024-token sustained runs and
does not by itself satisfy any R5 acceptance cell.

## Reproduce

```sh
cd /private/tmp/splash-t1
SPLASH_ROOT=/private/tmp/splash-t8a-coldscore \
SPLASH_BINARY=/private/tmp/splash-t8a-build/splash \
/usr/bin/python3 oracle_proxy.py
```

The harness lives in `/private/tmp` (ephemeral; it is not committed) and starts
one server, runs the five requests, writes `status-<label>.json` per request and
prints the table rows. Raw files here: `A-prose.sse`, `A2-prose.sse`,
`B-repeat.sse`, `B2-repeat.sse`, `A3-prose.sse`, `results-matrix.json`,
`summary.csv`, `summary.json`, `server.log`.
