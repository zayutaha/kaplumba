# Handover — five-theory live matrix

Updated: 2026-11-05, after all seven arms. **No model process is running**
(`ps aux | grep '[s]plash serve-native'` is empty). The repo is committed after
every arm; this file is the final verdict.

## Identity and reproduction

- Source `/private/tmp/splash-t8a-coldscore` at `9513de3`; binary SHA-256
  `38942cbeefb944463761223e83be75f4fcf1fa7c007320151f3de0d4fa47b28d`;
  metallib `f687bd07a81958043833bef413755382910b97314465d4ee772068dfd2aeea0a`.
- Model `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`, arena 8,989 MiB /
  4,385 slots, 48 layers, 512 experts, top-6.
- Harness `/private/tmp/splash-t1/five_theories.py`; raw SSE and per-arm server
  logs in `/private/tmp/splash-t1/` (ephemeral). Committed results:
  `evidence/t2-five-theory-matrix-20261105/{results.jsonl,summary.csv}`.
- One server process per arm, `SPLASH_FORCE_LOAD=1`, 18 GiB guard on, direct
  launch, no `gpuq`. Each arm is one request, greedy, seed 42, 128 outputs
  (256 for the repetition arms).

## Seven-arm result

| # | arm | theory | tok/s | tok/cycle | accept | hit | MB/token | prefetch GB | unused GB |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | ra-off | H1 | 9.2 | 2.3 | 76.7% | 70.0% | 251.3 | 0.00 | 0.00 |
| 2 | ra-b1 | H1 | 9.4 | 2.3 | 74.1% | 69.5% | 231.6 | 5.78 | 1.90 |
| 3 | ra-b2 | H1 | 9.8 | 2.3 | 75.3% | 70.1% | 224.4 | 5.71 | 1.89 |
| 4 | target-prose | H4 | 8.8 | 1.0 | — | 75.4% | 182.1 | 10.62 | 4.19 |
| 5 | target-repeat | H4 | 18.2 | 1.0 | — | 96.1% | 31.9 | 17.45 | 15.78 |
| 6 | pred-off | H5 | 9.8 | 2.3 | 75.9% | 70.6% | 221.6 | 5.55 | 1.89 |
| 7 | pred-on | H5 | 9.4 | 2.3 | 76.7% | 70.0% | 236.3 | 5.65 | 3.73 |

Target-only arms have no draft, so tokens/cycle is 1.0 by construction; the
counter block has no speculation fields.

## Five-theory verdict

**H1 — read-ahead cannot reduce bytes; it adds `candidate − matched`. CONFIRMED
LIVE.** Total traffic is demand + prefetch: off 32.17 GB; b1 29.64 + 5.78 =
**35.42 GB (+10.1%)**; b2 28.72 + 5.71 = **34.43 GB (+7.0%)**. Demand bytes fall
because prefetched bytes replace demand bytes, but nothing is removed. Speed
moved 9.2 → 9.4 → 9.8 tok/s, inside the same-binary noise band (this host has
measured 3.7–6.4 tok/s minutes apart). At 96.1% hit the effect is grotesque:
17.45 GB prefetched, **15.78 GB unused (90.4%)**. Rule: read-ahead must be off
when the hit rate is high; it is a re-timing instrument at best.

**H2 — 42 needs the clairvoyant cache and 4.8 GB/s simultaneously. CONFIRMED.**
No arm reached 4.8 GB/s: the effective rates were 2.33, 2.19, 2.20, 1.61, 0.58,
2.19, 2.25. The parent spec's 4.8 GB/s was an assumption, and the best observed
read rate is 2.33. The 1.005x oracle-plus-assumption coincidence stands.

**H3 — at the measured rate the 42 budget is below the clairvoyant floor.
CONFIRMED AND SHARPENED.** Prose total traffic is 32.17 GB per 128 outputs
(251.3 MB/token) at 2.33 GB/s. The 42 budget at 2.16 GB/s is 6.58 GB, so prose
is 4.9x over; the 14.70 GB clairvoyant floor is still 2.23x over.

**H4 — the "two coincident ceilings" claim is REFUTED; the replacement is
stronger.** The old 9.23 tok/s "compute ceiling" was `1000 / 108.3 ms`, the
measured cycle time restated. The target-only control prices the compute floor
directly: **54.9 ms/token at width 1** (18.2 tok/s, 100% hit, 31.9 MB/token) and
**17.3–19.9 ms/token at width 8** (49.9–56.4 tok/s in the T1 matrix). Compute
amortizes ~3.1x across rows; prose is priced by bytes, not by a fixed compute
ceiling. The binding quantity is **bytes per emitted token**.

**H5 — predictor quality is inflated by resident filtering. CONFIRMED LIVE,
NEGATIVELY.** The frozen `cold-score-v1` at 12 experts / 256 MiB, against a
pred-off control in the same build: unused prefetch rose from 1.89 to **3.73 GB
(+1.84 GB)**, hit rate stayed at 70.0% vs 70.6%, and tok/s was 9.4 vs 9.8 — no
gain. The predictor's nominations converted to waste, not hits, exactly as the
incremental-precision analysis predicts. It fails the ≥50% incremental-precision
bar and should stay disabled until that is demonstrated offline.

## What the matrix says about 42–47

- Prose: 9.2–9.8 tok/s across every policy arm; 226–251 MB/token. The prose
  ceiling at the clairvoyant 85.4% hit is **19.1 tok/s**, and 42 needs a 93.4%
  hit rate at the current routing.
- Repetition: 49.9–56.4 tok/s with dflash (T1), but only 18.2 tok/s target-only.
  The floor is met **only** when routes overlap across the 8 verified rows
  (30–38 MB/token). It is a workload property, not a cache setting.
- Read-ahead and prediction are byte-negative and latency-neutral here. No
  remaining cache policy can move prose by 4.4x.

## Next, ranked

1. **Read-ahead auto-off above a hit-rate threshold.** The 96.1%-hit arm wasted
   15.78 GB. Turning speculation off when recent hit rate is high costs nothing
   and removes traffic; measure at 1,024 tokens. (Evidence: arm 5.)
2. **Scan-protected admission for the pollution loss.** In T1, prose fell from
   9.6 to **6.0 tok/s / 433.2 MB/token** after a repetition workload. That is
   the only measured cache win left: recover ~1.6x on mixed workloads. This is
   T5 (R2) in `tasks.md`; start with pure-helper tests and replay at equal bytes.
3. **1,024-token repetition burn.** The only workload that clears 47 today.
   Confirm it sustains (three runs, rolling windows) before treating it as a
   product workload; it also pins the route-overlap ceiling.
4. **Do not extend the predictor.** Keep cold-score disabled until an offline
   evaluator reports ≥50% incremental (nonresident, non-planned) precision; the
   live arm added 1.84 GB of waste. T13/T14 in `tasks.md`.
5. **Prose 42 requires a scope change**, not cache work: fewer bits per expert
   (re-quantization), fewer routed experts (router), or a faster read path.
   Write the proposal and get approval before any implementation.
6. Optional: run a *real* route-overlapping workload (boilerplate or code
   completion) at 1,024 tokens to see whether the floor is reachable outside the
   synthetic repetition prompt.

## Caveats

128–256-output diagnostic screens; one prose prompt; logical source counters,
not physical I/O; ~5.1 GB of swap was already in use before the matrix; no R5
acceptance cell is satisfied. The swap total changed between arms (6,144 → 4,096
MiB) because the OS reclaimed while servers were down, so per-arm swap figures
are not a zero-growth proof.

## Switching state

- Nothing is running; the engine lock is free. Start with one arm at a time.
- Every arm's exact `env` is in `results.jsonl`; copy it into the server launch
  (`PYTHONPATH=/private/tmp/splash-t8a-coldscore`, `--binary` the hash above).
- Kaplumba HEAD carries this file, `results.jsonl`, `summary.csv`, and the
  theories amendment. Splash HEAD is `9513de3` (build fix).
