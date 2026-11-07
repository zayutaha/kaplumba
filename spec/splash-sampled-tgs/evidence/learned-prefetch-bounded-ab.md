# Learned prefetch reranker vs bounded read-ahead: env-only A/B (cand-lp)

Binary: `~/.kaplumba/bin/cand-lp/splash-engine` (`_BIN`). Harness: `~/.kaplumba/scratch/bogus0/samp_run.sh` (probe3.py), 1024 decode tokens, sampled.
Common env for all arms: `SPLASH_DRAFT_MATCH_SAMPLER=1 SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1 SPLASH_KEEP_LANE=1 SPLASH_IDLE_REPLAY=1`.

| Arm | Settings |
|---|---|
| A | `SPLASH_EXPERT_READ_AHEAD=bounded:4` (old predictor, shipped) |
| B | `bounded:4` + `SPLASH_LEARNED_PREFETCH=~/.kaplumba/models/splash-iq3-packed/prefetch-rerank-v1.bin` |
| C | `bounded:3` + same learned file |

Order: A B C x3 interleaved (9 runs). All runs: make/clang empty before launch, swap delta between -515 and 0 MB (swap total moved 4096 -> 3072 MB mid-run; not treated as contamination).

## Results (medians over 3 runs; min-max in brackets)

| Arm | tok/s median [min, max] | demand read MB/tok | speculative useful MB/tok | speculative unused MB/tok | ms per demand batch |
|---|---|---|---|---|---|
| A | 14.69 [14.15, 14.84] | 121.4 | 62.1 | 69.7 | 1.518 |
| B | 14.64 [14.26, 14.86] | 117.9 | 63.2 | 69.3 | 1.452 |
| C | 14.34 [14.11, 14.42] | 117.9 | 62.4 | 69.9 | 1.439 |

Per-run tok/s: A 14.15, 14.84, 14.69; B 14.86, 14.64, 14.26; C 14.42, 14.34, 14.11.

Derivation: deltas of `streamed_experts.decode` between status-before.json and status-after.json, divided by decode output tokens (1024). ms per batch = `reader_timing.elapsed_ns / reader_timing.batches` (decode scope). Analysis script: `/private/tmp/claude-501/lp-ab/analysis/agg.py`.

## Reading

- The reranker does not win once bytes are matched. A and B are within spread (median 14.69 vs 14.64, ranges overlap). C is lower than both.
- Unused speculative bytes stayed near 70 MB/tok in every arm. Capping at bounded:3 did not reduce them, and the reranker did not lower them either.
- Demand bytes per token dropped about 3.5 MB for B and C versus A, but that did not translate into tok/s.
- Keep the shipped setting `bounded:4` with the old predictor. The reranker is not a win in this configuration.

## Harness note

`samp_run.sh` line 9 (`while ls /private/tmp/claude-501/kaplumba-build-pending.*`) aborts under zsh NOMATCH when no build-pending file exists, so runs produce no output. These runs were launched with `zsh +o nomatch samp_run.sh ...`, which only changes that no-match case. The harness itself was not edited.
