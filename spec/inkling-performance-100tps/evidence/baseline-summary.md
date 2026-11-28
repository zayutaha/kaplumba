# Inkling live baseline (2026-11-28)

Single process: `local/inkling-2-mini` through the Studio gateway (18821 → Splash 9321). Splash argv: max memory 17 GiB, max context 17,408, bf16 KV, one concurrent request, disk cache off, expert cache 8 GiB. The active model file is `/Users/zayaantaha/Downloads/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`; runtime target-model SHA-256 is `b79c514d193e79ab23df191f84aeb9bf45eb1943cc6ebba4ff8dc07e3a13c4a2`; loaded layout SHA-256 is `7c5b89bd0dc9bdab18863b12be93614562ad72d0a8e0a3c43191eaa4622538a3`; engine build ID is `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`; executable SHA-256 is `06c55c7c3b2a615712825e5cc641161b3ad82e66b86217e03c160318b1d08f9b`. Sampling: temperature 1, top-p 1, top-k 50, Thinking enabled, high effort, exact seeds recorded in JSONL.

## Sampled decode

All nine 256-token samples completed, but **none met 100 tok/s** and several were below the earlier 60 tok/s goal. Per-run tok/s and prompt/cache metadata are in `sampled-decode-baseline.jsonl`.

| Case | tok/s samples | Median | Lowest |
|---|---|---:|---:|
| Prose | 58.9, 62.6, 60.7 | 60.7 | 58.9 |
| Code | 54.8, 61.5, 56.5 | 56.5 | 54.8 |
| 8K follow-up | 57.8, 54.3, 55.3 | 55.3 | 54.3 |

8K follow-up prompt lengths were 8,167 tokens. Cache reuse was 8,128 tokens for seed 1 and 7,872 for seeds 2–3. Cold 8K priming took about 13.0 s and generated 256 tokens at 48.9–49.3 tok/s.

## Cold prefill

Each run used a unique cache salt (all misses), one generated token, exact tokenized prompt lengths within six tokens of target, Thinking on/high, and the same sampling profile. Prompt throughput uses Splash's own `prompt_progress` (`processed - cache` divided by `time_ms`), not the one-token decode interval.

| Target / actual prompt tokens | tok/s samples | Median | Lowest |
|---|---|---:|---:|
| 1K / 1,019 | 599.3, 603.2, 603.5 | 603.2 | 599.3 |
| 2K / 2,054 | 624.0, 622.6, 623.9 | 623.9 | 622.6 |
| 8K / 8,189 | 611.8, 616.4, 617.2 | 616.4 | 611.8 |
| 16K / 16,379 | 588.6, 587.9, 587.5 | 587.9 | 587.5 |

No size reached 1,000 tok/s. TTFT was 1.69–1.70 s (1K), 3.29–3.30 s (2K), 13.27–13.38 s (8K), and 27.83–27.89 s (16K).

## Memory

Splash `/status` reported 13,716,193,280 current bytes and 15,262,842,880 peak bytes; `/usr/bin/footprint -p 63278 --noCategories` reported 13 GB current and 15 GB peak. At 8K prefill the footprint was 14 GB and host memory pressure `warning`. These are OS process-footprint measurements of the existing server, not a matching `/usr/bin/time -l` run. The memory comparison requirement is not yet proven. No cache-cap variant was tested; model remains configured with the 8 GiB expert cache.

The 8 GiB expert arena held 2,567 of 3,072 experts (2,567 resident slots; ~8.59 GB cap including ~493 MB staging). Lifetime prefill cache hit rate was 86.0%; decode hit rate was 99.3%. Status counters are in `runtime-status-baseline.json`. This is the first concrete MoE offload baseline for a future cap sweep.

## Limits

These are baseline measurements, not an optimization. They establish that current sampled decode is roughly 49–63 tok/s and cold prefill roughly 588–624 tok/s on this specific process. No weight/KV/precision changes were made. Further work must profile the installed Inkling path and run isolated, exactness-gated A/B candidates before claiming a gain.
