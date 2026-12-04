# Prompt-token n-gram draft screen

Configuration: `LLAMA_ARG_SPEC_TYPE=ngram-mod`, `n_min=8`, `n_max=64`, no expert cache, BF16 KV, batch/ubatch 2048/1024. This uses repeated tokens in the prompt; it is distinct from Qwen4's bundled Engram memory table.

| Prompt | Mode | PP tok/s | TG tok/s | TTFT | Greedy IDs |
|---|---|---:|---:|---:|---|
| 13,825-token repeated archive | No-draft T5a median | 250.27 | 15.01 | 55.05 s | Control |
| 13,825-token repeated archive | ngram-mod | 254.03 | 15.81 | 54.44 s | Exact match |
| 56-token seasons question | No draft | 5.25 | 11.65 | 10.68 s | Control |
| 56-token seasons question | ngram-mod | 5.64 | 11.43 | 9.95 s | Exact match |

The repeated prompt improved about 5% in TG and 1.5% in PP against the no-draft medians. On the semantic prompt, TG was about 2% slower while PP and TTFT were slightly better. These small results are within ordinary run variation and do not approach either target. Keep ngram-mod off as a general default; it may be worth making a later opt-in for requests with repeated prompt text. Raw prompt, output IDs, timings, logs, RSS and swap records are included.
