# Cache and loader tuning screen

All candidates used the same 13,825-token repeated-archive prompt and a 12,000,000,000-byte sampled `phys_footprint` guard. The no-cache baseline is in `../t5-cache-screen/`.

- `cpu-share-1/`: 2,048 MiB expert cache and `LLAMA_ARG_MOE_CACHE_CPU_SHARE=1`. It reached 239.82 pp/s and 9.73 tg/s, versus the no-cache median 250.27 pp/s / 15.01 tg/s. TTFT was 57.66 s versus 55.05 s. Peak guarded footprint was 3,291,574,832 B. The first generated token differed from the no-cache greedy control and the answer changed substantially; reject it. Raw output, logs, RSS samples and swap readings are included.
- `load-none/`: `--load-mode none`, otherwise the no-cache profile. The guard stopped model loading at 12,091,647,240 B before generation; no speed or output result exists.
- `direct-io/`: `--load-mode dio`, otherwise the no-cache profile. The guard stopped model loading at 12,126,168,376 B before generation; no speed or output result exists.

Neither loader candidate satisfies the cap. No candidate from this screen is retained.
