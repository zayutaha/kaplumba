# Plan

Inspect the current direct llama.cpp client and local server docs. Add message builders for the three decode categories and a binary-search prompt builder whose exact rendered prompt is tokenized through `/apply-template` and `/tokenize`. The follow-up must be a templated conversation with previous user/assistant turns and a final user request; do not repeat one long string as a substitute for multi-turn history. Add the loops over the three seeds and four fresh-prefix prefill sizes.

For prompt-only rate, use `/completion` with `n_predict: 0`, `cache_prompt: false`, and server `timings`. For sampled decode, request 256 tokens and parse `predicted_n`, `predicted_per_second`, and returned text/tokens. Measure TTFT from request start to the first content SSE event in a distinct optional request; do not infer TTFT from non-streaming total wall time. Add JSONL output and fixture coverage. Never launch the model; live invocation is for the coordinator only.
