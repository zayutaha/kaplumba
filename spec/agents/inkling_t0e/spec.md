# T0-B2 — Complete the direct llama.cpp measurement matrix

The parent specification is `spec/inkling-performance/`. The current direct llama.cpp client has correct documented routes but only makes one small live request. Complete its live measurement matrix before the coordinator benchmarks the model.

## Restrictions

- Do not load, start, or benchmark a model. The coordinator will perform the live measurements.
- Own only `spec/inkling-performance/bench/` and this agent's handover files.
- Do not add routes or modify product/runtime source. Use only the documented llama.cpp API.
- Do not use Python, stage, or commit. Keep build artifacts under `/tmp/kaplumba-inkling-t0e-target`.

## Requirements

1. Implement the full offline-request matrix: prose, code, and a real templated multi-turn follow-up with an 8K token conversation context, each at seeds 1234, 31415, and 27182; temperature 0.7, top-p 0.95, top-k 20, 256 output tokens.
2. Construct fresh-prefix prompts of exactly 1,024, 2,048, 8,192, and 16,384 server-tokenized tokens after `/apply-template`; reject any count mismatch. Run three prefill cases per length using `/completion` with `n_predict: 0` and `cache_prompt: false`.
3. Use only verified `POST /tokenize`, `POST /apply-template`, and `POST /completion` routes. Parse `timings.prompt_per_second`, `timings.predicted_per_second`, server token counts, and client wall time. Capture TTFT through a separate streaming `/completion` request if the route reliably sends the first content event; never label the full request time as TTFT.
4. Emit one JSONL record per measured case, with request parameters, exact prompt count, token count, timing fields, and the pinned target/drafter identities. Preserve sampled output or raw token IDs for coordinator quality checks.
5. Keep `--dry-run` and fixture modes model-free. Add fixtures for all required sample categories and token lengths and diagnostics for malformed routes/response fields.
6. Update README invocation to require an already-running coordinator-owned model and show `/usr/bin/time -l` as a separate footprint measurement.

## Acceptance

Ruby syntax, request-matrix dry-run, fixture parsing, count-mismatch rejection, malformed-response checks, `git diff --check`, and README shell parsing all pass. The live mode uses no fabricated endpoints and can represent all 21 cases. No model was started.
