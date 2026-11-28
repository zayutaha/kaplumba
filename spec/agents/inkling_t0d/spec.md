# T0-D — Use the real llama.cpp benchmark API

The parent specification is `spec/inkling-performance/`. The initial dry-run harness under `spec/inkling-performance/bench/` uses an invented coordinator-adapter protocol. Replace its live mode with the documented API of the user's local Inkling llama.cpp server, so a real direct-runtime baseline can be measured before a Kaplumba adapter is implemented.

## Restrictions

- Do not load or start a model. The coordinator owns model startup and measurements.
- Do not edit application source or model/runtime files. Own only `spec/inkling-performance/bench/` and this agent's handover files.
- Do not add private `/generate`, `/prefill`, or `/prompt` endpoints; use only verified llama.cpp server routes.
- Do not use Python, stage files, or commit.

## Requirements

1. Inspect the local Inkling llama.cpp server implementation and its API documentation. Use `POST /tokenize`, `POST /apply-template`, `POST /completion`, and `GET /metrics` only where their exact semantics are documented.
2. Implement exact token-count prompt construction with the server tokenizer, preserving the Inkling chat template and using fresh cache for prefill.
3. Use `n_predict: 0` and `cache_prompt: false` to time prompt-only prefill. For sampled generations use the confirmed temperature, top-p, top-k, max-token, and seed settings. Capture the server's timing fields and client TTFT separately.
4. Retain model-file identity checks and the offline fixture/dry-run behavior from the previous implementation.
5. Remove unsupported custom-endpoint assumptions from the README. Clearly state that the coordinator supplies the already-loaded local server URL and `/usr/bin/time -l` measurement.
6. Add fixture cases for the actual tokenization/completion responses and test malformed/error responses without network or model access.

## Acceptance

Dry-run, fixtures, Ruby syntax, and shell examples pass without model access. Live mode refers only to verified local server API routes. No model process was started.
