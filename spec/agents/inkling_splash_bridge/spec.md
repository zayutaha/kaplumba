# Splash backend for Studio

## Goal

Let the existing Studio browser chat send Inkling turns through a Splash HTTP service, while Kaplumba continues to own chat history, access checks, persistence, and browser streaming. Splash remains a separately started service; Kaplumba must not add Python code or start a Python runtime.

## Non-goals / restrictions

- Do not change the existing local engine backend or make Splash the default.
- Do not add Python source or a Python dependency to Kaplumba.
- Do not change the pinned target weights, quantization, sampler settings, or exact KV requirement.
- Do not persist guessed token IDs. Use the Splash tokenizer route and return exact IDs; if the endpoint cannot provide them, fail clearly.
- Do not load a model, start Splash, launch a browser, commit, or stage changes in the worker.
- Do not modify files outside the task list without first updating this spec.

## Requirements

1. Add an explicit `--splash-url URL` option for `--serve`; the existing local model path remains the default when it is absent.
2. Implement a single-user executor that submits the full visible chat history, optional system prompt, seed, sampling settings, and output limit to Splash's OpenAI-compatible streaming endpoint.
3. Request Splash's non-thinking (`reasoning_effort: "none"`) mode. Studio has no separate channel for hidden reasoning, and the accepted 256-token speed measurements use this mode; without it, Splash can consume the entire output budget in an unrendered reasoning field.
4. Parse SSE incrementally, emit each content delta immediately, capture final usage/timing, and close the active HTTP response when the Studio run is cancelled or its client disconnects.
5. Obtain actual prompt and generated token IDs from Splash's tokenizer endpoint for persistence and following turns. Reject missing/malformed token data instead of storing placeholders.
6. Report a clear ready/error model status based on the explicit endpoint and pinned model path. Do not make local-engine model-swap requests appear to succeed in Splash mode.
7. Add offline tests for SSE chunk boundaries, multiple content deltas, final usage, empty/EOS output, bad JSON/SSE, HTTP errors, tokenization IDs, cancellation/disconnect, and settings/history serialization. Test the branch by sabotaging a guarded parser path and observing its expected failure, then restore it.
8. Preserve Studio's existing first-turn stream, stop, follow-up, and persisted-render behavior. The coordinator will perform the actual browser/model acceptance after reviewing the code.

## Acceptance criteria

- `cargo fmt --check` and relevant server/CLI tests pass.
- Offline tests use a local mock HTTP service; they do not load a model or depend on network access.
- A malformed SSE or tokenizer response produces a diagnosable worker error and no successful terminal turn.
- A cancel request closes the upstream stream and reports `Stopped` through the existing Studio protocol.
- The existing local engine `--serve` path remains unchanged when `--splash-url` is not supplied.

## Open questions

None. User explicitly selected Splash and requested the existing Studio UI bridge on 2026-11-28.
