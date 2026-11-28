# Connect Inkling Splash to the existing Unsloth-style Studio

## Goal

Serve the existing Unsloth-style Studio page from `~/.kaplumba/bin/stack-s93/root/server/studio.html` and send its chat requests to the already-running Inkling Splash backend. Keep the existing `splash-studio` launcher file unchanged and use its port-reuse option to open the connected UI.

## Non-goals / restrictions

- Do not use llama.cpp or replace the existing Qwen behavior of `splash-studio`.
- Do not edit `~/.kaplumba/bin/splash-studio`.
- Do not load another model process, change target/draft weights, quantize KV, or change sampler values.
- Do not use the Kaplumba Rust/WASM UI on port 3000 for this integration.
- Preserve the existing Studio assets and tools; add a Splash backend mode to its gateway without changing the default llama-server mode.

## Requirements

1. Add a backend-kind switch to the existing Studio gateway so it can proxy directly to Splash, including Splash readiness/context reporting.
2. In Splash mode, forward chat sampler fields unchanged; do not rename `repetition_penalty` or other Splash-native fields to llama-server spellings.
3. Keep the Studio root page, assets, and tool endpoints from the existing Unsloth-style UI.
4. Serve the gateway on port 18821, pointing at the live Inkling service on port 9321; confirm `splash-studio --port 18821` reuses it without starting Qwen.
5. Keep port 3000 stopped and verify first-turn chat, follow-up, and stop from the Unsloth-style page.

## Acceptance criteria

- `GET /` on port 18821 serves the existing Studio page and its assets.
- `/status` and `/v1/models` show the live Inkling model and its context limit.
- A sampled chat request streams through the gateway to Splash, and Splash logs the request.
- Existing `splash-studio` launcher hash/content is unchanged; `--port 18821` reports reuse and opens the Studio page.
- No second model process is started; port 3000 has no listener.

## Open questions

None. User clarified on 2026-11-28 that the intended UI is the existing Unsloth-style Studio copy, while the port-3000 Kaplumba page is unwanted.
