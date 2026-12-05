# Plan

- Live endpoints: gateway `http://127.0.0.1:18821` (proxies `/v1/chat/completions` to Splash on 9321,
  logs a prompt-prefix hash per request — see `studio_gateway.py` ~line 120-135), Splash `http://127.0.0.1:9321`.
- Request shape: copy what `studio.html` sends — `requestBody()` / `requestMessages()` / `studioSystemPrompt()`
  (~lines 1570-1675 of `~/.kaplumba/bin/stack-s93/root/server/studio.html`): system message, per-user-turn
  injected system messages, `cache_salt`, `chat_template_kwargs`, `reasoning_effort`, `thinking_token_budget`,
  tools from `GET /studio/tools`.
- Measurement: stream with `stream_options.include_usage`; record wall time to first SSE chunk, to first
  reasoning delta, to first content/tool delta; read usage (prompt tokens, cached tokens if reported) and
  Splash/gateway logs/metrics endpoints for prefill vs reuse counts. Discover what Splash exposes
  (`/metrics`, `/health`, response fields) before building the harness.
- Harness lives in `spec/studio-ttft-variance/` (scratch scripts allowed; node or shell; python OK as a
  spec-local test helper, never product code).
- Prior work to read first: `spec/inkling-studio-ttft/`, `spec/studio-thinking-off-delay/`,
  `spec/inkling-private-turn-ttft/`, `spec/studio-attachment-latency/`.
- Risk: the user may be chatting in Studio concurrently, which pollutes samples. Note timestamps; discard
  samples that overlap another request in the gateway log.

- LAN tests: find the LAN IP (`ipconfig getifaddr en0`), stream the same request to http://<LAN-IP>:18821 vs 127.0.0.1, compare time to first byte/first token and inter-chunk gaps; read studio_gateway.py streaming code for buffering/flush/TCP_NODELAY. Inspect studio.html for features gated on location/host (warm-up, speculative prefill, service worker).
- Image tests: use a real photo (e.g. 3–4 MP JPEG) through the page code path (resize/encode in studio.html, `/v1/chat/completions` with image_url), time each stage; read spec/studio-attachment-latency notes first.

## Requirement → task
R1 → T2, T3 · R2 → T3 · R3 → T4 · R4 → T5 · R5 → T6 · R6 → T7
