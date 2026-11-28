# Implementation notes

## 2026-11-28

- User corrected the UI target: the intended Unsloth-style page is `~/.kaplumba/bin/stack-s93/root/server/studio.html`; port 3000 served the separate Kaplumba-branded page. Port 3000 and the temporary `splash-studio --port 9321` launcher process were stopped. Inkling Splash remains ready on port 9321 with exact BF16 KV and the 8 GiB expert cache.
- `~/.kaplumba/bin/splash-studio` was restored byte-for-byte from the temporary backup; do not edit it. Its existing `--port` branch can reuse any ready service exposing `/status`.
- Splash `/props` returns 404; `/status` and `/v1/models` provide readiness, context, model id, and reasoning metadata. The existing gateway's default backend calls `/props` and rewrites sampler field names, so an explicit Splash mode is required.
