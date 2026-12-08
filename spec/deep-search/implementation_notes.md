# Implementation notes: `deep-search`

Running log, newest first. Worker: append facts, numbers, commands, dead ends.

## 2026-12-08 — coordinator, pre-implementation

- Work copies in `work/server/` were taken from `~/.kaplumba/bin/stack-s93/root/server/` right after `spec/multi-tab-kv` deployed (same content as `~/.kaplumba/studio-runtime/server/`). The live page includes the multi-tab KV lease client and the mid-chat thinking-effort fix (`_studioEffort`, `effortLines`); keep both working.
- Codex web search: `codex exec -c 'web_search="live"' …` works (verified).
- Live engine: build `src-68c3ba9f…`, backend :9321, gateway :18821, `--max-concurrent-requests 2`.
