# Implementation notes: `multi-tab-kv`

Running log, newest first.

## 2026-12-08 — pre-implementation facts

- Live engine build `src-34840dbb989903ca5291d512543d49c96f23d9a408ad1be9ed305c111e517f77` = `~/.kaplumba/work/kv-opt-lossless` commit `7fd28e5` (computed with `dev/tools/build_identity.py write` over each recent commit; HEAD `caaad9b` = `src-b258429a…`, not deployed). Engine work for this spec lives in worktree `~/.kaplumba/work/multi-tab-kv` (branch `multi-tab-kv`), so the deploy is live + this change only. **Whoever deploys next from `kv-opt-lossless` must merge branch `multi-tab-kv` first**, or segmented purges degrade to keeping only the first chain.
- Live processes: engine `splash serve-native` (PID 16906) under backend `server.server` (PID 16905, port 9321, `PYTHONPATH=~/.kaplumba/studio-runtime`), gateway `server.studio_gateway` (PID 16981, port 18821, `PYTHONPATH=~/.kaplumba/bin/stack-s93/root`), manager `~/.kaplumba/bin/studio-model-manager` (PID 75609).
- The deployed `studio.html`/`studio_gateway.py` (`stack-s93` == `studio-runtime` copies) are ahead of the repo's `spec/studio-rich-components/work/` copies; the deployed files are the source edited here.
- Same day, unrelated quick fix (user request, no spec): mid-chat thinking-effort switch no longer re-reads the chat (Studio keeps the chat's first effort in the template line and adds the template's own `Thinking effort level: X` line as a later system message). Live test: switch high→low reused 3,200/3,331 tokens, low→instant 3,328/3,461; control (fix off) 3,008/3,562 (shared prefix only). Backups `*.pre-effortsplit-20261208-*`.
