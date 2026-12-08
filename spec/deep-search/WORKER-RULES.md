# Worker rules (spec/deep-search)

1. `spec/deep-search/spec.md`, `plan.md`, `tasks.md` are the source of truth. Do T1–T8 in order; T9 is the coordinator's.
2. Edit only inside this worktree, under `spec/deep-search/` (work copies in `work/server/`). Scratch files outside the repo go under `~/.kaplumba/work/deep-search-run/`.
3. Never touch the deployed trees `~/.kaplumba/bin/stack-s93/` or `~/.kaplumba/studio-runtime/`. Never start, stop or restart the Splash backend, engine, gateway on :18821, or the Studio model manager. Never load a model (i.e. never start another model process). Sending chat requests to the ALREADY-RUNNING engine through your own --test-mode gateway is NOT loading a model: it is required for T5–T7 and allowed. Never call `/v1/cache/purge` or `/v1/memory/release` on the backend.
4. Talk to the live engine only through your own test gateway started with `--test-mode` on a spare port (18841), as in plan.md. At most 2 concurrent model conversations. Stop your test gateway and browsers when done.
5. Use web search for T1 and to build/verify T5 references.
6. Do not stage or commit. Append to `implementation_notes.md` as you go; keep `tasks.md` checkboxes updated (no hashes).
7. Every test claim needs a sabotage check (break it, see it fail, restore) recorded in the notes.
8. When finished (or blocked), write `spec/deep-search/worker_report.md`: what was done, test results, tuning results summary, and anything left.
