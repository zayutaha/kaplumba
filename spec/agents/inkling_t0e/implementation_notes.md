# Handover notes

- Parent specification: `spec/inkling-performance/`.
- T0-B1 scaffold is in the previous worker worktree and not yet in the parent checkout; the coordinator will carry it into this worktree after committing its direct-route portion.
- No model load or live benchmark is authorized. Own only `spec/inkling-performance/bench/` and `spec/agents/inkling_t0e/`.
- Preserve actual llama.cpp API routes and prompt/timing field names from the local docs.
