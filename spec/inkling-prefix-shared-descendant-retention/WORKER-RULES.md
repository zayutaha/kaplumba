# Worker rules

1. Read this spec folder's `spec.md`, `plan.md`, and `tasks.md`; they are the source of truth.
2. Complete T1 only in an isolated Splash worktree. Do not start/contact a model or server, run a live request, use GPU jobs, or deploy.
3. Use a task-local build directory. Run only focused non-model cache tests; do not sabotage (coordinator handles T2).
4. Do not stage or commit. Write only `t1_worker_report.md` in the worktree copy.
5. Change no public API, prompts, model math, KV values, cache limits, slots, or persistent formats. Keep fallback progress and exact token/image/salt identity.
6. User constraints: no quality loss, no memory increase, one model process, no extra hardware/cloud/external storage, and no llama.cpp.
