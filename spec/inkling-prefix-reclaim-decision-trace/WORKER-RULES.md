# Worker rules

1. Read this spec folder's `spec.md`, `plan.md`, and `tasks.md`; they are the source of truth.
2. Complete T1 only in your isolated Splash worktree. Do not run a model, server, browser, live request, GPU job, or test requiring Metal/model loading.
3. Use a task-local build directory if any non-model C++ test/build is needed; no shared build output. Report exact commands and outcomes.
4. Do not stage or commit. Write notes/report only in the main repository's `spec/inkling-prefix-reclaim-decision-trace/t1_worker_report.md` via your worktree copy.
5. Keep the diagnostic code compiled out by default, bounded/non-throwing when enabled, and free of user prompt/token content.
6. User constraints: exact weights/KV and outputs, no quality loss, no memory increase, one model process, no external hardware/storage/cloud, and no llama.cpp.
