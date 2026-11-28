# Worker rules

1. The source of truth is `spec/inkling-moe-prefill-occupancy/spec.md`, `plan.md`, `tasks.md`, and the task file passed to the launcher.
2. This is T1 read-only audit only. Do not modify source, build, run tests, start/contact a model process, or use GPU jobs.
3. Do not stage or commit. Write only the requested report in the isolated Splash worktree.
4. Preserve exact weights/KV, answer quality, existing memory ceiling, and single-model-process rule in recommendations. No external hardware or cloud.
5. Distinguish source facts from inference and call out any uncertainty that blocks exact output preservation.
