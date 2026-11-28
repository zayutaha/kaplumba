# Tasks

- [x] T1 — Luna read-only audit concluded existing traces do not establish whether T5's reclaim preference was reached in the failed live sequence. The full trace shows the shared state survived; the earlier lost-state replay lacks a retained trace and candidate lease set. The T5 fixture requires an unrelated pressure state that may not exist in the live graph. Report: `t1_worker_report.md`. No model, service, build, tests, or source edits. Coordinator report commit: `0fc29a58`.
