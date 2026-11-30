Read `WORKER-RULES.md` first.

Complete T5 only from `spec/inkling-performance-100tps/tasks.md`. Read the full spec, plan, tasks, implementation notes, T3 feasibility report, and T4 current-live summary.

Determine whether any local source snapshot exactly matches the currently serving engine build ID `src-d9d5be5f4da524730ec718e4996cea6481852c51960a7c97e78e9e4e867dc514`. Audit existing source directories, retained worktrees and build artifacts; compute identities using each tree's own build-identity inputs/constants, never by assuming the Git revision is the build ID. Record exact paths, revisions, derived identities, commands and limits. Trace whether a supported compiler/build route exists for the matched source without altering global developer settings.

Write only `spec/inkling-performance-100tps/research/current-build-source.md`. Do not build, edit source, contact the live service, use ports 9321/18821/18826, load a model, run GPU jobs, or modify Git state. If the exact source is unavailable, distinguish what was searched from what remains unknown and give the safest next action; do not claim a candidate can be validated on a different build. Run `git diff --check` on the report and finish with a concise status summary.
