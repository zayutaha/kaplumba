# Tasks

- [ ] T1 — Luna implement a bounded branch-aware state-reclaim preference and a real `CacheFixture` regression in `runtime/engine/Cache.cpp`, related cache headers only if necessary, and `dev/tests/engine/engine_cache_test.cpp`. Keep existing state cap, identity, pinning, class, disk and progress behavior. Test branch vs leaf candidates, linear-chain behavior, exact salt/token isolation, pinned/resume points, and reclaim fallback. Prove fail-then-pass by sabotaging the new preference branch and reverting it. Run focused cache test and existing relevant tests; report build/toolchain failures without committing or deploying. Use the exact source tree/build constants and an isolated worktree/output directory.

Implementation begins after the committed spec, plan, and task checklist exist. Coordinator reviews and commits one task only after tests pass and notes are complete.
