# Handover notes

- Parent scope: `spec/inkling-performance/`.
- Exact lead: `https://github.com/renoirvieir4/llama.cpp/commit/0280b55a24727af3d2bb53dddb6faf1da358b44e`.
- Reddit lead: `https://www.reddit.com/r/LocalLLaMA/comments/1y5bqxj/3x_speedup_of_dflash2_for_inkling2m_on_llamacpp/`.
- No model run, no source modification, no code copying, and no commit.
- Own only `spec/inkling-performance/research/t1c-fork.md` and `spec/agents/inkling_t1c/`.

## T1-C completion

- Read `WORKER-RULES.md`, this agent's spec/plan/tasks, and parent `spec/inkling-performance/research/t1-audit.md` before research.
- Exact fork commit `0280b55a24727af3d2bb53dddb6faf1da358b44e` is one commit after `74fb6ace6e73cc28a4151c4e3ecae75dca51a65f`; GitHub API reports 9 files and +189/-6. Its patch adds visit-state capture and final norm capture (`src/models/inkling2.cpp`, `src/models/models.h`); DFlash target visit handling, Inkling token RMS norm, real-vocabulary head slicing and optional post-correction soft-cap (`src/models/dflash.cpp`); position-indexed end-message fold rollback (`src/llama-context.cpp/.h`); metadata keys and converter (`src/llama-arch.*`, `src/llama-hparams.h`, `convert_inkling2_dflash2_to_gguf.py`).
- Upstream PR #33073 merged as `55d482814bb3b985daa7bfa175c6d628fc27beac`; merged commit has 8 files, reflecting a review refactor versus the fork diff. Official `v1.1.0` tag resolves to commit prefix `1715275`, before PR merge; release was published 09:16Z, PR merged 12:47:57Z on Nov 26, 2026. GitHub compare shows 55d4828 after the v1.1.0 tag.
- MIT license checked at fork commit `LICENSE` lines 208-225. No test files changed in the merge commit. PR discussion references a separate flaky acceptance-length CI assertion; do not claim the PR adds test coverage or proves speed/quality.
- Source facts and the exact local A/B proposal are in `spec/inkling-performance/research/t1c-fork.md`. Reddit's reported 3x speedup remains unverified and is not an M4 Pro forecast.
- Checks: GitHub primary source commit/PR/release pages opened; GitHub API queried for exact commit parent/files, PR merge SHA/time, release tag and compare. `git cat-file` confirmed the fork commit is not present in this worktree. No runtime build, model process, benchmark, source edits, staging, or commits.
