# T1g Luna task — active engine source provenance

Read the T1g entry in `spec/inkling-studio-options-visuals/tasks.md`, the full Studio options spec/plan, and `t1f_cache_identity_audit.md` first.

## Assignment

Read-only audit the active model service and its packaged `engine/splash` binary to establish whether any currently available source tree can be proven to produce build id `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0` reported by `/status`. Candidate source roots already checked by the coordinator are:

- `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-profile-src`
- `/Users/zayaantaha/.kaplumba/splash-runtime/server-src-9513de3`
- `/Users/zayaantaha/.kaplumba/dev/wt-rebuild`
- `/Users/zayaantaha/.kaplumba/bin/stack-s93/root`
- The packaged service root `/Users/zayaantaha/.kaplumba/verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26`

Determine whether the released bundle contains provenance metadata, a matching source archive, or only the engine binary. Inspect the exact build-id computation and identify any additional local candidate sources from these named Kaplumba directories only. Do not search the entire disk.

## Constraints

- Do not load a model, make HTTP/service requests, stop/restart processes, build, benchmark, or edit source/live installation files.
- Do not edit the user's running service or change its files.
- The task must remain read-only and must not propose unverified engine changes.
- Use the Codex CLI Luna worker through `cxjob.py`, as the user requested. Do not stage or commit.

## Deliverable

Write `spec/inkling-studio-options-visuals/t1g_build_identity_audit.md` in your worktree. Include exact commands, candidate roots and deterministic ids, binary path/hash, provenance evidence, and a definite conclusion: matching source found / no matching source found / cannot establish. If no match is available, specify the minimum safe next step needed before performance or cache engine work can continue.
