# Implementation notes

Research-only task. No runtime code, live service, GPU, or model process is authorized. The live capture is from a brief user-approved idle window, with the original engine restored afterward; see the parent spec's evidence and implementation notes.

## Worker handover

- Use a separate Git worktree and `CARGO_TARGET_DIR` as required by repository policy. No concurrent edits to the parent spec or its evidence.
- Do not run any model or GPU benchmark. Preserve the distinction between observed route misses, replayed cache misses, packed-byte proxies and actual read completion timing.
- Worker must not commit. Coordinator reviews the report, merges task status and commits.
