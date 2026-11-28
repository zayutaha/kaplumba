# Implementation notes

## Handover

- User selected Splash over llama.cpp and requested the existing Studio web UI.
- Parent scope is in `spec/inkling-performance/`; this task must not run any model or start Splash.
- The existing backend is `KaplumbaModelOwner` in `crates/server/src/worker.rs`; CLI server dispatch is `crates/cli/src/serve.rs`.
- Use an explicit URL and preserve the local engine path as default.
- The coordinator owns model/browser tests and all commits.
