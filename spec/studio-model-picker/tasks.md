# Tasks

- [ ] T1 — Add Rust catalog discovery and prepared-model metadata in `crates/server/src/bin/studio_model_manager.rs`; exclude draft-only targets, use family-matched locally available drafts, and validate path-safe IDs. Test supported, unsupported, draft-only, malformed, and traversal cases.
- [ ] T2 — Add Rust model supervision and the shell entry point in `crates/server/src/bin/studio_model_manager.rs` and `scripts/splash-studio-models`; serialize stop/start, keep one backend, and roll back on startup failure. Test lifecycle and failure recovery with stub processes.
- [ ] T3 — Add the Studio model picker and transition/profile refresh in `spec/studio-rich-components/work/studio.html`; preserve chats and disable switching during generation. Test enabled/disabled entries, loading, failure, and successful selection in browser.
- [ ] T4 — Back up and deploy the verified manager, wrapper, and page to `~/.kaplumba/bin` and `~/.kaplumba/bin/stack-s93/root/server`; smoke-test Prime and current Inkling switching through Studio; confirm one backend at a time. Record backup path and evidence.
