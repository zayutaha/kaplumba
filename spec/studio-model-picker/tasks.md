# Tasks

- [x] T1a — Add Rust top-level catalog discovery in `crates/server/src/studio_models.rs`; group split GGUFs, match projectors, skip draft-only roots, and generate opaque stable IDs. Four focused tests pass, including nested-root boundary and split-file cases. Commit recorded after this step.
- [ ] T1b — Add local preparation/model-check mapping in `crates/server/src/bin/studio_model_manager.rs`; use family-matched locally available drafts and turn Splash validation failures into disabled reasons. Test on fixture candidates and the installed Prime/current model metadata.
- [ ] T2 — Add Rust model supervision and the shell entry point in `crates/server/src/bin/studio_model_manager.rs` and `scripts/splash-studio-models`; serialize stop/start, keep one backend, and roll back on startup failure. Test lifecycle and failure recovery with stub processes.
- [ ] T3 — Add the Studio model picker and transition/profile refresh in `spec/studio-rich-components/work/studio.html`; preserve chats and disable switching during generation. Test enabled/disabled entries, loading, failure, and successful selection in browser.
- [ ] T4 — Back up and deploy the verified manager, wrapper, and page to `~/.kaplumba/bin` and `~/.kaplumba/bin/stack-s93/root/server`; smoke-test Prime and current Inkling switching through Studio; confirm one backend at a time. Record backup path and evidence.
