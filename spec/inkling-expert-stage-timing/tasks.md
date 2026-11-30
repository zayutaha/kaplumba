# Tasks

- [x] T1 — In isolated Splash `runtime/model/ExpertStore.cpp`, add opt-in stage timing/read-completion records tied to route sequence. Isolated Splash build succeeded; full synthetic expert-store fixture passed with trace unset, `0`, and `1`. Commit: `14ed8cac`.
- [x] T2 — In isolated Splash `dev/tests/engine/expert_store_test.mm`, validate trace off/on, record association and fields, then sabotage one asserted field and confirm the test fails before restoring and rerunning. Save receipts and update parent task/notes. No model load. Commit: `6b1bae78`.
