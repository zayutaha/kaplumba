# Tasks

- [ ] T1 — In isolated Splash `runtime/model/ExpertStore.cpp`, add opt-in stage timing/read-completion records tied to route sequence. Verify with the isolated build and focused synthetic fixture; no model load.
- [ ] T2 — In isolated Splash `dev/tests/engine/expert_store_test.mm`, validate trace off/on, record association and fields, then sabotage one asserted field and confirm the test fails before restoring and rerunning. Save receipts and update parent task/notes. No model load.
