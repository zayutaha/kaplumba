# Tasks

- [x] T1 Harness `suite.mjs`: extract marked prompt block, side gateway on 18823, tool loop with stubs, cases C1–C11, checkers, `--selftest` sabotage proof. Test: selftest fails every bad sample.
- [x] T2 Baseline: run the suite on the current prompt (×2 runs) to record today's failures.
- [x] T3 New static system prompt: formatting + length sections; markers in studio.html. Test: C2,C3,C7,C8,C9,C11.
- [x] T4 Add tool-use sections (search policy, visuals only on request, code when needed). Test: C1,C5,C6,C10,C11.
- [x] T5 Per-turn reminder stored at send time (date + format + state note); old `_studioPolicy` replay. Test: C4 + unit check that history bytes are stable across turns.
- [x] T6 Blocked-tool results tell the model to continue. Test: C10.
- [x] T7 Rewrite tool descriptions (studio_tools.py) and skills; remove structured-guides, code-tools; limit render_component shapes. Test: C1,C5,C6 + component tests.
- [x] T8 Remove keyword routing and dead policy code. Test: full suite once + deep-search routing test.
- [ ] T9 Full suite ×5, Thinking off and on; iterate wording until acceptance.
- [ ] T10 Deploy with backup, restart 18821 gateway only, browser smoke check, old chat renders.
