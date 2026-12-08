# Tasks: `deep-search`

Worker: Codex CLI (gpt-6-luna). Workers do not commit; the coordinator marks tasks done with commit hashes.

- [x] **T1:** `research.md` (R1): web research on deep-research methods; techniques + applicability to a small local model.
- [x] **T2:** Rename current deep → wide in `work/server/studio.html` + `skills/web-research/SKILL.md` (R2) with back-compat. `tests/test_rename.mjs` passes; label sabotage fails as expected.
- [x] **T3:** Deep state/budgets/round cap, toggle entry, `deep2` rendering, cached skill injection, remaining-budget text, plan confirmation and approval flow, answer-format note, and plan tests with sabotage coverage. `test_deep_plan.mjs`, `test_deep_mode.mjs`, `test_rename.mjs`, and `test_test_mode.py` pass. Headless deep and wide smoke transcripts saved under `harness/smoke/`.
- [x] **T4:** `--test-mode` in `work/server/studio_gateway.py` (R9) + `tests/test_test_mode.py`; HTTP checks pass, purge-guard sabotage fails as expected.
- [ ] **T5:** `battery/questions.jsonl` (R7): ≥ 40 verified questions, ≥ 7 per area; no-search baseline; replace trivially answerable ones.
- [ ] **T6:** `harness/` (R8): test gateway runner, page driver, scorer, run storage; smoke-run 2 questions.
- [ ] **T7:** Tuning (R6, R8): wide baseline, deep-min, ≥ 3 skill iterations, final full-battery run; `skills/deep-research/SKILL.md`; `results.md`.
- [ ] **T8:** Tests (R10) with sabotage checks; record failure messages.
- [ ] **T9 (coordinator):** verify, deploy to `stack-s93` + mirror, live check, commit.
