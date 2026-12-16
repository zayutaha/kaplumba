# Tasks: `deep-search`

Worker: Codex CLI (gpt-6-luna). Workers do not commit; the coordinator marks tasks done with commit hashes.

- [x] **T1:** `research.md` (R1): web research on deep-research methods; techniques + applicability to a small local model.
- [x] **T2:** Rename current deep → wide in `work/server/studio.html` + `skills/web-research/SKILL.md` (R2) with back-compat. `tests/test_rename.mjs` passes; label sabotage fails as expected.
- [x] **T3:** Deep state/budgets/round cap, toggle entry, `deep2` rendering, cached skill injection, remaining-budget text, plan confirmation and approval flow, answer-format note, and plan tests with sabotage coverage. `test_deep_plan.mjs`, `test_deep_mode.mjs`, `test_rename.mjs`, and `test_test_mode.py` pass. Headless deep and wide smoke transcripts saved under `harness/smoke/`.
- [x] **T4:** `--test-mode` in `work/server/studio_gateway.py` (R9) + `tests/test_test_mode.py`; HTTP checks pass, purge-guard sabotage fails as expected.
- [x] **T5:** `battery/questions.jsonl` (R7): 40 questions, 8 per area. Completed verified nosearch baseline and replacement loop; final result 0/40 correct. `battery/baseline.jsonl` records id/correct/score/notes.
- [x] **T6:** `harness/` (R8): nosearch request invariants, argparse scorer, runner and run storage verified. Wide and deep smoke each score 2/2; both deep plans used canned fallback.
- [x] **T7 part A:** Fixed plan generation and measured 10/10 model-written plans; completed and scored full 40-question `wide` and `deep-min` baselines, added per-run R11/citation/effort annotations, and reviewed deep-min failures. See `results.md`. Part B iterations remain under T7b/T7c.
- [ ] **T7b:** R13 text/PDF/TLS work. Text/no-text PDFium fixture, exact 60,000 cap, group sabotage, inline JS syntax, TLS self-signed fixture, system trust and DNS/cert distinction are implemented/tested. Remaining: six-PDF acceptance is 5/6 (NCERT, arXiv, IRS, Federal Reserve, and a 10.87 MB Canada PDF returned text; eScholarship timed out at 60 s), enforce a strict ≤30-second total request bound, and rerun the full acceptance after eScholarship is reachable. Live NCERT returns text. See implementation notes.
- [ ] **T7c:** Partial: test-gateway `--search-faults`, scenario header handling, `--scenario`, R12 scorer pass rules, and S1–S6 skeleton are present. The ≥16-question hard battery exists and the step-6 high-effort no-search run completed 16/16 with no actual tool endpoint calls. Remaining: verify all scenario references and deterministic behaviors end to end, finish R16 quoted-evidence scoring, and run requested wide/deep baselines (excluded here by the user's step-6-only model-run constraint).
- [ ] **T7d:** Partial: `--effort instant|high`, effort-specific run folders/request assertion, existing repeat-query/re-read and budget-exit answer behavior, and guard tests added. Remaining: run evaluations, complete R15 pass metrics, R16 quoted-evidence judge redo and sabotage/verification.
- [ ] **T7e:** R17 remove wide search (normal + deep only; normal keeps parallel queries), back-compat tests; baselines switch to `normal`.
- [ ] **T8:** Tests (R10) with sabotage checks; record failure messages.
- [ ] **T9 (coordinator):** verify, deploy to `stack-s93` + mirror, live check, commit.
