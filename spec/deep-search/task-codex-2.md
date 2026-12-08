Continue spec/deep-search in this worktree. Read WORKER-RULES.md, then spec/deep-search/spec.md, plan.md, tasks.md, implementation_notes.md and worker_report.md (a previous run's partial status).

THIS RUN: finish the code tasks T2, T3, T4 and their R10 tests (the T8 parts that cover T2–T4). Not the battery/harness/tuning (T5–T7); a later run does those.

This is a non-interactive batch run. No human will read or answer you until the run ends, and ending your reply ends the job. Do not stop to report progress, ask questions, or summarise partial work. Keep working until every item below is done and tested, or you hit a hard external blocker (then say exactly what blocked you).

Done means all of these are true:
1. T2: no model- or user-visible "deep" remains for the old mode; `mode: "wide"` runs today's fan-out with the 12/12 caps; old saved chats (`searchMode: "deep"` parts, `_studioDeepSearch`, `mode: "deep"` calls in history) render and behave as wide.
2. T3: deep mode works end to end in the page: toggle pill next to Search (persisted), model-chosen `mode: "deep"` entry, plan turn → Start button / "ok" → research turn with the plan in context, other replies revise the plan; deep budgets 40 find_urls / 60 read_page / 10 min with an answer-now exit; skills/deep-research/SKILL.md (a short placeholder you mark as untuned) injected into deep turns; Answer now works in deep.
3. T4: `--test-mode` refuses purges and KV lease routes, with an HTTP test.
4. Tests (R10) for 1–3: inline-script syntax check, node/headless tests of the behaviours, each sabotage-checked with the observed failure message in implementation_notes.md.
5. A headless-browser check of the page against your --test-mode gateway on :18841 (live backend :9321, at most 2 conversations): one wide question and one deep question through plan approval to a final answer, transcripts saved under spec/deep-search/harness/smoke/.
6. tasks.md checkboxes and implementation_notes.md updated; worker_report.md rewritten with the final state.
