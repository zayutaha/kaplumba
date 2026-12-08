# Plan: wide search rename + tuned deep search

## Layout (all paths relative to `spec/deep-search/`)

```text
work/server/            edited copies of the deployed Studio files (studio.html, studio_gateway.py,
                        studio_tools.py, studio_kv_leases.py, skills/, studio-assets/models.json)
research.md             R1
battery/questions.jsonl R7: {id, area, question, reference, check: exact|contains|set|rubric, rubric?, source_url}
harness/                R8: run_gateway.sh, drive.cjs (playwright-core), score.py, runs/<variant>/<id>.json
results.md              R8 summary tables + failure patterns per iteration
tests/                  R10
implementation_notes.md running log (worker appends)
```

## Running the work copy (R9)

Overlay the work copy on a full copy of the deployed package so imports
(`errors`, `studio_memory`, `studio_pdf`, …) resolve:

```bash
RUN=~/.kaplumba/work/deep-search-run           # outside the repo
rm -rf $RUN && mkdir -p $RUN && cp -R ~/.kaplumba/bin/stack-s93/root/server $RUN/server
cp -R spec/deep-search/work/server/. $RUN/server/
PYTHONPATH=$RUN ~/.kaplumba/splash-runtime/.venv/bin/python -m server.studio_gateway \
  --backend http://127.0.0.1:9321 --backend-kind splash --port 18841 --test-mode
```

Headless Chrome: `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`,
playwright-core at `~/.npm/_npx/e41f203b7505f1fb/node_modules/playwright-core`
(see `spec/multi-tab-kv/live_tabs.cjs` for a working driver: settings seeded
via `localStorage["studio.settings"]`, `send()`, `busy`/`sending` globals,
usage parsed from SSE). Use a fresh browser context per question.

## Rename (R2)

Mechanical rename in `studio.html`, then back-compat:
- display: `p.searchMode === "deep"` labels → wide; a new `searchMode === "deep"` label
  ("Deep search N×", "Deep searching") is the new mode's.
- `searchDecision()`: `mode: "wide"` → wide; `mode: "deep"` → the new deep flow
  (plan) unless history/back-compat says otherwise. Saved messages keep their
  tool parts; rendering reads old parts whose `searchMode` is `"deep"` but whose
  message predates this change as wide: mark new-deep parts with `searchMode: "deep2"`
  internally or a version field, whichever keeps old chats correct. Document the choice.

## Deep mode (R3–R6)

- State: `busy.wide` (old), `busy.deep` (new) with `deepStarted`, counters, budgets.
- Plan turn: system/turn note instructs: read the deep-research skill, then output a
  plan (no searching yet). Studio renders the plan with a Start button; the user
  message is marked `_studioDeepPlan` so the next turn knows a plan is pending.
- Approval detection: next user message matching `/^(ok|okay|go|start|yes|run it)\b/i`
  or the Start button → research turn with the plan in context; otherwise a
  revise-plan turn.
- Research turn: budgets 40/60/10 min; `MAX_ROUNDS` for deep ≥ 60; per-round notes
  report remaining budget; on exhaustion the existing "answer now" path.
- Skill injection: load `deep-research` content via `skill_read` once per deep turn
  and include it in the turn's system note (not as a tool round trip) so the
  model always has it; measure its token size.
- Toggle: settings key `deepSearch`; pill next to Search; forces deep for the next
  send.

## Tuning loop (R7–R8)

1. Build the battery (web research for references; verify each answer at its
   source URL). No-search baseline through the same page with Search off;
   replace questions answered right without search.
2. Variants: `wide` (today), `deep-min` (skill = 5 lines), `deep-v1…vN`.
   Each run stores the full transcript (tool calls, pages read, answer).
3. Scoring: automatic for exact/contains/set; rubric items judged by the worker
   reading the answer + references; record the judgement text.
4. Between iterations, read failing transcripts, write down the failure pattern
   (e.g. stops after snippets, repeats queries, never reads primary source,
   loses sub-questions, budget burn on one site), change the skill to address
   it, rerun the battery (or the failing subset plus a 10-question regression
   sample, then the full battery for the final).
5. Keep variants that improve; revert ones that do not. Final = best overall.

Concurrency: ≤ 2 harness chats at once (engine lanes). A full battery at
~5–10 min/question ≈ 2–4 h per variant with 2 lanes; plan the time budget
accordingly (subset iterations, full runs for wide, deep-min, final).

## Dead-end tests and read_page modes (R12–R13), after T7 part A

Part A baselines (wide, deep-min) finish on the old read_page so they stay
comparable with each other. Then: implement R13 in `work/server/studio_tools.py`
(+ hints in `studio.html` and skills) with fixture-server tests; add
`--search-faults` to the test gateway (applied only in `/studio/tool` handling
when the request carries the scenario header; production path untouched;
a test proves no fault applies without `--test-mode`); write
`battery/faults.jsonl` (S1–S6 with question, reference, rule) and
`battery/hard.jsonl`; harness gets `--scenario`; run baselines for wide and
deep-min on the new read_page (faults ×2 trials, hard ×1, wide 40-battery
re-run). Part B then tunes against all three: main battery, faults, hard.

## Risks

- Live engine shared with the user: queueing delays; never purge (R9).
- DuckDuckGo rate limits: `find_urls` already falls back (lite endpoint);
  record failure rates; space requests if needed.
- Judge bias: rubric judging by the worker; keep the rubric explicit and the
  judgement text in the run file.

## Requirement → task

R1 → T1; R2 → T2; R3–R5 → T3; R9 → T4; R7 → T5; R8 harness → T6; R6+R8 tuning → T7; R10 → T8; R13 → T7b; R12 → T7c; deploy → T9.
