# Implementation notes: `deep-search`

Running log, newest first. Worker: append facts, numbers, commands, dead ends.

## 2026-12-08 — coordinator, pre-implementation

- Work copies in `work/server/` were taken from `~/.kaplumba/bin/stack-s93/root/server/` right after `spec/multi-tab-kv` deployed (same content as `~/.kaplumba/studio-runtime/server/`). The live page includes the multi-tab KV lease client and the mid-chat thinking-effort fix (`_studioEffort`, `effortLines`); keep both working.
- Codex web search: `codex exec -c 'web_search="live"' …` works (verified).
- Live engine: build `src-68c3ba9f…`, backend :9321, gateway :18821, `--max-concurrent-requests 2`.

## 2026-12-08 — worker progress

## 2026-12-08 — T5/T6 work in progress

- Added `battery/questions.jsonl` with 40 entries, eight each for school/exam, multi-hop, recent/niche, technical/docs, and product comparisons. Checked JSONL shape/counts. Includes full-answer-set NCERT exercises, a false-premise ISS item, official JEE PYQ, and dated 2025 primary-source questions.
- Source cross-check found two source/reference corrections before baseline: JEE Advanced 2025 Paper 1 Q1 is single-correct option C (−4), source `jeeadv.ac.in/documents/p1_solutions_final.pdf`; WHO's current publication identifier is `9789240112063` and its 1.2B tobacco-use figure belongs to the October trends report, while 6.1B protected is from the separate June epidemic report. Corrected the battery accordingly. The Digital Omnibus prompt pins its question to the 19 Nov 2025 proposal date because it has since been enacted; avoids presenting a proposal as current law.
- Added `harness/drive.cjs`, `run_batch.cjs`, and `score.py`. Driver seeds Search/Deep/Wide/effort settings, uses one fresh browser context per run, records message objects and raw per-request SSE (including args/results, bytes, timestamps, usage and budget exit text), approves deep plans, and saves per-variant JSON. The gateway returns 404 for KV leases by design; removed the lease wait from the driver. Do not add a lease wait: the test gateway cannot issue leases.
- `run_gateway.sh` must run foreground under an attached command session in this environment; detached background jobs are reaped when the command exits. PID is saved for `stop.sh`. The live gateway on :18821 and backend are untouched.
- Commands: `spec/deep-search/harness/run_gateway.sh`; `node spec/deep-search/harness/drive.cjs nosearch <id> '<question>'`; `node spec/deep-search/harness/run_batch.cjs nosearch 2`; `python3 spec/deep-search/harness/score.py nosearch`; `spec/deep-search/harness/stop.sh`.
- One no-search baseline for the JEE question finished in 22s, with Search off and high effort; model declined to supply a source-dependent answer. An earlier 2+2 harness probe temporarily occupied `runs/nosearch/school-01.json`; it was removed and the real battery question is being rerun. A first batch was interrupted while debugging lifecycle behavior; its orphan Chrome was killed. Driver now explicitly exits after closing browser and merges streamed tool arguments by call index. Current full-set NCERT baseline is running solo. No DuckDuckGo outcome has yet been observed in a completed wide/deep run; record any failures after smoke runs.
- The standalone NCERT baseline completed in 154s and failed every rubric point: the no-search answer fabricated 30 exercise questions instead of the seven groups and changed the content to irrationality proofs. That behavior is the intended failure signal for the full-set item. This exposed a bad source-code assumption in the first draft: `lemh1` is Class XII Mathematics, not Class X. Corrected Class X Maths prompts to the `jemh1` book and answer key (`jemh1.pdf` / `jemh1an.pdf`); aligned Exercise 1.1's reference with the seven groups in the 2026-27 NCERT reprint. Baseline rubric judgements are saved beside each run.
- Source review across product questions corrected several overgeneralized comparison facts. `source_url` accepts URL arrays for paired primary-source comparisons. Confirmed Pixel 10 vs Pro capacities (4970 vs 4870 mAh); Switch vs Switch 2 handheld screens; Sony XM5/XM6 battery specs (both 30h NC on / 40h NC off); Raspberry Pi 4's 2×4K30 or 1×4K60+secondary mode versus Pi 5's 2×4K60; and Kindle Paperwhite/Kobo Clara Colour IPX8 limits. Dropped warranty claims from the e-reader question because of region-specific terms.
- The current NCERT miscellaneous exercise no-search baseline finished in 461s after 15 blocked/attempted tool calls; the answer's completeness is under review. This run shows why the battery driver retains the 15-minute limit even with Search off.

- T1 complete: wrote `research.md` from current web research. Emphasizes plan/sub-question decomposition, interleaved search and reading, compact evidence ledger, source grounding, explicit stopping, and not extrapolating large/specially trained model scores to Inkling.
- Partial T2: `studio.html` now declares `quick|wide|deep`, search guidance distinguishes these modes, existing helper renamed `deepFindUrls` → `wideFindUrls`, current wide state renamed `busy.wide`, UI cards say “Wide search/ Wide searching”, and legacy saved card values `searchMode: "deep"` display as wide. `web-research/SKILL.md` refers to wide mode. The old wide fanout/cap was not fully audited against all paths; no runtime tests yet.
- Partial T4: `studio_gateway.py` accepts `--test-mode`; GET `/studio/kv/lease` and POST `/studio/kv/*` return 404; `/v1/cache/purge` returns 403. `python3 -m py_compile spec/deep-search/work/server/studio_gateway.py` passed. This is only a syntax check; no HTTP integration test or sabotage check was run.
- Important incomplete work: no actual deep plan/approval flow, separate 40/60/10-minute budgets, deep skill injection, auto-choice/toggle behavior, question battery, harness, model runs, results, or R10 sabotage-checked tests. T3 and T5–T8 remain open. No model was loaded directly and no deployed trees or live :18821 routes were touched.
- Do not interpret partial UI setting declaration as a working toggle: the pill is currently hidden and has no behavior. Do not use the current mode code for deployment.

## 2026-12-08 — worker run closeout

- Re-read `WORKER-RULES.md`, all four core spec files, and the prior `worker_report.md` before work.
- Confirmed `/health` and `/v1/models` on the permitted live backend :9321; model metadata reports Inkling 2 Mini. Chrome and the documented `playwright-core` installation are present.
- No new behavioral implementation or test was completed. The current diff remains partial: `searchDecision()` identifies model-selected deep, but `generate()` sets `busy.wide` and then calls the legacy fan-out; there is no plan approval state, separate deep budget, or functioning toggle. `--test-mode` guards are present in the gateway but lack an HTTP test.
- No sabotage check, browser smoke test, transcript, purge, release, deployed-tree edit, direct model load, stage, or commit was performed.
- `worker_report.md` records this incomplete state. Tasks remain open accordingly.
# T2 and T4 worker pass (2026-12-08)

## T2 — current deep mode renamed to wide

- `studio.html` now labels the old fan-out UI and helper output “Wide search” / “Wide searching”; prompt wording and identifiers use wide. `searchDecision` accepts both direct `{mode}` inputs and legacy tool-call arrays and routes `mode: "wide"` plus `mode: "deep"` to the same `wide` decision. `postTool` preserves the requested mode before normalizing it to `"wide"` for the existing fan-out helper. The schema keeps `"deep"` only as a documented backward-compatible alias.
- Saved tool parts with `searchMode: "deep"` already render through the same wide labels. `renderThread` now maps legacy `_studioDeepSearch` user/assistant markers to `searchMode: "wide"` on their `find_urls` parts. `web-research/SKILL.md` had no “deep” hits and was already using wide terminology.
- `node spec/deep-search/tests/test_rename.mjs` passes. It extracts the second non-empty inline script, runs `node --check`, checks the schema and user-facing labels, and evaluates `searchDecision` with stubs for both mode values.
- Sabotage: changed the visible pill text to `Deep search`; test failed with `AssertionError [ERR_ASSERTION]: user-visible search labels must not say Deep search or Deep searching`. Restored the file and reran successfully.

### Remaining case-insensitive `deep` hits in `work/server/studio.html`

`grep -n -i deep` after the rename reports these eight lines:

- 1353 and 1373: `p.searchMode === "deep"` checks. Kept to render old saved tool parts as wide.
- 1508 and 1509: `_studioDeepSearch` checks. Kept to identify old user/assistant messages; their `find_urls` parts are rendered as wide.
- 1773: schema enum and description. Kept so old/model-emitted `"deep"` calls remain accepted as a wide alias.
- 2343: `searchDecision` accepts `"deep"` alongside `"wide"`. This is the compatibility behavior required by R2.
- 2423: `postTool` translates a requested `"deep"` alias to `"wide"` before dispatch. This preserves the old call’s wide fan-out.
- 3231: `_studioDeepSearch` is removed when the user edits/rebuilds an old message. Kept as the legacy metadata key; rendering maps it to wide first.

There are no case-insensitive “deep” hits in `work/server/skills/web-research/SKILL.md`.

## T4 — test-mode HTTP guards

- Added `tests/test_test_mode.py`. It overlays the work copy on the installed server package in a temporary directory, starts `python -m server.studio_gateway --test-mode` on an ephemeral free port, and points it at an in-process recording fake backend.
- `python3 spec/deep-search/tests/test_test_mode.py` passes: cache purge returns 403 and is not forwarded; KV lease GET and keep POST return 404.
- Sabotage: disabled the cache-purge test-mode guard temporarily. The regression test failed with `AssertionError: 200 != 403`; fake backend received the request. Restored the guard and reran successfully.

## Commands

```sh
node spec/deep-search/tests/test_rename.mjs
python3 spec/deep-search/tests/test_test_mode.py
```

## T3 part A worker pass (2026-12-08)

- Added initial independent deep state and 40/60/deadline budget predicate, 80-round cap, `deep2` searchMode label; the legacy `deep` render tag remains wide, while `deep2` identifies new deep calls.
- Added `deepSearch` setting/pill and start-state; tool group checks include deep. Added placeholder `work/server/skills/deep-research/SKILL.md` and toggle-path GET via existing `skillsApi`.
- Added `tests/test_deep_mode.mjs` with syntax, budget boundary, mode and wiring assertions. `node spec/deep-search/tests/test_deep_mode.mjs` passed.
- First `test_rename.mjs` run failed because its old assertion prohibited the newly required Deep search pill (AssertionError at test_rename.mjs:13). Updated that assertion and the old deep-alias expectation; rerun pending.
- Mode choice sets `searchMode="deep2"` for rendering; existing `searchMode="deep"` remains mapped to wide for saved history compatibility.
- This is a partial pass: model-selected deep skill injection and remaining-budget text in tool results still need completion; current toggle injection reads the skill before the user message. Sabotage checks for each new assertion group remain outstanding.

## T3 part A completion (2026-12-08)

- `studio.html`: cache `/studio/skills/deep-research` in `deepSkillLoad` for the page lifetime. Toggle-started sends use `loadDeepSkill()` (same fetch as before, now cached). If a model-selected `find_urls(mode:"deep")` starts deep mode, `generate()` awaits that cached fetch and appends the skill as an assistant turn note before the next round. The note remains in the conversation context for later rounds.
- Deep `find_urls` and `read_page` result strings now append `Deep search budget left: N searches, M page reads, K min.` after normal output and early failure/denial/cap results. Remaining counts clamp to zero; minutes floor; deadline is measured at result completion.
- Extended `tests/test_deep_mode.mjs` for skill fetch/injection/cache and toggle path, budget text formatting/wiring, 40/60/deadline exits, and toggle initialization. Sabotage checks (each restored before final rerun):
  - Skill injection removed (`if (false && content)`): failed with `AssertionError [ERR_ASSERTION]: The input did not match the regular expression /if \(decision\.deep\)[\s\S]*?yield loadDeepSkill\(\)[\s\S]*?if \(content\) ai\.parts\.push.../`.
  - Budget result append removed: failed with `AssertionError [ERR_ASSERTION]: The input did not match the regular expression /busy\?\.deep && ... deepBudgetLine\(busy\.deepState\)/`.
  - Search limit changed from 40 to 41: failed with `AssertionError [ERR_ASSERTION]: The input did not match the regular expression /find_urls\s*>=\s*40/`.
  - Toggle initialization forced off: failed with `AssertionError [ERR_ASSERTION]: The input did not match the regular expression /deep: !!S\.deepSearch/`.
- Final checks passed: `node spec/deep-search/tests/test_deep_mode.mjs`; `node spec/deep-search/tests/test_rename.mjs`; `python3 spec/deep-search/tests/test_test_mode.py` (2 tests).
- No model was loaded, no deployed tree or live service was touched, and no changes were staged or committed.

## T3 part B completion (2026-12-08)

- Added a tool-free plan request for toggle-started deep searches; the initial request body receives `tools: []`. In the unlikely case a model emits a tool call anyway, `toolOff()` refuses it with `Plan first; research starts after the user approves.` The plan is stored as assistant `_studioPlan`, and the originating user message receives `_studioDeepPlan: "pending"` plus `_studioDeepPlanText`.
- Model-selected `find_urls(mode:"deep")` calls are intercepted before execution, marked pending, and trigger a second plan-only model round with the deep skill and no tools. Emitted internal tool-token text is replaced with a readable structured plan.
- Approval matches the requested case-insensitive prefix list. Feedback creates a plan revision with the previous plan and feedback in its note. The Start research button sends the literal `Start research`. Approval includes the plan, skill, and final-answer format note in the research turn. Deep search remains enabled even when the ordinary Search setting is off; the part A run exposed this interaction.
- Pending plans clear, including their button metadata, when opening another chat or starting a new chat. Approval consumes the pending marker and removes the old plan button, so later replies are ordinary turns. Toggling Deep search off does not clear a pending plan.
- Added `tests/test_deep_plan.mjs`; the existing T3 test was adjusted for plan-first entry. All current checks pass: `node spec/deep-search/tests/test_deep_plan.mjs`, `node spec/deep-search/tests/test_deep_mode.mjs`, `node spec/deep-search/tests/test_rename.mjs`, `python3 spec/deep-search/tests/test_test_mode.py` (2 tests).
- Sabotage checks for the plan test were run and restored. Each returned exit 1 with an `AssertionError` identifying the missing contract: tools omission (`/const tools = options\.plan \? \[\] : toolSchemas\(\)/`), approval matcher (`AssertionError [ERR_ASSERTION]: okayish` from the pure `deepPlanAction` stub), feedback revision (`/revising ? "Revise the previous research plan/`), button send (`/input.value = "Start research"; autosize\(\); return send\(\)/`), new-chat expiry (`/function newChat...clearPendingDeepPlan/`), approval consumption (`/function consumeDeepPlan...delete reply._studioPlan/`), plan storage/rendering (`/ai\._studioPlan = planText/`), and answer format (`/Answer format: direct answer first.../`).
- Headless smoke used a work-copy gateway on :18841 with `--test-mode` against :9321, one browser conversation at a time. `deep-1.json` contains the plan, Start research approval, one search, one page read, and the final answer. `wide-1.json` contains a multi-source comparison, two searches (one wide), three page reads, and the final answer. Gateway and browser were stopped. An initial smoke attempt exposed the ordinary Search setting being off; the deep path was fixed and the wide smoke rerun with Search enabled. No model was loaded by the worker; the existing backend was accessed only through the test gateway.

## 2026-12-08 — T5/T6 continuation

- Nosearch semantics are being tightened: the nosearch driver explicitly assigns `TOOLS = []` in the Studio page after load and before `send()`. The completed run must carry request-body evidence that every `/v1/chat/completions` request omitted the `tools` property and that no `/studio/tool` request occurred; the driver aborts before writing a run if either invariant fails. This definition isolates model answer knowledge from Studio's academic-web-first policy, which can otherwise invoke tools even when the Search setting is off.
- `score.py` now uses real `argparse`, accepts one or more variants plus `--battery` and `--runs-dir`, and emits `--help` successfully. Rubric score is the fraction of rubric checks passed; automatic checks score matched items. The nosearch output is `id`, `correct`, `score`, `notes` JSONL.
- A previous interrupted run left child drivers alive after the batch controller was interrupted. All those drivers were terminated before the next run; the active nosearch batch now has one controller and at most two driver processes. The gateway is the work-copy `--test-mode` instance on :18841; live backend remains :9321. No model process was started by this worker.
- Scorer checks: `python3 harness/score.py --help` exits 0; a one-question exact-match fixture passed using both positional variant and explicit `--battery` / `--runs-dir`. Sabotage: disabled argparse help (`add_help=False`); `--help` exited 2, then source was restored and it exited 0. `node --check` passes for `drive.cjs` and `run_batch.cjs`.
- T5/T6 execution is currently blocked by the pre-existing backend at :9321: `/health` and `/v1/models` timed out repeatedly, while our test gateway :18841 returned `model is loading`. Two initial browser attempts timed out at 120s before `ready && model`; no prompts were submitted and no DDG calls occurred. Those browser/driver processes were terminated before restarting anything. No baseline scores or new smoke runs are claimed. The driver readiness timeout is now 15 minutes to accommodate an existing load; it does not load/restart the backend.
- Battery shape check: 40 questions, exactly 8 in each of five areas. The pre-existing `harness/smoke/deep-1.json` and `wide-1.json` are legacy transcript-only artifacts without the new timing/plan metadata; they do not satisfy the requested two-per-variant scored smoke.
- DDG failure rate and plan-fallback rate remain unmeasured (0 model runs completed under the new no-tools verification / new smoke batch).

## 2026-12-08 — T5/T6 resumed run

- Nosesearch means the page offers no tools: immediately before `send()`, the driver assigns `TOOLS = []` and replaces `toolOff` with a local denial. This handles an unsupported tool-shaped model response without allowing Studio to reach `/studio/tool`. The fetch wrapper also removes `tools` from each outgoing chat-completions body. A run is rejected if any captured chat request has a `tools` property or any `/studio/tool` endpoint request appears. `/studio/tools` (plural) is a capability-list GET, not a tool execution.
- First resumed attempt exposed that `TOOLS = []` and body stripping alone can still let an unsupported model tool-call reach `/studio/tool`; that run was rejected and not scored. The current driver denies the unsupported call in-page and verifies captured request bodies/endpoints before writing a run.
- `score.py` now uses `argparse`; for `nosearch`, an assistant-emitted tool-shaped delta that was denied locally does not invalidate an otherwise correct final answer. Wide/deep tool calls remain part of normal scoring.
- The test gateway is the work-copy `--test-mode` instance on :18841. Backend :9321 answered `/health` and `/v1/models` with HTTP 200 at 2026-12-08 13:35 IST. The existing shared backend was not started or restarted. At most two browser conversations run concurrently.

## 2026-12-08 — T5/T6 complete

- Nonesearch is defined as offering no tools at all. In `drive.cjs`, immediately before sending a nosearch prompt, the page sets `TOOLS = []`; the fetch wrapper removes any `tools` property from every chat-completions request. Before saving, the driver checks captured outgoing request bodies and URLs and fails if a chat body contains `tools` or a singular `/studio/tool` call occurred. Audited final current battery runs: all 40 carry `nosearch_verified`, have captured chat requests, omit `tools`, and contain no singular tool endpoint call. Unsupported tool-shaped model output was locally denied; it did not reach Studio tools. No search happened in the baseline.
- `score.py` uses argparse, accepts one or more variant names plus `--battery` and `--runs-dir`, and `--help` exits 0. `baseline.jsonl` has the requested `id`, `correct`, `score`, and `notes` fields. Scorer's nosearch handling ignores tool-shaped output denied locally. `run_batch.cjs` skips only complete verified runs; it no longer retries valid runs just because the model emitted unsupported tool-shaped deltas.
- Baseline/replacement loop: original battery had 9 correct nosearch answers (1 multi-hop, 6 technical, 2 product). Replaced those 9 with web-verified questions in the same areas. Four of those first replacements were answered correctly, so those four technical questions were replaced again with separately web-verified questions. Final baseline is 0/40 correct with 8 questions in each of five areas. Earlier run artifacts and scores are preserved as `.replaced*.json` / iteration files; `battery/replacement-history.jsonl` records replaced prompts and sources.
- Smoke scoring: `wide` 2/2 and `deep` 2/2 on `battery/smoke.jsonl`. Wide timings were 186.3s and 51.4s; deep timings 209.7s and 417.8s. Deep plan source was `canned-fallback` for 2/2 runs (100% fallback). Wide/deep made 8 `find_urls` calls total; DuckDuckGo/search endpoint failures were 0, tool HTTP errors were 0. Some page reads returned unusable source content despite successful gateway HTTP responses: 6 wide and 4 deep (PDF, 403, or 429/bot-block cases). Nonesearch model produced 89 unsupported tool-shaped attempts (57 `find_urls`); all were locally blocked, so actual search calls remained zero.
- Recheck commands: `python3 spec/deep-search/harness/score.py nosearch`; `python3 spec/deep-search/harness/score.py wide deep --battery spec/deep-search/battery/smoke.jsonl --runs-dir spec/deep-search/harness/runs`; `python3 spec/deep-search/harness/score.py --help`; `node --check spec/deep-search/harness/drive.cjs`; `node --check spec/deep-search/harness/run_batch.cjs`. Final scores were 0/40, 2/2, 2/2; both Node syntax checks passed. The work-copy gateway was interrupted and port :18841 no longer has a listener. No deployed services were touched and nothing was staged or committed.
