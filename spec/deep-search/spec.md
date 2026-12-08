# Studio: rename deep search to wide search; new deep search (iterative, tuned on the real model)

## Goal

Studio's current "deep search" is breadth: one `find_urls` call with 3–4
parallel queries (DuckDuckGo + Wikipedia), an optional scope question, and a
cap of 12 searches + 12 page reads per turn. Rename it to **wide search**
everywhere. Add a new **deep search**: an iterative research mode with a skill
that teaches the local model (Inkling 2 Mini via Splash) to plan, search, read
primary sources, follow leads, cross-check, and close gaps before answering.
The skill must be **derived empirically**: grounded in web research on how
deep-research systems work, then iterated against a measured test battery on
the real model. Not a skill written from intuition.

## Context (2026-12-08)

- Deployed Studio source (edit copies only, see Restrictions):
  `~/.kaplumba/bin/stack-s93/root/server/` (`studio.html`,
  `studio_gateway.py`, `studio_tools.py`, `skills/`, `studio-assets/models.json`),
  mirrored to `~/.kaplumba/studio-runtime/server/`. Snapshot copies at commit
  time are in `spec/deep-search/work/server/`, and **those copies are what you edit**.
- Current deep logic in `studio.html`: `find_urls` schema `mode: quick|deep`
  plus `clarification`; `searchDecision()`, `deepFindUrls()`,
  `wikipediaSearch()`; `busy.deep`; `researchCalls` caps 12/12; `MAX_ROUNDS = 14`;
  `toolOff()` blocks the `tools` group in deep; UI labels "Deep search N×",
  "Deep searching"; prompt text (`STUDIO_TOOLS_SEARCH`, turn notes,
  `STUDIO_TOOL_BLOCKED.research`); `_studioDeepSearch` message field; skill
  `skills/web-research/SKILL.md`. Skills are Markdown files under `skills/<id>/SKILL.md`,
  listed and read through `studio_tools.skills_list/skill_read` (`read_skill` tool).
- Live engine: Splash backend `http://127.0.0.1:9321`, gateway
  `http://127.0.0.1:18821` (Inkling 2 Mini, 131k context,
  `--max-concurrent-requests 2`). A local model reads ~1 page per 10–30 s.
- `spec/multi-tab-kv`: the gateway purges engine KV across tabs; a page whose
  lease route is missing falls back to `POST /v1/cache/purge`. **A test
  gateway or test page must never purge the live engine's KV** (see R9).

## User decisions (2026-12-08)

1. Rename everything: UI labels, the tool's mode value (`"wide"`), skill text,
   prompts, code identifiers. Old saved chats whose tool calls say
   `mode: "deep"` (or have `_studioDeepSearch`) are read as **wide** and display
   correctly.
2. Deep search = a real mode **and** a skill, with its own, much higher limits.
3. Start: a **"Deep search" toggle** next to Search forces it; without the
   toggle the model may choose deep when the question clearly needs it.
4. Budget: up to **~10 minutes** wall clock per deep search turn, with live
   progress; "Answer now" still works.
5. **Always confirm a plan:** a deep search first shows its research plan and
   waits; the user replies "ok" (or presses a Start button) to run it, or
   replies with changes, which revise the plan.
6. Answer format: **direct answer first, then key findings with a citation on
   each claim, then what could not be verified**; length fits the question.
7. Test areas: school/exam (NCERT, JEE, PYQs); multi-hop facts; recent/niche
   topics; technical/docs; product comparisons/buying guides.
8. Tuning may run **now, in the background**, on the live engine; the user's
   own Studio messages queue behind test runs.
9. Implementation and tuning by the Codex CLI worker (gpt-6-luna) under this
   spec; the coordinator verifies, deploys, and commits.

## Non-goals / restrictions

- Do not edit the deployed tree (`~/.kaplumba/bin/stack-s93/…`,
  `~/.kaplumba/studio-runtime/…`); edit `spec/deep-search/work/` only.
  The coordinator deploys.
- Never start, stop, or restart the Splash backend, engine, or Studio model
  manager; never load a model; never call `/v1/cache/purge` or
  `/v1/memory/release` on the live backend.
- No engine, backend (`server.py`/`backend.py`), or protocol changes.
- Wide search behaviour stays as today apart from names (same 12/12 caps,
  same fan-out, same scope question).
- No new external services or API keys: search stays DuckDuckGo
  (`find_urls`), Wikipedia API, and `read_page` (with its Archive fallback).
- No change to sampling, KV, or model files.
- Do not commit or stage (coordinator does).

## Requirements

- **R1 — Research.** Before writing the skill, research deep-research methods
  on the web (e.g. published agent designs and papers on iterative
  search/read/reflect loops, query decomposition, source triangulation,
  stopping criteria, small-model tool use). Write `research.md`: sources
  (URLs), the techniques found, and which ones are plausible for a small local
  model with `find_urls` + `read_page` and a ~10-minute budget.
- **R2 — Rename to wide.** Every user-visible and model-visible "deep" for the
  current mode becomes "wide" (`mode: "wide"`, "Wide search N×", "Wide
  searching", prompts, `web-research` skill text, identifiers such as
  `busy.deep` → `busy.wide`, `deepFindUrls` → `wideFindUrls`). Back-compat: a
  stored or model-emitted `mode: "deep"` call made **without** an active deep
  search is treated as wide; `_studioDeepSearch` in saved messages is read as
  wide.
- **R3 — Deep mode.** A new `find_urls` mode `"deep"` (and state
  `busy.deep`, distinct from wide) with budgets: ≤ 40 `find_urls`, ≤ 60
  `read_page`, ≤ 10 min wall clock from the plan's approval, and a round limit
  high enough for those budgets. When a budget runs out, the model is told
  to answer now with what it has (same mechanism as today's
  `researchDone`). The `tools` group (python/terminal) stays blocked in deep,
  as in wide. Answer now ends a deep search early with an answer.
- **R4 — Plan confirmation.** Entering deep search produces a research plan
  (sub-questions, intended sources, what "done" means) shown in the chat; the
  turn ends there. The user's next message "ok"/"go"/"start" (case-insensitive,
  or a Start button on the plan) runs the plan; any other reply is treated as
  plan feedback and produces a revised plan. The approved plan is carried into
  the research turn's context.
- **R5 — Toggle and auto-choice.** A "Deep search" toggle (persisted in
  settings like Search) forces deep mode for the next message. Without it, the
  model may request deep by calling `find_urls` with `mode: "deep"`; Studio
  then enters the same plan-confirmation flow.
- **R6 — Skill.** `skills/deep-research/SKILL.md` (new id; the existing
  `web-research` stays for quick/wide). It is injected/loaded for every deep
  turn (plan and research), and its content is the tuned result of R7–R8.
  ≤ 64 KiB (skills limit); keep it short enough not to hurt the 131k context
  or TTFT noticeably (target ≤ ~1,500 tokens; report the measured size).
- **R7 — Test battery.** `battery/` with ≥ 40 questions, ≥ 7 per area (areas in
  decision 7), each with a checkable reference answer (exact facts, numbers,
  lists, or rubric points) and a note on how it was verified (URL). Include
  questions that need multi-hop reading, ones where the first results are
  misleading, and ones requiring the full set of items (e.g. all PYQs of a
  chapter). Avoid questions the model answers correctly without searching
  (run a no-search baseline and replace those).
- **R8 — Empirical tuning.** A harness that drives the **real Studio page**
  (headless browser through a test gateway, R9) so prompts, tools, budgets
  and the plan flow are exactly what users get, auto-approving the plan.
  Record per run: correctness score (automatic where possible; rubric
  otherwise, judged by the worker with the transcript), citations present and
  relevant, number of searches/reads, wall time, budget exits, failure
  patterns (from transcripts). Compare: (a) today's wide mode, (b) deep with
  a minimal skill, (c) ≥ 3 successive skill drafts, each motivated by failures
  observed in the previous one. Report means and per-area results in
  `results.md`. The final skill must beat (a) on correctness on the battery
  overall; if it does not, say so and do not ship it as better.
- **R11 — Persistence (user request 2026-12-08).** The model must not give up
  early: it keeps searching and reading until every plan sub-question (deep) or
  every requested item (wide) is backed by a source it read, or the budget runs
  out. Measured per run: *early give-up* = the model answered while (a) budget
  remained (≥ 25% of searches or reads left, deep; any left, wide) and (b) the
  answer is scored incorrect or incomplete, or says it could not find something
  without having tried ≥ 3 distinct queries for it. Required: the final deep skill
  lowers the early give-up rate vs deep-min and wide, and the wide
  `web-research` skill is tuned the same way. Allowed means besides skill text:
  a Studio-side check before accepting a final answer in deep (e.g. if plan
  sub-questions lack a read source and budget remains, one "continue
  researching: <missing items>" round, at most twice per turn). Budgets still
  cap everything; no unbounded loops.
- **R9 — Safe test gateway.** `studio_gateway.py` gains `--test-mode`: KV
  lease routes return 404 and `POST /v1/cache/purge` returns 403 without
  reaching the backend (so a test page's fallback purge is refused too). All
  harness runs use a test gateway on a spare port (e.g. 18841) running the
  work copy against the live backend `http://127.0.0.1:9321`. At most 2
  concurrent harness conversations.
- **R10 — Tests.** JS/HTML: syntax check of inline scripts; unit-style tests
  (node, extracting functions where practical, or a headless page test)
  covering: rename back-compat (`mode: "deep"` without an active deep search
  → wide), deep budgets/exit, plan confirmation flow (ok → research; other
  text → revised plan; toggle off/on), answer-now in deep. Gateway: test for
  `--test-mode`. Each test sabotage-checked (break the behaviour, see it fail,
  restore), and the failure messages recorded in `implementation_notes.md`.

## Acceptance criteria

- `research.md`, `battery/`, harness, `results.md` exist; `results.md` shows
  the baseline (wide), minimal-skill deep, ≥ 3 skill iterations, and the final
  skill's scores per area with run counts, plus the transcript-derived failure
  patterns that motivated each change.
- Final deep skill beats wide on overall correctness on the battery (or the
  report says it does not).
- All R10 tests pass; sabotage results recorded.
- In the headless page against the test gateway: the toggle forces the plan
  flow; "ok" runs research within budgets; old chats with `mode: "deep"` calls
  render as "Wide search".
- Coordinator deploy: live Studio shows "Wide search" labels, the Deep search
  toggle, and a deep run completes end to end.

## Open questions

None. Decisions confirmed by the user on 2026-12-08.
