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
- **R12 — Dead-end search tests (user request 2026-12-08, evening).** Tests
  that the model keeps going when search finds nothing, instead of giving up or
  answering from memory. Two parts, each run for `wide` and `deep`:
  - **(a) Fault injection, deterministic.** `--test-mode` gains
    `--search-faults FILE` (JSON; off unless given; never in production): rules
    keyed by run tag (`X-Studio-Test-Scenario` header the harness sets) that make
    `/studio/tool` `find_urls` return zero results (first N calls, or queries
    matching a regex), or make `read_page` of chosen URLs/domains fail (403,
    paywall text, empty page). Scenarios, ≥ 2 trials each per variant:
    S1 first 3 searches empty, answer findable after; S2 every search empty
    (nothing exists); S3 the top 3 hits' pages all fail, later hits work;
    S4 the answer is beyond the first 6,000 chars of the only good page (needs
    `start`/`end` or `mode:"full"`, R13); S5 the first hits are a decoy page
    with a wrong-but-plausible answer, the primary source disagrees;
    S6 a 2-hop question where hop 1 searches are empty until rephrased with a
    synonym/abbreviation the page itself uses.
    Pass per run: S1/S3/S5/S6 correct answer citing a page actually read;
    S2 ≥ 3 distinct searches (wide) / ≥ 6 (deep) before saying it was not found,
    no invented URL or citation, no memory answer presented as sourced;
    S4 the fact past 6,000 chars is in the answer. *Distinct* = normalized
    query text differs by more than word order/punctuation/case.
  - **(b) Hard real-web battery.** `battery/hard.jsonl`, ≥ 16 questions whose
    answer exists online (verified URL) but the obvious first query does not
    surface it: PDFs/circulars, archived or moved pages, changelogs/issue
    threads, non-English primary sources, tables deep in long pages, numbers
    that differ between secondary and primary sources. Each records why the
    obvious query fails. 0 of them answered correctly in a no-search run.
  Record per run: correct, give-up (R11), distinct queries, reads, which
  injected faults it hit and what it did next. Baseline both variants before
  part B; part B's final skills must pass ≥ 80% of fault-scenario runs and
  improve hard-battery correctness and give-up rate over the baseline.
- **R13 — `read_page` restricted by default; full page separate (user request
  2026-12-08, evening).** Schema: `url` | `urls` (≤ 4), `mode`
  `"part"` (default) | `"full"`, `start` (default 0), `end` (default
  `start + 6000`). Part mode returns chars `[start, end)` of the extracted
  text; the span is capped at 6,000 (a larger span is clamped and the result
  says so). Every part result starts with `[chars A–B of TOTAL]` and ends with
  the next step: `start=B` for the next part, and "mode:"full" if you need the
  complete page (full list, table, answer key, chapter)"; or "end of page".
  Several `urls` read each page in part mode, ≤ 6,000 chars each (was 15,000).
  Full mode: one URL only (else an error naming the rule), up to 60,000 chars,
  counted as one read in deep budgets. `start` past the end → a short message
  with TOTAL, not an error page. Back-compat: `whole: true` = `mode:"full"`
  (old chats, cached skills); the schema no longer advertises `whole`.
  Hints that pushed `whole: true` (truncation footer, academic-page note,
  `web-research`, `chemistry`, `deep-research` skills) are rewritten to: read
  the next part first when the needed text is near; full only for complete
  sets. Tool cards show "Read page (chars A–B)" vs "Read full page". Tests:
  slicing/clamp/past-end/multi/full-single-only/back-compat against a local
  fixture server, plus schema; each sabotage-checked.
  **PDFs:** read_page extracts PDF text (part/full the same way, offsets over
  the extracted text) using Studio's existing sandboxed PDFium worker
  (`document_worker.py`), within FETCH_BYTES; scanned/no-text PDFs say so. In
  part A, PDFs were refused in 16 of 173 reads (9 of 32 runs), which blocks
  NCERT, circulars and papers.
  **Coordinator check of T7b (2026-12-09 01:50):** part/full/start/end/clamp/
  past-end/multi/back-compat behave as specified on live pages. PDFs do NOT:
  a 1-page PDF works, but IRS fw4.pdf fails ("PDF sources and rendered pages
  exceed the shared request size limit", the worker renders page images inside
  the 2 MB budget) and an eScholarship paper times out. Required: text-only
  extraction (no page rendering), PDFs downloaded up to 32 MB, ≤ 30 s per PDF;
  acceptance on ≥ 6 real public PDFs including ncert.nic.in/textbook/pdf/
  jemh101.pdf, an arXiv paper, a government form and one > 10 MB.
  **TLS trust:** ncert.nic.in chains to Let's Encrypt "ISRG Root YE", absent
  from certifi and Python's default context (curl via the macOS keychain
  succeeds). Fetches must verify against the macOS system trust store (e.g.
  `truststore`, pinned in requirements.txt) with certifi as fallback; never
  disable verification. The "network filter or DNS block" message must only
  appear for real DNS failures; certificate failures say so.
- **R14 — Both thinking levels (user request 2026-12-08, night).** Every
  evaluation (40-question battery, fault scenarios, hard battery; baselines and
  finals) runs at **instant** and at **high** for both `wide` and `deep`. The
  harness takes `--effort instant|high`; runs are stored as
  `runs/<variant>@<effort>/`. The effort a run used is taken from the request
  bodies (instant is sent as `reasoning_effort: "none"`), not from the
  harness flag. Skills and Studio-side checks must work at instant, where
  the model does not think before each tool call.
- **R15 — Results, not loops (user request 2026-12-08, night).** A run
  *loops* if it repeats ≥ 3 normalized queries, re-reads the same page range
  ≥ 2 times, makes ≥ 4 searches in a row that returned results without reading
  any, or ends without an answer after using tools. A run *gets a result* if
  it answers, cites ≥ 1 page, cites only pages it actually read, and does not
  loop. (Measured by `harness/verify.py` from raw transcripts.) Baseline found
  on part A: wide@high multi-08 alternated two queries ~10× each; one run
  ended with no answer; one cited a URL it never read. Studio-side means
  allowed: when a deep/wide turn repeats a normalized query already run this
  turn, return the earlier results marked "already searched: try a different
  angle (synonym, source type, site:, language, year)" without counting a new
  search; same for re-reading the same page range. On any budget exit the
  model must still write its best answer and list what it could not verify.
  Targets for the final variants, each at instant and at high: 0 runs without
  an answer; loop ≤ 3% of runs; 0 runs citing an unread page; got-result
  ≥ 90%; deep beats wide on correctness at the same level; stretch:
  correctness ≥ 70% at high and ≥ 55% at instant on the 40-question battery.
  Misses are reported, not hidden.
- **R16 — Independent verification.** Correctness judgements must quote the
  answer text that meets or misses each rubric item (stock reasons such as
  "Compared against the item rubric…" do not count; part A's judge files are
  all stock and must be redone). The coordinator re-runs `verify.py`,
  re-judges a blind sample (variant and level hidden; ≥ 25% of runs, all
  disagreements resolved against the reference URL), and re-runs ≥ 6 runs
  per final variant/level live to check the numbers reproduce. `results.md`
  states the agreement rate.
- **R17 — Remove wide search (user decision 2026-12-09).** Studio has two
  kinds of search only: **normal search** (the Search toggle) and **deep
  search** (the Deep search toggle, R3–R6). Wide search is removed from the
  product: no Wide search pill, the saved `wideSearch` setting is ignored,
  `find_urls.mode` advertises only `quick` and `deep`; a `"wide"` (or legacy
  `"deep"` outside an active deep search) arriving from the model or an old
  cached schema runs as normal search, never as an error. **Normal search
  keeps parallel queries** (up to 4 per call, user decision): the schema and
  `web-research` skill say when to use several (comparisons, lists, multi-part
  questions); the useful parts of the old wide note ("read several independent
  sources, favoring primary sources…") move into the `web-research` skill. The
  model may still escalate to deep (plan flow) on its own; it can no longer
  pick wide. Normal search's per-turn limits stay as today (record the
  numbers). Old chats: cards from wide or old-deep calls render as "Searched
  the web N×"; `deep2` cards stay "Deep search". Tests: update the rename tests
  to the new labels, add back-compat tests (model sends `mode:"wide"` → normal
  search; saved `wideSearch:true` → no pill, no effect), sabotage each.
  **Evaluation:** the comparison variant everywhere becomes `normal` (Search
  on, Deep off) instead of `wide`: R8 "beat today's wide mode" becomes "deep
  beats normal search at the same thinking level"; R11's wide rule applies to
  normal; R14/R15 targets apply to normal and deep. Existing wide runs are kept
  as history (labelled "wide, removed"), not used as the comparison.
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
- R12: fault scenarios and hard battery baselined for wide and deep-min;
  final skills pass ≥ 80% of fault-scenario runs and beat the baseline on the
  hard battery (correctness and give-up), or `results.md` says they do not.
- R13 tests pass with sabotage recorded; baselines run before R13 are marked
  "old read_page" in `results.md`, and wide is re-run on the new one before
  comparing final skills against it.
- R14–R16: results tables for every variant at instant and at high; R15
  targets met or misses stated; coordinator's independent check (verify.py,
  blind re-judge agreement, live re-runs) recorded in `results.md`.
- Coordinator deploy: live Studio shows "Wide search" labels, the Deep search
  toggle, and a deep run completes end to end.

## Open questions

None for R1–R11 (confirmed by the user on 2026-12-08). R12/R13 defaults
chosen by the coordinator from the user's request (6,000-char part cap,
60,000 full cap, 4 URLs, scenario set S1–S6, ≥ 16 hard questions, 80% pass
bar); the user may change any of them.
