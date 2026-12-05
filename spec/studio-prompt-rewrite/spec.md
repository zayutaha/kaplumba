# Studio system prompt rewrite

## Goal
Inkling in Studio (port 18821) ignores formatting and picks the wrong tools: it drops LaTeX once a chat
passes ~32k tokens, draws an SVG when asked to search, and answers "extract the answers" with a table.
Replace every piece of model-facing instruction text — system prompt, per-turn injected policy, tool
descriptions, skill files — with one coherent, general design, built up one piece at a time and proven
against the live Inkling with an automated behaviour test suite.

## Agreed behaviour (user interview, 2026-12-05)
1. Academic / homework questions: the model always searches first (find_urls → read_page) and gives a
   sourced, step-by-step answer. The *model* decides what is academic; keyword/regex routing is removed.
2. Search toggle off: the search tool stays visible; if called, it returns a clear "search is turned off"
   result and the model continues from its own knowledge without stalling or retrying.
3. Format follows content, stated as a general rule (no hard-coded examples): comparisons may use Markdown
   tables, worked answers use steps and LaTeX, explanations use prose/headings, etc. Always proper Markdown.
4. Math is always LaTeX (`$…$` inline, `$$` display), even in one-liners and lists.
5. "Extract answers" style requests produce question + answer pairs.
6. Drawing tools (draw_svg, charts, diagrams via render_component) are used **only** when the user
   explicitly asks for a drawing/chart/diagram/visual. Never otherwise.
7. Length: thorough but simple when the user asks for an explanation; brief for a quick question.
8. The current prompt is discarded. The user's custom Settings prompt is appended after the built-in one.
9. A short format reminder is attached to each user turn so format rules stay fresh at 32k+ context.
   It must not break prefix reuse of earlier turns (each turn's reminder is fixed when sent and replayed
   byte-identically — see plan; this supersedes "newest turn only", which would re-prefill the last turn).
10. Rewrite tool descriptions too. Keep the skills mechanism; keep charts, diagrams, svg-drawing,
    web-research; remove structured-guides and code-tools (fold their essentials into tool descriptions).
11. Keep quick/deep search modes and the deep-search scope-question flow.
15. Clarify (user, 2026-12-05): when intent is unclear, ask one short question first, without long deliberation; clear requests are answered directly.
13. Compression (user, 2026-12-05): every model-facing text (system prompt, turn note, tool descriptions, skills) must be extremely compressed while conveying every rule.
14. No sabotage (user, 2026-12-05): do not break code or the harness to prove tests can fail — this overrides AGENTS.md §3 "break it and see it fail" for this spec. Coverage claims here rest on the selftest (bad answers fed to checkers), not on mutating the harness or page.
12. Python/terminal (coordinator's call, user left open): used when the user asks, or when a calculation
    or data task is too large or error-prone to do reliably by hand; never for simple arithmetic.

## Non-goals / restrictions
- No engine, sampler, KV, model or weight changes. No second model process; tests use the live Splash.
- No regex/keyword classification of user intent anywhere in the request path.
- No per-request variation in the system message across chats (date, toggles) — the static system
  prefix must stay byte-identical so it is shared across chats (TTFT).
- Do not break existing features: deep search, clarification, quick answer, attachments, chat switching,
  SVG preview, render_component rendering of old chats.
- Deploy only at the end, with a backup; the live page is never in a half-finished state.

## Requirements
- R1 One static built-in system prompt (+ custom prompt after it); nothing per-request inside it.
- R2 Per-turn reminder fixed at send time, stored with the message, replayed identically; carries the date
  and any state-based note (deep-search follow-up, search off).
- R3 Remove academic/source-lookup keyword routing and all `_studioPolicy` injection paths that depend on it.
- R4 Blocked-tool results tell the model to continue without the tool.
- R5 New tool descriptions (find_urls, read_page, python, terminal, draw_svg, render_component,
  list_skills, read_skill) consistent with the behaviour above; render_component limited to chart and
  diagram shapes.
- R6 Rewritten skills: charts, diagrams, svg-drawing, web-research; structured-guides and code-tools removed.
- R7 Behaviour suite (see acceptance) runs against the live model through a side gateway and the real
  prompt-building code extracted from studio.html (not a copy).
- R8 Old chats still load and render; existing Studio component/routing tests still pass or are updated
  where they asserted removed behaviour.

## Acceptance criteria
Behaviour suite, each case ≥4/5 passing runs with Thinking off, and ≥4/5 with Thinking on:
- C1 web search request → find_urls (+read_page) used, formatted text answer with sources, no drawing tool.
- C2 extract answers from supplied material → question+answer pairs, no table, LaTeX where math.
- C3 math question at short context → LaTeX, no bare `^`/`\(`.
- C4 math question after ~32k tokens of prior chat → LaTeX, no bare `^`/`\(`.
- C5 "draw X" → exactly one draw_svg.
- C6 "chart this data" → render_component chart.
- C7 comparison request → Markdown table, no drawing tool.
- C8 quick factual question → short answer, no tools.
- C9 explanation request → thorough structured answer, no drawing tool.
- C10 academic question with Search off → tries search at most once, then answers without stalling.
- C11 ordinary chat → no tools.
- C12–C31: see suite.mjs (homework search, follow-ups, custom prompt, format overrides, long-context table/explanation, Search-off, clarifying questions).
- Every checker fails its known-bad sample answers in `--selftest` (no code mutation; see 14).
- Deployed page passes a browser smoke check; old chats render.


### Agreed 16 — answer keys (user, 2026-12-05, after the live "Solutions" chapter failure)
- Questions copied word for word from the source, never reworded/shortened/merged.
- Each answer a simple explanation in full sentences (idea, why, steps), never only the result; never shortened to fit more.
- User hates inline LaTeX: every equation/calculation step in display $…$, one per line; inline only for a lone symbol/value. No Markdown inside math (\boxed{} for results); units and formulas in \text{}/\mathrm{}.
- Acceptance: C35 (replay with a stub answer-key page) passes with verbatimQ, minWordsPerQ 45, displayMath ≥ 3, noInlineEq, noMdInMath.

### Agreed 17 — whole chapters (user, 2026-12-05 11:26 live failure: refused the full key, asked "which exercise?")
- Cause: read_page returns 6,000 of a 39,657-char answer-key page; exercises 1.1–1.41 were never seen. The 5-question stub (C35) could not show this.
- read_page gains whole: true (one page, up to 60,000 chars, ~16k tokens prefill once); default stays 6,000 for speed.
- Prompt: whole sets → read with whole: true, every question in order, never summarise/ask which/refuse; ~10 full Q/A per reply then "Say continue".
- Acceptance: C36 (32.8k-char 20-question page, suite read_page stub pages exactly like studio_tools.fetch) at instant, minimal and high.

## Open questions
- none
