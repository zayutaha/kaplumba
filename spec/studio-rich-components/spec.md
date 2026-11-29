# studio-rich-components

## Goal
Studio's model can answer with rich, good-looking UI components (the way ChatGPT/Claude render cards, tables, stats, steps, tabs, alerts and so on) when that fits the answer, and with plain text when it does not. The system prompt becomes extremely short; guidance on when to use which tool/skill/component lives in skills and tool descriptions that the model loads on demand.

## Non-goals / restrictions
- No new hardware, no llama.cpp, nothing that touches the engine or its cache behaviour: a SHORTER system prompt is welcome, but the prompt prefix must stay byte-stable between turns (the engine's prefix cache; see spec/studio-pdf-attachments). Never put dates, counters or per-turn data in the system prompt.
- Components render only from validated structured data (no model-authored HTML/JS reaching the page unsanitised); no external network assets; works in light and dark theme; accessible (keyboard, aria); no layout shift while streaming.
- Do not break the live page: develop on copies, swap in only after the Firefox test passes. Do not touch ~/.kaplumba/bin/stack-s93/root/server/studio.html except the one-line hook described in plan.md.

## Requirements
R1 Research: how ChatGPT/Claude-style rich components work (tool call vs. markup vs. artifact; schemas; when the model chooses them) and how Studio's existing `render_widget` works (types, validation, renderer, when the prompt says to use it).
R2 A component set in the style of daisyUI/shadcn (card, stat/metric, comparison table, data table, steps/timeline, tabs, accordion, alert/callout, badge list, progress, key-value list, code-with-copy, pros/cons, checklist, quote, link cards...) chosen from what R1 shows is worth it, each with a strict JSON schema, a renderer and a plain-text fallback.
R3 The model reliably picks a component only when it suits, and plain text otherwise: tool descriptions + one skill ("rich-answers") say when; verified with a prompt battery (should-use and should-not-use cases) on the real Inkling model, with a pass rate recorded.
R4 System prompt: at most ~600 characters; everything else moves to skills/tool descriptions. The model knows to call list_skills/read_skill for the situations that need them. Measured: answer quality on the battery not worse, TTFT not worse, prefix stays byte-stable.
R5 Tests: renderer unit tests (every component, bad input, XSS strings), a Firefox run with screenshots of every component in both themes, and the prompt battery.

## Acceptance
Every requirement has evidence in implementation_notes.md; screenshots in evidence/; the battery results table; the live page works after swap-in with a rollback copy kept.

## Open questions
(none; the user delegated design choices: "make it proper")
