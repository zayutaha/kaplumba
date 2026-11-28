# Tasks

- [x] T1 — Research official OpenAI Apps SDK UI and MCP Apps guidance; write a source-linked report and recommendation. Report: `research_report.md`. Commit: `0410a6ca`.
- [x] T2 — Select the local data-to-fixed-renderer design; do not adopt MCP Apps iframe/bridge or add the OpenAI UI package. Close Open questions and commit before implementation. Commit: `0410a6ca`.
- [x] T3a — Add validated `render_widget` schemas, normalization, and “only when useful” guidance in `studio_tools.py`; leave page rendering to T3b. Tested bounds, invalid dates, unknown kinds/fields, non-finite numbers, and script-like data.
- [x] T3b — Render metric, comparison, and timeline payloads inline from safe DOM in `studio.html`; integrate with the existing chart and draw tools. Worker checks covered all visual types, bounds, script-like text, malformed JSON, and fallback; browser check confirmed auto-open, accessible list/card structure, no injected elements, and dark/light rendering.
- [ ] T3c — Fix the existing chart integration: the UI sanitizer rejects the exact standard SVG namespace URI emitted by the chart tool, leaving charts hidden. Permit only that exact namespace value, continue rejecting other URL references, and verify the chart renders in Studio.
- [ ] T4 — Browser acceptance is in progress: real widget tool call, screenshots, follow-up, and service health passed; verify chart and ordinary text-only model behavior after T3c.
