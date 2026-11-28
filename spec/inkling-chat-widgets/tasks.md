# Tasks

- [x] T1 — Research official OpenAI Apps SDK UI and MCP Apps guidance; write a source-linked report and recommendation. Report: `research_report.md`. Commit: `0410a6ca`.
- [x] T2 — Select the local data-to-fixed-renderer design; do not adopt MCP Apps iframe/bridge or add the OpenAI UI package. Close Open questions and commit before implementation. Commit: `0410a6ca`.
- [x] T3a — Add validated `render_widget` schemas, normalization, and “only when useful” guidance in `studio_tools.py`; leave page rendering to T3b. Tested bounds, invalid dates, unknown kinds/fields, non-finite numbers, and script-like data.
- [ ] T3b — Render metric, comparison, and timeline payloads inline from safe DOM in `studio.html`; integrate with the existing chart and draw tools. Test all visual types, fallback, accessibility, themes, and viewport sizes.
- [ ] T4 — Browser test charts, metrics, comparisons, timelines, simple text-only fallback, screenshots across themes/viewport sizes, and existing chat/service health. Update notes and commit evidence.
