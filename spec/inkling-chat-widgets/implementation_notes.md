# Implementation notes

- 2026-11-28: User requested research and implementation of ChatGPT-like tool-invoked UI components for the existing Studio, with model guidance to use them only when helpful. Spec committed before worker deployment.
- Research is pending. Do not implement until T2 closes the protocol-versus-local-renderer question.
- One live model service is running at port 9321 behind the Studio gateway on port 18821. Keep model requests serialized with the other active Studio task.
- 2026-11-28: T1 research is complete in `research_report.md`; official OpenAI + MCP Apps documentation supports a fixed local JSON-to-DOM renderer for this harness. T2 decision: do not add MCP Apps iframe/bridge or `@openai/apps-sdk-ui`; use `render_widget` for metric, comparison, timeline, and existing `draw_chart` for charts. T3 may begin only after this decision is committed.
