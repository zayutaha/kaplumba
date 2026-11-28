# Implementation notes

- 2026-11-28: User requested research and implementation of ChatGPT-like tool-invoked UI components for the existing Studio, with model guidance to use them only when helpful. Spec committed before worker deployment.
- Research is pending. Do not implement until T2 closes the protocol-versus-local-renderer question.
- One live model service is running at port 9321 behind the Studio gateway on port 18821. Keep model requests serialized with the other active Studio task.
- 2026-11-28: T1 research is complete in `research_report.md`; official OpenAI + MCP Apps documentation supports a fixed local JSON-to-DOM renderer for this harness. T2 decision: do not add MCP Apps iframe/bridge or `@openai/apps-sdk-ui`; use `render_widget` for metric, comparison, timeline, and existing `draw_chart` for charts. T3 may begin only after this decision is committed.
- 2026-11-28 T3a: `render_widget` validates an allowlist of metric/comparison/timeline data, finite numeric values, bounded text/arrays, unknown fields and ISO calendar dates; sequence labels such as `phase one` remain accepted. Script-like labels remain strings. Local checks: 10/10 cases passed; `py_compile` passed. Worker file: `/tmp/kaplumba-widget-server/external/server/studio_tools.py`.
- T3a worker commit is tracked by the coordinator’s spec-status commit; deployed code is in `~/.kaplumba/bin/stack-s93/root/server/studio_tools.py` because this Studio bundle is installed outside the repository.
