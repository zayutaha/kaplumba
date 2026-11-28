Read `WORKER-RULES.md`, `spec/inkling-chat-widgets/spec.md`, `plan.md`, and `research_report.md`. Complete T3a only. Start from the integrated T2 `studio_tools.py` copy supplied in this worktree. Edit only `external/server/studio_tools.py`. Do not edit the UI, gateway, original launcher, or any other files. Do not stage or commit.

Add a model-callable `render_widget` tool with a closed component allowlist of `metric`, `comparison`, and `timeline`; keep `draw_chart` for charts. Use bounded structured data and strict server validation. Suggested shapes:

- metric: title + one label/value and optional short detail;
- comparison: title + 2–4 labeled values with optional short descriptions;
- timeline: title + 1–12 events, each with date/sequence label, title, optional short detail.

Reject unknown kinds/fields, non-finite numbers, invalid dates/text lengths, empty or oversized arrays. Strings such as `<script>` are valid text data; preserve them as text and never treat them as markup. Return a normalized compact JSON object in the regular tool output. Update model guidance: use widgets only when comparing structured options/results, showing a sequence, or highlighting a meaningful metric; use plain text for simple facts and short explanations. Keep text fallback.

Write and run focused tests for valid cases, all bounds, unknown fields/kinds, malformed values, and XSS-like strings. Python syntax and `git diff --check` must pass. Do not start or load a model. Finish with a short report and status; do not commit.
