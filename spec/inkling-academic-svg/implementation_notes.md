# Implementation notes

- 2026-11-28: User asked for accurate academic SVG diagrams across subjects and clarified that Class XII diagrams should be external test prompts only. Keep the installed skill generic and do not ship syllabus-specific prompt text or textbook figures.
- Existing Studio reads a bundled, read-only `svg-drawing` skill, supports `draw_svg`, validates SVG server-side, and shows the image inline. The active model is `local/inkling-2-mini`; use only the existing service on ports 9321/18821 for coordinator acceptance.
