# Plan

## Architecture and data flow

Studio already advertises `draw_svg`, injects a bundled read-only drawing skill, sanitizes generated SVG, and displays it inline. Improve only the bundled skill's generic instructions first. Validate with external academic prompts through the existing Studio and inspect safe rendered output. If evidence reveals a sanitizer limitation, add a separately scoped task before changing sanitizer behavior.

```text
user's diagram request -> generic SVG skill -> model draws SVG -> existing sanitizer -> inline Studio image
```

## File touchpoints

- `~/.kaplumba/bin/stack-s93/root/server/skills/svg-drawing/SKILL.md`: current general artwork guidance; add academic consistency checks without syllabus-specific material.
- `~/.kaplumba/bin/stack-s93/root/server/studio_tools.py`: existing SVG validation and read-skill tool; inspect only, change only if a focused follow-up spec is needed.
- `~/.kaplumba/bin/stack-s93/root/server/studio.html`: existing drawing animation/display; browser acceptance only unless a separately scoped UI bug is found.
- `spec/inkling-academic-svg/evidence/`: screenshots and concise correctness review; do not store textbook figure assets.

## Sequencing

1. T1: Luna worker expands only `SKILL.md`; run generic-content checks and syntax/sanitizer tests, no model requests.
2. Coordinator reviews/deploys the skill file into the current installation.
3. T3a updates the draw tool's contract to match the sanitizer and explicitly tell the model to call the tool instead of printing SVG markup.
4. T3b lets one failed drawing call receive one model repair round; valid drawings complete immediately, and disabled tools remain denied.
5. T2: Coordinator sends representative academic prompts through the one existing Studio/model and checks outputs against authoritative sources. Capture screenshots; do not run a second model.

## Risks and fallbacks

- A language model can still get domain facts wrong. Make correctness checks explicit and ask for clarification when sign, orientation, or structure is uncertain; acceptance is limited to the tested examples.
- The SVG sanitizer supports a bounded element set. Use paths, lines, polygons, circles, text, and simple shapes; do not add executable or remote SVG features.
- Font glyphs and dense labels may render differently. Use short labels, clear spacing, and inspect the actual browser screenshot.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1–3 Generic correctness guidance | T1 |
| 4 No syllabus-specific runtime content | T1, T2 |
| 5 Model/browser correctness probes | T2 |
| 6 Tool invocation, sanitized rendering, and bounded repair | T3a, T3b, T2 |

## T4

Inspect the gateway stream finalization and route explicit drawing intent through the existing draw tool. Gate recovery on finish, empty visible output, and enabled tools. Reuse existing request settings and keep hidden control data out of displayed history. T4 satisfies the SVG reliability requirement.

T4 revision must stream normal responses incrementally and preserve cancellation. A forced tool choice alone already failed the recorded probe. Verify the retry uses the existing effective Thinking-off control, scoped only to that retry. Mock delayed chunks to prove that normal drawing output arrives before backend completion.
