# General academic SVG diagram skill

## Goal

Make the bundled drawing skill help Inkling produce clear, scientifically consistent SVG diagrams across physics, chemistry, biology, mathematics, and engineering. The skill and repository remain general-purpose. Use external physics/chemistry diagram probes during acceptance, but keep their syllabus labels, prompt set, and textbook-specific material outside the repository and runtime.

## Non-goals / restrictions

- Do not claim diagrams are infallible. For ambiguous conventions, missing values, or uncertain chemistry/physics, ask a concise clarification or state that the output is schematic.
- Do not add grade, syllabus, textbook, or board-specific guidance to the runtime skill/system prompt.
- Do not copy textbook figures, pages, or proprietary assets into the app or repository.
- Do not generate arbitrary HTML/CSS/JavaScript, external references, or SVG elements/attributes rejected by the existing sanitizer.
- Do not add dependencies, remote content, or raster-image generation to the SVG tool.
- Keep SVG self-contained, accessible, legible at chat-preview size, and within current safety/size limits.

## Requirements

1. Expand the built-in SVG skill with general rules for scientific correctness: identify entities, signs/charges, labels, units, directions, geometry, and conventions before drawing; preserve stated relationships and avoid invented measurements.
2. Give domain-general guidance for diagrams, plots, circuits, rays/fields, molecules/reactions, apparatus, axes, and process flows. Distinguish schematic drawings from scale drawings and use arrowheads/labels that remain legible.
3. Require an internal consistency pass before `draw_svg`: check counts, connectivity, direction, labels, units, and invariants relevant to the requested concept; if any essential fact remains ambiguous, ask rather than guess.
4. Keep the skill generic. Verify this through content checks that reject syllabus/grade-specific additions and through held-out physics/chemistry prompts whose syllabus labels and prompt set are not stored in the repository.
5. Run actual Studio drawing requests for representative physics and chemistry concepts; inspect the returned SVG visually, confirm sanitizer acceptance, readable labels, correct orientation/connectivity, and screenshot evidence. Record limitations honestly; do not claim universal/perfect correctness from a small test set.
6. With Tools enabled, drawing requests must invoke `draw_svg` and render its sanitized result inline; they must not leave raw SVG markup as ordinary prose. If one generated SVG is rejected, show the validation feedback to the model for one bounded repair attempt, then surface a readable failure if that attempt also fails.

## Acceptance criteria

- The installed read-only SVG skill gives general, actionable scientific-diagram guidance without grade/board/textbook-specific references.
- At least one physics and one chemistry academic diagram are generated in the existing Studio and visually inspected against an authoritative reference; each passes its concept-specific correctness checklist and renders as safe inline SVG.
- A forced invalid-SVG tool result receives at most one repair attempt; a valid first attempt does not retry; a second invalid attempt leaves an actionable visible error. Disabled Tools never execute `draw_svg`.
- An intentionally ambiguous request causes a clarification or a clearly marked schematic, not a fabricated precise diagram.
- The original launcher, model, settings, and inference service remain unchanged.

## Open questions

None. External academic probes are for acceptance only; do not store their grade or syllabus labels, prompt set, or textbook figures in the repository or app.

## T4

An explicit diagram request with tools enabled must surface an inline drawing or a visible failure when the first generation ends without visible content or a tool call. Recovery is bounded to one attempt.
