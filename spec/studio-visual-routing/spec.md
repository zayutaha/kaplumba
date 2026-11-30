# Studio visual routing (Inkling 2 Mini)

## Goal

Make Splash Studio (Inkling 2 Mini) add a visual component exactly when it is clearly better than text, without being asked, and stop it from squeezing long content into component boxes. The fix is prompt and skill text only: the display guidance in `studio_tools.py`, the render_component description, and the built-in skills under `spec/studio-rich-components/work/skills/`.

## Diagnosis (2026-11-30)

- The display guidance had one vague positive ("Add a visual when it helps") against five restrictions ("only when", "Keep … in Markdown", "Explain longer guides fully in Markdown"). The page adds "Default to Markdown". A small model defaults to text, so charts appear only when asked.
- Guide components have hard caps (steps text 200, cards text 160 characters). The guidance never said a component accompanies the text instead of replacing it, so once the model picked a guide for long content it truncated the content to fit.
- Commit `bd718d44` ("shorten all six built-in skills") removed field limits, examples, the SVG contrast advice and the drawing consistency check, so the mandatory read_skill hop now teaches little.
- Minor contradictions: "charts for … exact-value tables"; the math rule appears three times.

## Agreed behaviour (user interview, 2026-11-30)

| Answer content | Display |
|---|---|
| A real data set (series or several values over time or categories) | chart, unasked |
| Options compared on several attributes | table or cards, unasked |
| A process with branches, or a system's parts | flowchart or other diagram, unasked |
| A short practical checklist | steps, unasked |
| A long guide | full Markdown; an optional short summary component is allowed |
| Worked solution | Markdown only; no drawing unless asked |
| A formula or a few numbers in passing | no chart unless asked |
| Concept explanation (e.g. how a rainbow forms) | Markdown; draw only when asked |
| Anything else | Markdown |

- A component accompanies the explanation and never replaces it. Content is never shortened to fit a component.
- No cap on visuals per answer; each must have one purpose.
- Keep the read_skill-then-render_component flow.
- Scope: Inkling 2 Mini only.

## Non-goals / restrictions

- Do not change harness logic: the tool loop, gateway, `studio.html` page logic, `battery.py`, `check_skill_routing.py`, the component schemas or the validators. New cases and a new checker are additions only.
- Do not edit `studio.html` (it carries the user's uncommitted work).
- No new component types, no schema limit changes, no model or engine changes.
- No hardware changes (AGENTS.md §8).
- Explicit format requests (plain Markdown table, "no chart") are still honoured.

## Requirements

1. R1: The display guidance states concrete triggers for chart, table/cards, diagram and steps, and the matching "do not" cases (worked solutions, formulas, passing numbers, concept explanations), all in positive, example-led wording.
2. R2: The guidance and the structured-guides skill state that a component accompanies the full Markdown explanation and content must never be cut to fit.
3. R3: The skills regain field limits, routing examples and SVG quality guidance, and stay consistent with the guidance.
4. R4: The existing routing cases (`spec/studio-rich-routing/cases.json`) still pass `check_skill_routing.py` at least as well as the baseline.
5. R5: New cases cover unasked data charts, comparisons, processes, checklists, long guides, worked solutions, formulas, passing numbers and concept explanations. A new checker scores them, and a deliberate-sabotage test shows the checker fails on wrong receipts.
6. R6: An interleaved A/B (live prompt vs candidate) at low and high effort shows the candidate improves on the new cases without regressing the old ones.
7. R7: Deploy with a backup, verify the live gateway serves the new guidance and skills, and keep offline tests green.

## Acceptance criteria

- Offline: `tests/test_components.py`, `test_battery_scorer.py` and the new checker's self-test pass; the sabotage test fails as expected.
- Model: candidate ≥ baseline on old routing cases; candidate pass rate on new cases clearly above baseline; zero truncated long guides.
- Live gateway `GET /studio/tools` returns the new guidance.

## Open questions

None.
