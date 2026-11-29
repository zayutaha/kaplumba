# studio-figures

## Goal
Studio's model can produce ACCURATE technical figures (physics, chemistry, maths, circuits, optics, free-body, geometry, graphs of functions, apparatus, process/flow diagrams, class-12-style derivation figures such as the electric dipole on its axial line) that come out right: correct geometry, vectors pointing the right way, labels attached to the right things, distances/angles marked, readable maths notation, consistent line weights. Class 12 physics is only the example; the design is general. Today the model hand-writes raw SVG (`draw_svg`) and gets positions, arrowheads, label placement and notation wrong, and takes minutes.

## Non-goals / restrictions
- Do not train or fine-tune anything; no domain-specific hard-coding of class 12 content; the engine and its cache behaviour are untouched; the system prompt stays tiny (routing lives in the `rich-answers`/figure skills).
- Nothing the model writes reaches the page as HTML/JS (the same safety rules as the other components); no external network assets; light/dark theme; accessible (alt text, labels); works at 390 px.
- No new hardware, no llama.cpp. Develop on copies; swap into the live page only after the Firefox + real-model tests pass, with a backup.

## Requirements
R1 Research (web + our code): how others make LLMs draw correct technical figures (TikZ/PGF, Asymptote, JSXGraph, GeoGebra commands, schemdraw/circuitikz, Desmos, matplotlib-based, Manim; semantic scene DSLs; render-and-critique loops with a vision model), what works for small models, and why raw SVG fails (coordinate arithmetic, arrowheads, label collisions).
R2 A `figure` component: the model describes the figure SEMANTICALLY in JSON (named points with coordinates in a data coordinate system, shapes, vectors with direction/magnitude, dimension lines, angle arcs, axes, charges, masses, lenses, mirrors, springs, pulleys, inclined planes, resistors/batteries/switches/wires, field lines, rays, curves y=f(x) or sampled points, braces, labels), the renderer computes geometry exactly, places labels without collisions, draws consistent arrowheads and dimension marks, and renders maths labels (subscripts, Greek, vectors, fractions) properly (KaTeX is already shipped in studio-assets/katex, rendered safely).
R3 Validation with field-naming errors (unknown point id, vector without a start, label outside the canvas, overlapping labels beyond what auto-placement can fix) so the model can correct itself; and a text READ-BACK returned to the model ("Drew: charge -q at (-a,0) ... vector E1 at P pointing +x, length 1.2") so it can check its own figure against the request without vision.
R4 Skill(s) with worked examples (a library of ~15 reference figures: dipole axial/equatorial, point charge field lines, ray diagram for lens/mirror, free-body on incline, projectile path, circuit with resistors, RC/LC, p-V cycle, wave, energy-level diagram, molecule skeletal, triangle/circle geometry with angles, vector addition, graph of a function with tangent, pulley/atwood) that the model reads on demand, with the rule "describe the geometry first, then call figure".
R5 Tests: renderer unit tests per primitive; golden geometric checks (e.g. in the dipole figure, E1 and E2 start at P, point along the axis with lengths ordered by distance); Firefox screenshots light/dark/390px of every reference figure, LOOKED at and fixed; a battery of 30 figure prompts on the real model scored automatically (valid call, all required entities present, vector directions right, labels present) and by looking; latency per figure reported.
R6 Speed: a figure should not take minutes; target the figure call itself under ~1500 output tokens for typical figures (the DSL is compact) and total under 60 s at high effort.

## Acceptance
Evidence for each requirement in implementation_notes.md; the dipole-on-axial-line prompt gives a figure that a physics teacher accepts (charges, P, distances r-a and r+a, E+ and E- directions right); screenshots in evidence/; battery table.

## Open questions
(none: the user delegated design: "figure it out")
