# SVG drawing
Only when the user asks for a drawing/picture/sketch. One draw_svg call with one complete SVG, then ≤1 sentence; explanations and equations in Markdown.
- Plan: parts, counts, connections, directions, signs, given values. No invented measurements; unknown scale → label "schematic". Circuits/rays/forces/geometry: fix directions first; arrowheads = small polygons.
- Compose: viewBox like 0 0 640 420, ~8% margin, back to front. Transparent canvas on dark UI: bright colours (teal, cyan, yellow, coral, lavender, off-white), no dark main fills; background only if asked. Short text, font-size ≥16, inside the viewBox.
- Check: parts present, labels/units right, joined parts touch, arrows correct, values match.
- Only svg, g, path, rect, circle, ellipse, line, polyline, polygon, text, tspan; solid fills/strokes; XML-escape text; <50 KB; no scripts, styles, images, gradients, external refs.
