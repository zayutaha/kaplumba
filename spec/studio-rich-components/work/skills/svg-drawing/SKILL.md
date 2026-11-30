# SVG drawing

Use draw_svg for an illustration or spatial figure the user asks for. Send one complete SVG in the svg argument and keep explanations and equations in the Markdown answer.

## Plan
- List the parts, counts, connections, directions, signs and given values before drawing. Do not invent measurements; label a sketch "schematic" when scale is unknown.
- For circuits, rays, forces, apparatus and geometry, decide the direction of travel or influence first. Draw arrowheads as small polygons.

## Compose
- Set a viewBox such as 0 0 640 420 and keep everything inside it with about 8% margin. Build back to front: large shapes, then details.
- The canvas is transparent on a dark chat surface. Use bright colors (teal, cyan, warm yellow, coral, lavender, off-white) and avoid black or very dark main fills. Keep text short, large and inside the viewBox.

## Check before sending
Parts and counts present; labels and units correct; connected parts actually touch; arrows point the right way; axes and values match the question.

## Format
Use only svg, g, path, rect, circle, ellipse, line, polyline, polygon, text and tspan, with simple geometry, transforms, solid fills and strokes. XML-escape text. Keep the SVG below 50 KB; no scripts, styles, images, gradients or external resources. Call draw_svg once, then add at most one short sentence.
