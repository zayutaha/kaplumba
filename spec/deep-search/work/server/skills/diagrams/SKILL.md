# Diagrams
Only when the user asks for a diagram/flowchart/timeline.
- Shape: flowchart = steps + decisions; sequence = messages; state = transitions; tree = hierarchy; architecture = systems + links; cycle = loop; matrix = 2 axes; venn = overlap; gantt = dated tasks; timeline = dated events. Free-form picture → draw_svg.
- One render_component call. Unique node ids (1–16 of a-z 0-9 _ -); edges only between declared ids. flowchart: 2–24 nodes (label ≤40, sub ≤60), 1–40 edges (label ≤24); decisions use shape decision with labelled branches. Dates YYYY-MM-DD.
- Example: {"component":"flowchart","title":"Order flow","data":{"nodes":[{"id":"start","label":"Order placed","shape":"start"},{"id":"paid","label":"Payment ok?","shape":"decision"},{"id":"ship","label":"Ship order"},{"id":"retry","label":"Ask for new card"}],"edges":[{"from":"start","to":"paid"},{"from":"paid","to":"ship","label":"yes"},{"from":"paid","to":"retry","label":"no"}]}}
- Explain in Markdown beside it.
