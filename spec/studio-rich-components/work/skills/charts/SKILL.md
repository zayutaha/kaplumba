# Charts
Only when the user asks for a chart/graph/plot (or stats, progress).
- Type: line/area = over time; bar = categories; hbar = long labels; stacked = parts of totals; scatter = pairs; histogram = distribution; pie/donut = shares. stats = 1–4 headline numbers; progress = toward a goal. Exact values or option comparisons → Markdown table instead.
- One render_component call. Only given or verified values; formula → evaluate over the range. Labels ≤24 chars (≤40), 1–8 series, ≤200 points; axis labels + unit.
- Example: {"component":"chart","title":"Monthly spending","data":{"type":"bar","labels":["Jan","Feb","Mar"],"series":[{"name":"Spending","values":[120,95,140]}],"x_label":"Month","y_label":"Spending","unit":"$"}}
- Then 1–2 sentences of takeaway; don't repeat the values.
