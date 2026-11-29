# Charts (details)

Data details for draw_chart; the choice between a chart and a component is made in rich-answers.

## When
- Use draw_chart when the user asks to chart or plot something, or when a trend over 3+ labeled numbers is the point. Example: "Plot monthly sales Jan 10, Feb 14, Mar 9, Apr 18" -> line chart.
- Do not chart 1-2 numbers (write them), and do not chart invented data. Example: "Which is bigger, 7 or 9?" -> text.
- Call it once. Do not repeat the chart's numbers in text; add at most one sentence.

## How
- kind: bar for categories, line for order over time, scatter for pairs of x and y.
- data: up to 40 points. Each point has y (number) and a short label (bar, line) or x and y (scatter).
- Give a short title and axis labels with units. Example: kind "bar", title "Monthly sales", y_label "Units", data [{"label":"Jan","y":10},{"label":"Feb","y":14}].
- A table or a stats row is not a chart: use rich-answers for those.
