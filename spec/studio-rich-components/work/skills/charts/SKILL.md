# Charts and data displays

Use components to make trends, distributions, and comparisons easy to see.

- **chart** with render_component. Use a line for time, bar for categories, stacked bar for totals and parts, scatter for paired values, histogram for a distribution, donut or pie for shares, and heatmap for a grid of intensities. Use area, hbar, radar, or gauge when their shape suits the data.
- **table** compares records across attributes, **stats** summarizes key metrics, **kv** gives a compact spec sheet, and **progress** shows measurable completion. Use the matching render_component shape.
- Keep units, series labels, and ordering clear. Plot supplied or verified data. If asked to plot a formula over a range, evaluate it over that range and label the axes. A calculation's intermediate values normally belong in its Markdown working.
- Render once. Add a short takeaway if it helps and avoid reprinting the values. Honor explicit requests for plain text or a Markdown table.
