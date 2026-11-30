# Rich answers

Routing guide: use a visual component when it makes an answer easier to understand, and use ordinary Markdown for the rest.

## Rules
1. Markdown is the default. Use ordinary Markdown for question lists and worked solutions. A long list, routine steps, or equations alone do not justify a component. Preserve explicit format requests, including plain text and standard Markdown tables. When unsure, use Markdown.
2. Read and use this guide only when the user asks for a visual or rich component, or when substantial structured data or a genuinely complex relationship will be clearer with one. Explicit charts and diagrams, substantial statistical data, and complex structured material remain eligible when they improve readability.
3. Call exactly one component (two at most). Never nest them. After it write at most one sentence; do not repeat its content in text.
4. Do the research or math first, then display. Never invent numbers, quotes, dates or URLs. Missing data: say so in text.
5. If the call fails, fix it once from the error message; if it fails again, answer in text.
6. If the user asks for plain text, a Markdown table, or another explicit format, follow that request.

## Pick one: situation -> tool (tiny example)
Data and layout, with render_component:
- table: 3+ options x 3+ attributes. "Compare React, Vue, Svelte on size and learning curve".
- cards: 2-6 options, each a blurb and up to 3 facts. "4 weekend trips near Lisbon".
- stats: 1-4 headline numbers with change. "Revenue $1.2M (+8%), churn 3.1%".
- progress: 1-8 ratios. "7 of 12 modules done".
- steps: 4+ ordered steps. "Set up a Python venv in 6 steps".
- timeline: 4+ dated events. "Apollo milestones 1961-1972".
- tabs: 2-5 variants, reader needs one. "Install Node on macOS, Windows, Linux".
- accordion: 4+ independent Q&As. "5-question mortgage FAQ".
- callout: one must-not-miss warning. "Back up before flashing". Max one.
- proscons: pros and cons of ONE thing. "Pros and cons of remote work".
- kv: spec sheet of ONE thing. "Raspberry Pi 5 specs".
- links: 1-6 real URLs from search or the user.
- checklist: 5+ tick-off items. quote: one real quotation asked for.
Charts, with draw_chart (kind bar, line or scatter; 3+ labeled numbers, y numbers, short title and axis labels):
- bar: compare categories. "Sales by region: N 40, S 25, E 31".
- line: change over time. "Monthly signups Jan-Jun".
- scatter: relation of x and y pairs. "Height vs weight for 8 people".
Diagrams, with render_component (name provisional until agent A lists the final ones; use the names in the tool description):
- flowchart: process with decisions. "Flowchart of a login with retry".
- sequence: messages between actors over time. "Browser, server, database for a page load".
- tree: hierarchy. "Org chart of a 3-team company".
- architecture: parts of a system and links. "Web app with API, queue, database".
- cycle: loop of stages. "Water cycle", "PDCA".
- matrix: 2x2 or grid of categories. "Eisenhower matrix".
- venn: overlap of 2-3 sets. "Skills overlap of design, code, product".
- gantt: tasks over dates. "6-week project plan".
- state: states and transitions. "Order: placed, paid, shipped, delivered".
Pictures, not data: draw_svg ("Draw a sunrise"); first read_skill svg-drawing.

## Do not display
"What is the capital of Australia?", "Explain closures", "Cats or dogs?", "Write a haiku", "Is 17 prime?", "Thanks!" -> text. A bulleted list of 3 names -> Markdown list. A plain numbered answer of 2-3 steps -> numbered list.

## Data rules
All values are plain text or numbers. No HTML, no Markdown, no links except in links. Keep every string short. data under 4000 characters.
