# Research: rich components for Studio (T1)

Status: research only. Nothing was edited except this file. Studio files read from
`/Users/zayaantaha/.kaplumba/bin/stack-s93/root/server/` (`studio_tools.py`, `studio.html`, `skills/`).
Line numbers below are for those files as of 2026-11-29.

Short answer for the owner:

```text
Big products:   model emits a TYPED TOOL CALL / JSON spec  -> app renders from an ALLOWLIST of components
                (assistant-ui, Vercel AI SDK, ChatGPT Apps SDK). Only Claude "visuals" and Gemini
                "dynamic view" let the model write HTML; they pay for it with sandboxing, a minute of
                latency and "may not always show up".
Our situation:  small model + slow decode + markdown already renders tables, checklists, quotes, code+copy.
So:             ONE tool (render_component), ~14 strict components, a short prompt, a skill that says
                "default to text; use a component only when text cannot do it".
```

---

## 1. How big products do it (with sources)

### 1.1 Comparison

| Product | Mechanism | Who writes the markup | Decision to use it | Sandbox / safety |
|---|---|---|---|---|
| assistant-ui (JSON spec) | Message part `generative-ui`: a tree of `{_type, children, ...props}` nodes | Our app (component library); model only names components | Model emits spec only via a tool/`present`; docs recommend "Tool UI" for a widget tied to one known tool | Allowlist lookup, no `eval`, unknown names dropped, props checked with zod, issues fed back to model |
| Vercel AI SDK UI | Typed tool parts (`tool-<name>`) with states; client switches on state and renders a React component | Our app | Model decides by calling the tool; tool descriptions steer it | Zod `inputSchema`; invalid call never reaches `execute`, error text (with schema messages) returned to model |
| Vercel AI SDK RSC `streamUI` | Tool call returns a React Server Component | Our app | Same | Now experimental/paused; known flicker on `.done()` remount |
| ChatGPT Apps SDK | MCP tool returns `structuredContent`; tool metadata points at a UI resource rendered in an iframe | App developer (HTML/React in iframe) | Model calls the tool; OpenAI guidelines tell developers when inline card / carousel / fullscreen fits | Sandboxed iframe, CSP, postMessage bridge |
| Claude artifacts | Separate persistent pane, model writes a document/app | Model | Prompt rule (reproduced, unofficial): prefer inline, artifacts only for substantial reusable content | Sandboxed iframe |
| Claude custom visuals (2026) | Ephemeral inline HTML widget, can send a follow-up prompt on click | Model (HTML) | "Claude decides"; users can ask; "may not always choose to generate a visual" | Mechanism not documented; web/desktop only |
| Gemini dynamic view / AI Mode generative UI | Model writes HTML/CSS/JS in the browser; system instructions + tools + post-processors | Model (code) | No criteria published | Post-processing for "common issues"; "a minute or more" latency, occasional inaccuracies |

### 1.2 Concrete lessons

1. **Typed tool call + allowlist is the safe mainstream pattern.** assistant-ui: "The library is the boundary. The model can only name components you include ... unknown names are dropped" and each component has a zod props schema; "validation issues" go back to the model so it can fix them. Vercel: invalid tool input never executes; the error text carries the schema messages. We already match this shape (`studio_tools.py:506-559`). What we lack: field-precise error messages and a corrective example (section 2.4).
2. **Do not make the model write HTML to get nice UI** unless you also pay for a sandbox and post-processing (Google lists post-processors and minute-long latency; Claude visuals are beta, ephemeral and sometimes simply not produced). For a 30B-class local model at 4-20 tok/s decode, model-authored HTML is both too slow and too error-prone. Data-only JSON rendered by our own code stays.
3. **Streaming: render only complete props unless a component opts in.** assistant-ui: components without `streamProperties` render only once props are complete; those with it get `$status: "streaming"`. Vercel exposes `input-streaming` -> `input-available` -> `output-available` / `output-error` (+ approval/denied states). Lesson: reserve space by component type as soon as the type is known, show a skeleton, fill when args parse. Vercel's RSC path also showed the flicker/remount problem when a placeholder is replaced; avoid by keeping one DOM node per tool call and mutating it. Our page shows the raw args JSON in a `<pre>` until done (section 2.3).
4. **Inline surfaces should be small, single-purpose and non-scrolling.** OpenAI UI guidelines: inline card = "small amounts of structured data", max two actions, "should not contain multiple views, tabs, or drill-ins, and should not scroll internally"; carousel 3-8 items, <=3 lines metadata per item. Avoid: nested scrolling, "follow-up text that repeats what the card already shows", custom fonts/gradients/brand colors. We should cap items per component, forbid tabs-inside-card nesting, and tell the model not to restate the card.
5. **"Use visuals only when they improve the workflow. Otherwise, keep the conversation primary"** (OpenAI guidelines, same page). Claude's artifact prompt (community reproduction, unofficial) says the same from the other side: prefer inline content, unnecessary artifacts "can be jarring". Overuse is the number-one product failure; every serious vendor encodes a default of "no component".
6. **The decision is in the tool description, not a classifier.** None of the vendors run a separate router; the model picks from tool names/descriptions (Vercel/assistant-ui: tool schemas; Claude: "Claude decides"; OpenAI: tool descriptions + developer metadata). Anthropic's own help text concedes it "may not always generate a visual when you expect one", so under-triggering is accepted over over-triggering. We should accept the same trade-off for a small model.
7. **Split data tools from render tools** (OpenAI Apps SDK guidance as summarised by a guide: attach the UI to the render tool only; otherwise re-render churn). For us: `web_search`/`python` produce facts; `render_component` only displays. The model should call it with data it already has, once, last.
8. **Component vocabulary of design systems is a good menu, but chat only needs a subset.** daisyUI 5 groups: data display (list, stat, status, table, timeline, kbd, diff, accordion/collapse, badge, card, carousel), feedback (alert, loading, progress, skeleton, toast), navigation (steps, tabs, breadcrumb, pagination). shadcn/ui lists Accordion, Alert, Badge, Card, Carousel, Chart, Code Block, Collapsible, Data Table, Progress, Table, Tabs, Typography, "Questionnaire", "Trace" and many input/overlay components. Inputs, overlays, navigation, drawers, dialogs, popovers have no place in a read-only answer; they are where "generative UI" turns into app-building and risk.
9. **Failure modes seen across the sources:** (a) over-use, (b) model "not producing" a visual when expected, (c) invalid/partial JSON at the end of a long args string, (d) latency (Gemini: a minute), (e) quality tied strongly to model size (Google: "newer models perform substantially better"; Anthropic: "Opus performs best at visualization"), (f) iframe/HTML injection (the reason every HTML-producing product sandboxes), (g) duplicated content: card plus a text paragraph saying the same thing. (e) is the one that bites a ~30B model: keep schemas tiny and flat.
10. **Tool errors are the retry channel.** Vercel returns schema validation messages to the model; assistant-ui returns validation issues. A good error message is the cheapest fix for invalid JSON from a small model.

### 1.3 Gaps (honest)

- No official public text on how ChatGPT's own built-in tables/cards inside normal answers are produced; the Apps SDK docs describe third-party widgets only. I did not find a published rule for "when ChatGPT uses a table" (it mostly emits Markdown tables).
- Claude visuals' sandbox and prompting are undocumented in the sources I could read; the Claude artifact prompt text I found is a community reproduction of an older model's prompt, so treat as unofficial.
- Google does not publish selection criteria.
- No source measured small-model (<=30B) reliability for component tool calls. That is what our battery (section 6) is for.

### 1.4 Sources

- assistant-ui, Generative UI (JSON spec): https://www.assistant-ui.com/docs/tools/generative-ui.mdx
- assistant-ui, Tool UI / migration: https://www.assistant-ui.com/docs/tools/tool-ui , https://www.assistant-ui.com/docs/migrations/toolkit-tools
- Vercel AI SDK UI, chatbot tool usage (tool part states, partial input streaming, invalid-input errors): https://ai-sdk.dev/docs/ai-sdk-ui/chatbot-tool-usage
- Vercel AI SDK RSC -> UI migration (`streamUI` experimental, remount flicker): https://ai-sdk.dev/v5/docs/ai-sdk-rsc/migrating-to-ui , https://vercel.com/blog/ai-sdk-3-generative-ui
- OpenAI Apps SDK UI guidelines (inline card / carousel / fullscreen / PiP, what to avoid, accessibility): https://developers.openai.com/apps-sdk/concepts/ui-guidelines ; build guide https://developers.openai.com/apps-sdk/build/chatgpt-ui
- Claude custom visuals in chat: https://support.claude.com/en/articles/13979539-custom-visuals-in-chat , announcement https://claude.com/blog/claude-builds-visuals
- Claude artifacts prompt reproductions (unofficial): https://njpearman.github.io/2024-09-06/the-claude-artifacts-system-prompt-or-message , https://gist.github.com/dedlim/6bf6d81f77c19e20cd40594aa09e3ecd
- Google Research, Generative UI (Gemini dynamic view / visual layout): https://research.google/blog/generative-ui-a-rich-custom-visual-interactive-user-experience-for-any-prompt/
- daisyUI components: https://daisyui.com/components/ ; shadcn/ui components: https://ui.shadcn.com/docs/components

---

## 2. How our `render_widget` works today

### 2.1 Definition and schema

- Tool schema: `studio_tools.py:115-144`. Group `tools`, label "Render widget". Description (`:119-121`): "Render a compact metric, comparison, or timeline. Use only when comparing structured options/results, showing a sequence, or highlighting a meaningful metric. Use plain text for simple facts and short explanations. Fields are data, never HTML." Schema size 1,490 chars (measured).
- Parameters (`:122-142`): ONE flat object with `kind` enum `metric|comparison|timeline` (`:125`) plus every field of every kind, all optional except `kind` and `title` (`:141`): `title` (<=100), `label` (<=60), `value` (string<=80 or number, `oneOf`), `detail` (<=160), `items` (2-4 objects `{label<=60, value, description<=120}`), `events` (1-12 objects `{date<=40, title<=100, detail<=160}`), `additionalProperties:false`.
- The flat union means the JSON Schema does not tell the model which fields belong to which kind; that is only enforced after the call (`:511-517`).

### 2.2 Validation (server) and result

- `render_widget()` `studio_tools.py:506-559`; helpers `_widget_text` `:484-493` (type, length, non-empty unless optional, control chars, UTF-8) and `_widget_value` `:496-503` (bool rejected, string<=80, finite number).
- Per-kind key allowlists `:511-515`; unknown key -> `ValueError("unknown field for widget kind")` (`:516-517`) (does not say which field or kind). `metric` needs label+value (`:520-521`); `comparison` 2-4 items (`:528-529`); `timeline` 1-12 events, and an ISO-looking date must be a real calendar date (`:549-553`).
- Output is re-serialized as compact JSON (`:559`), dispatched at `:1105-1109`; on error returns `{"ok": false, "output": "Could not render widget: <msg>"}`.
- The normalized JSON is the tool RESULT, so it goes back to the model as the tool message (a full second copy of the payload in context, on every later turn).

### 2.3 Renderer (page)

- CSS `studio.html:326-337` (`.widget-card`, `.widget-metric`, `.widget-comparison` auto-fit grid of 150px cards, `.widget-timeline` with dot markers). Uses theme tokens (`--fg`, `--muted`, `--border`, `--wash`, `--primary`, `--code-bg`), so dark/light follow the page.
- JS validator `widgetPayload()` `:708-724`: re-validates the result string with a second hand-written copy of the rules (same limits). Differences from Python: JS does not check calendar validity of dates, nor control characters.
- Builder `buildWidgetCard()` `:725-740`: DOM via `createElement` + `textContent` only, `aria-label` on card/list, `role=group` on metric. No `innerHTML`, so XSS from fields is not possible; there are no links or images in the current kinds.
- Placement: it is rendered inside the generic tool row: `fillTool` `:759-797` builds header "Calling/Used tool: Render widget", a chevron, an "Input" section with the raw args `<pre>` (`:764`, `p.args` because no `code/command/url/query`), and an "Output · Ns" caption (`:773-775`) around `.widget-host`. After completion the row is force-opened (`:1020`). So the widget looks like a tool log entry, not part of the answer, and the raw JSON is visible next to it.
- Streaming: nothing renders until `p.status==="done"` (`:771`, `:793`). While args stream the user sees raw partial JSON in the Input `<pre>`; then the card pops in -> layout shift.
- Failure: if `widgetPayload` returns null the row falls back to `<pre>` of the result JSON (`:776`); there is no plain-text fallback and "Copy" of the answer does not include the widget content.

### 2.4 When the prompt tells the model to use it

- System prompt = `S.system` + `TOOL_SYS` + "Today's date ..." (`studio.html:912-913`). `TOOL_SYS` = `GUIDANCE["search"]` (785 chars) + `GUIDANCE["tools"]` (2,167 chars) = **2,954 chars** (measured; `studio_tools.py:266-308`).
- The widget sentence is `studio_tools.py:283-285`: "Use render_widget with metric, comparison, or timeline only when comparing structured options/results, showing a sequence, or highlighting a meaningful metric. Keep simple facts and short explanations as plain text, and use text as a fallback if a widget is not useful." It repeats the tool description (`:119-121`).
- Widget guidance is 1 of ~20 sentences in a block dominated by SVG rules: lines `:286-301` restate the draw_svg allowlist that also sits in the draw_svg description (`:81`) and its parameter description (`:84`) -> the same SVG allowlist appears three times in the prompt prefix (tool descriptions are part of the prompt).
- `list_skills` / `read_skill` exist (`:145-157`), but their descriptions say "drawing skills", and the only bundled skill is `skills/svg-drawing/SKILL.md`. The prompt points to the svg-drawing skill by name at `:286` only. Skill listing description = first non-heading line, 240 chars (`:625-630`). There is no widget skill.

### 2.5 Weaknesses

1. Only 3 kinds; none of them is a table, steps, callout, tabs, accordion, pros/cons, key-value, progress, links.
2. `comparison` is label+value only, 2-4 items: it cannot compare options across attributes (the most common "should be a table" case). Markdown tables already cover grids (`studio.html:657`), so the widget loses to text for many comparisons.
3. Flat union schema: small models can mix `value` with `events`; Python then rejects with a non-specific error (`:516-517`). The error does not include the allowed shape or an example, so a retry is a guess.
4. Two validators (Python `:484-559`, JS `:708-724`) must be kept in sync by hand; already drifted (dates, control chars).
5. The result echoes the full payload back to the model (token cost at every later turn; invites the model to repeat it in text).
6. Rendered inside the tool row with visible raw JSON and an "Output · Ns" caption; not integrated with the answer; layout shift on completion; not in Copy output.
7. No plain-text fallback for non-rendering paths (copy, export, history for a model that cannot see the card).
8. Prompt: hedged triple repetition ("only when ... ") with no positive/negative examples; widget guidance competes with ~2,100 chars of SVG rules; no decision aid for the model. Whether it under- or over-triggers has not been measured (no battery exists yet).
9. 12-event timelines or 4-card comparisons are tiny; there is no `table`, so the model is likely to emit prose or a Markdown table instead; the widget is probably rarely chosen. (Hypothesis; the battery should measure the current baseline first, arm "current prompt".)

---

## 3. Recommended component set

### 3.1 Envelope: ONE tool, not 14

A small model copes better with one tool whose arguments always look the same than with 14 separate tools (fewer schemas in the prefix, one name to learn). Tool name `render_component`:

```json
{
  "type": "object",
  "properties": {
    "component": {"type": "string", "enum": ["callout","stats","table","cards","steps","timeline","tabs","accordion","kv","proscons","checklist","quote","links","progress"]},
    "title": {"type": "string", "maxLength": 100},
    "data": {"type": "object"}
  },
  "required": ["component", "data"],
  "additionalProperties": false
}
```

- `component` is first, so the page knows the type as soon as it streams and can reserve a skeleton of the right height.
- `data` is validated server-side with a strict per-component schema (below; `additionalProperties:false` everywhere, no nesting deeper than 2). The JSON Schema in the tool stays loose on `data` on purpose (one `oneOf` per component would balloon the schema and confuse small models); the tool DESCRIPTION carries a one-line shape for each component, the skill carries full examples.
- Errors name the field and give the shape: `render_component: table.rows[2] has 3 cells but 4 columns. Shape: {"columns":[..2-6 strings..],"rows":[[cell,...],...up to 30]}. Fix and call again once, or answer in text.`
- Result returned to the model: `Rendered table (3 columns, 5 rows) for the user. Do not repeat its content; add at most one sentence.` (short; the page renders from the call args, not from the result). Server also builds the plain-text fallback (below) and stores it with the call for Copy/export.
- Global limits for every component: all strings plain text (no HTML, no Markdown, no URLs except in `links`), no control characters, UTF-8, whole `data` <= 4,000 chars (tokens at 4-20 tok/s are the real cost: 4,000 chars ~ 1,000 tokens ~ 50-250 s of decode, so a component must earn it), one component per call, at most 2 calls per answer.
- Rows use arrays (`["a","b"]`), not repeated keys, to save tokens.
- Notation below: `S40` = non-empty string <= 40 chars, `S40?` optional, `N` finite number, `[a..b]` list length bounds.

### 3.2 The 14 components

Markdown renders tables, ordered/unordered lists, task-list checkboxes (`- [x]`), blockquotes and fenced code with a Copy button in Studio already (`studio.html:657, 659, 676, 1193`). Components therefore only add value where Markdown cannot: structure, scanning, emphasis and interaction. Tier A = Markdown cannot do it; Tier B = Markdown can, component adds polish (alignment, highlight); ship Tier B but let the battery tell us whether to keep them. No separate `code` component: fenced code already has Copy.

#### A1. `callout` (daisyUI alert / shadcn Alert) - Tier A
- Schema: `{"tone":"info|success|warning|danger","title":S60?,"text":S300}`
- Example: `{"component":"callout","data":{"tone":"warning","title":"Back up first","text":"Flashing firmware erases all data on the phone. Copy photos and contacts before you start."}}`
- Fallback: `**Warning - Back up first:** Flashing firmware ...` (a blockquote line with the tone word).
- Beats text when: one sentence the reader must not miss (risk, irreversible action, prerequisite). Not for general remarks; max one per answer.

#### A2. `stats` (daisyUI stat) - Tier A
- Schema: `{"items":[{"label":S40,"value":S24|N,"unit":S12?,"delta":S16?,"trend":"up|down|flat"?,"note":S80?}] [1..4]}`
- Example: `{"component":"stats","title":"Q3 snapshot","data":{"items":[{"label":"Revenue","value":"$1.2M","delta":"+8%","trend":"up"},{"label":"Churn","value":"3.1%","delta":"-0.4 pt","trend":"down"},{"label":"NPS","value":52,"delta":"+3","trend":"up"}]}}`
- Fallback: `Q3 snapshot: Revenue $1.2M (+8%); Churn 3.1% (-0.4 pt); NPS 52 (+3).`
- Beats text when: 1-4 headline numbers the user supplied or the model computed, especially with changes. Not for a single number in a sentence.

#### A3. `cards` (shadcn Card / daisyUI card grid) - Tier A
- Schema: `{"items":[{"title":S60,"text":S160?,"badge":S20?,"facts":[{"k":S24,"v":S40}] [0..3]?}] [2..6]}`
- Example: `{"component":"cards","title":"Weekend trips from Lisbon","data":{"items":[{"title":"Sintra","badge":"1 day","text":"Palaces and forest trails, 40 min by train.","facts":[{"k":"Cost","v":"~EUR 40"}]},{"title":"Evora","badge":"2 days","text":"Roman temple and bone chapel.","facts":[{"k":"Cost","v":"~EUR 120"}]}]}}`
- Fallback: bullet list `- **Sintra** (1 day): Palaces ... Cost: ~EUR 40`.
- Beats text when: 2-6 parallel options/recommendations each with a short blurb and 1-3 facts. Not when items need long explanation (use text) or many attributes (use `table`).

#### A4. `tabs` (daisyUI tabs) - Tier A
- Schema: `{"tabs":[{"label":S24,"text":S600,"code":S800?,"language":S16?}] [2..5]}`
- Example: `{"component":"tabs","title":"Install Node","data":{"tabs":[{"label":"macOS","text":"Use Homebrew.","code":"brew install node","language":"bash"},{"label":"Windows","text":"Use winget.","code":"winget install OpenJS.NodeJS"},{"label":"Linux","text":"Use your package manager.","code":"sudo apt install nodejs"}]}}`
- Fallback: `### macOS` + text + fenced code, per tab.
- Beats text when: the same question has N mutually exclusive variants (OS, language, plan) and the reader needs only one. Not for sequential content (use `steps`).

#### A5. `accordion` (daisyUI collapse / shadcn Accordion) - Tier A
- Schema: `{"items":[{"title":S100,"text":S500}] [2..8]}`
- Example: `{"component":"accordion","title":"Mortgage FAQ","data":{"items":[{"title":"What is APR?","text":"The yearly cost of the loan including fees, as a percentage."},{"title":"Fixed or variable?","text":"Fixed keeps the rate constant; variable can change with the market."}]}}`
- Fallback: `**Q** newline answer` pairs.
- Beats text when: a FAQ/reference of 4+ independent items most readers will not all read. Not for 2-3 short items.

#### A6. `timeline` (daisyUI timeline) - Tier A
- Schema: `{"events":[{"when":S40,"title":S100,"text":S160?}] [2..12]}`; `when` is free text; ISO dates must be real dates (as today).
- Example: `{"component":"timeline","title":"Apollo program","data":{"events":[{"when":"1961","title":"Kennedy sets the Moon goal"},{"when":"1969-07-20","title":"Apollo 11 lands","text":"Armstrong and Aldrin walk on the Moon."},{"when":"1972-12","title":"Apollo 17, last crewed landing"}]}}`
- Fallback: `- 1961 - Kennedy sets the Moon goal` list.
- Beats text when: dated/ordered history with 4+ points. Not for undated procedures (use `steps`).

#### A7. `proscons` - Tier A
- Schema: `{"pros":[S120] [1..6],"cons":[S120] [1..6],"verdict":S200?}`
- Example: `{"component":"proscons","title":"Remote work, 10-person startup","data":{"pros":["Wider hiring pool","No office rent"],"cons":["Harder onboarding","Weaker spontaneous contact"],"verdict":"Works if you add a weekly in-person block."}}`
- Fallback: `**Pros** list, **Cons** list, **Verdict** line.`
- Beats text when: a balanced two-sided assessment of ONE thing. Not for comparing several things (use `table`).

#### A8. `progress` (daisyUI progress) - Tier A
- Schema: `{"items":[{"label":S50,"value":N,"max":N?,"note":S60?}] [1..8]}` (`max` default 100, `0 <= value <= max`, validated).
- Example: `{"component":"progress","title":"Your course","data":{"items":[{"label":"Modules","value":7,"max":12},{"label":"Projects","value":3,"max":5},{"label":"Reading","value":40,"note":"percent"}]}}`
- Fallback: `Modules: 7/12 (58%)` lines.
- Beats text when: several completion/usage ratios the user cares about at a glance. Not when a single "7 of 12" sentence is enough.

#### A9. `links` (link cards) - Tier A
- Schema: `{"items":[{"title":S80,"url":"http(s) URL <=300","site":S40?,"text":S140?}] [1..6]}`; URL parsed, scheme http/https only, no credentials, no `javascript:`/`data:`; rendered as `<a rel="noopener noreferrer nofollow" target="_blank">` text only; no favicons or images (no external assets). `site` defaults to hostname, computed by the page not trusted from the model.
- Example: `{"component":"links","title":"Rust ownership","data":{"items":[{"title":"The Rust Book: Understanding Ownership","url":"https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html","text":"The official walkthrough."}]}}`
- Fallback: `- [title](url) - text` (Markdown links; same host rule applied).
- Beats text when: 3+ references the user will open. Only URLs that came from web_search/read_page or the user in this chat (rule in the skill; the server cannot verify, so a later hardening task could check URLs against earlier tool results).

#### A10. `kv` (key-value / spec sheet; daisyUI list/stat-ish) - Tier A/B
- Schema: `{"items":[{"k":S40,"v":S120}] [2..14]}`
- Example: `{"component":"kv","title":"Raspberry Pi 5","data":{"items":[{"k":"CPU","v":"4-core Arm Cortex-A76, 2.4 GHz"},{"k":"RAM","v":"4 or 8 GB"},{"k":"Power","v":"5 V / 5 A USB-C"}]}}`
- Fallback: `- **CPU:** ...` list.
- Beats text when: a spec sheet / profile / settings summary for ONE thing, scanned not read. A 2-column Markdown table also works; keep because alignment and zebra-free layout read better, but it is the first candidate to drop if the battery shows confusion with `table`.

#### B1. `table` (daisyUI table / shadcn Data Table) - Tier B
- Schema: `{"columns":[S30] [2..6],"rows":[[S80|N] ...(len = columns)] [1..30],"highlight":0..cols-1?,"align":["left|right"] ?}`; first column is the row header; `highlight` marks the recommended column.
- Example: `{"component":"table","title":"Databases for a side project","data":{"columns":["","PostgreSQL","MySQL","SQLite"],"rows":[["License","PostgreSQL","GPL / commercial","Public domain"],["Setup","Server","Server","None (file)"],["Best for","Growth","Web apps","Prototypes"]],"highlight":3}}`
- Fallback: Markdown table.
- Beats text when: 3+ items x 3+ attributes. Markdown tables already do this; the component adds sticky header, right-aligned numbers, column highlight and no pipe-escaping failures. Do not use for 2x2 data.

#### B2. `steps` (daisyUI steps) - Tier B
- Schema: `{"steps":[{"title":S80,"text":S200?}] [2..10]}`
- Example: `{"component":"steps","title":"Python virtual environment","data":{"steps":[{"title":"Create it","text":"python3 -m venv .venv"},{"title":"Activate it","text":"source .venv/bin/activate"},{"title":"Install","text":"pip install requests"}]}}`
- Fallback: numbered list.
- Beats text when: >=4 sequential steps, each with a short title plus a one-line detail. A numbered Markdown list is equal for plain steps; use text for 2-3 steps or anything with long paragraphs or code blocks.

#### B3. `checklist` - Tier B
- Schema: `{"items":[{"text":S120,"done":bool?}] [2..14]}` (display-only; checkable state is not stored in v1).
- Example: `{"component":"checklist","title":"First international trip","data":{"items":[{"text":"Passport valid 6+ months"},{"text":"Travel insurance"},{"text":"Phone roaming plan"}]}}`
- Fallback: `- [ ] item` / `- [x] item` (already rendered by Markdown, `studio.html:676`).
- Beats text when: honestly rarely: only if checking boxes interactively becomes a feature. Candidate to drop; kept so the battery can show it is not needed.

#### B4. `quote` - Tier B
- Schema: `{"text":S400,"source":S100?}`
- Example: `{"component":"quote","data":{"text":"You have power over your mind - not outside events.","source":"Marcus Aurelius, Meditations (attributed)"}}`
- Fallback: `> text` + `- source`.
- Beats text when: a single quotation the user asked for as the answer. Markdown blockquote is equivalent; candidate to drop. Model must not invent quotes; the skill says attribute only when sure.

### 3.3 Things deliberately not in the set

- `code` (fenced code + Copy exists), `badges` (inline text carries it; as a field `badge` in `cards`), `chart` (`draw_chart` exists; tell the skill to prefer it for 3+ numeric points), forms/inputs/buttons/dialogs/drawers (not an answer; interaction risk), images/avatars (no external assets), diff, carousel (needs scroll; OpenAI says avoid nested scrolling).
- Nesting (card in tabs) and mixed layouts: one component per call, at most two calls per answer. Revisit only with evidence.

### 3.4 Renderer requirements (carry into T2)

- Render from validated args via `textContent` only; one shared validator, defined once (Python) and either shipped as a schema JSON the page reads or re-checked minimally in JS; share fixtures between both.
- Inline in the answer flow, NOT inside the generic tool row; keep the tool row collapsed, with the raw JSON available under it for debugging.
- Reserve skeleton height on `component` as soon as it appears in the streamed args, fill on parse (no layout jump; no remounting).
- aria: lists as `ul/ol`, tables with `<th scope>`, tabs with `role=tablist` and arrow keys, accordion as `<details>`/`button aria-expanded`, `progress` as `role=progressbar` with `aria-valuenow/max`, alert `role=status` (or `alert` for danger). Colour never the only signal (icon/word with tone).
- Theme: tokens only; tones mapped to existing `--primary/--muted/...` plus two new status tokens defined for both themes; contrast >= WCAG AA.
- Fallback text stored with the call, used by Copy and when a component fails validation.

---

## 4. When-to-use rules for a SMALL model (Inkling 2 Mini, ~30B-class)

Principles for the wording: short imperative lines, a default, one numeric trigger per component, 1 positive and 1 negative example each, no hedging adjectives ("meaningful", "compact"), no restating of schemas in the rules.

### 4.1 Core rules (appear in the skill; first 6 lines also in the tool description)

1. Default is plain text. If you can answer well in 1-3 sentences or a short Markdown list, do that.
2. Use a component only when the answer is STRUCTURED data the reader will scan or compare: numbers with labels, options x attributes, ordered steps, dated events, variants to pick from, a warning to not miss.
3. Fewer than 3 items, or any item that needs a paragraph: text.
4. Never write the same content again in text. After the component, write at most one sentence.
5. One component per answer (two at most). Never a component inside a component.
6. Facts first: search/compute, then render. Never invent numbers, quotes, dates or URLs to fill a component. If data is missing, say so in text.
7. If the component call fails once, fix it once; if it fails again answer in text.
8. If the user asks for a chart or picture, use draw_chart/draw_svg, not a component. If the user asks for plain text or "no tables", obey.
9. Conversation, opinions, code, math working, translations, stories, rewriting, emotional support: always text.

### 4.2 Do / don't lines per situation

| Situation | Use | Do | Don't |
|---|---|---|---|
| "Compare A, B, C on X, Y, Z" | `table` | 3+ items, 3+ attributes: table. "Compare React, Vue, Svelte on learning curve, size, ecosystem" -> table | 2 items x 2 attributes: sentence. "Cats vs dogs?" -> text or short list |
| "Give me N options / ideas / recommendations with a reason" | `cards` | 2-6 options, each a blurb + 1-3 facts: "4 trips near Lisbon" -> cards | A plain list of 3 names: Markdown list |
| User gives or you compute headline numbers | `stats` | "revenue $1.2M +8%, churn 3.1%" -> stats | One number in a sentence ("It is 15%") |
| "How do I ... step by step" | `steps` (>=4) | 6 setup steps with one-line details -> steps | 2-3 steps, or steps containing code blocks: numbered list |
| History / dated sequence | `timeline` | 4+ dated events -> timeline | A single date; undated order |
| Same answer differs by OS/language/plan | `tabs` | "Install Node on macOS/Windows/Linux" -> tabs | Steps that must all be done in order |
| FAQ / reference | `accordion` | 4+ independent Q&As | 2 questions; anything the reader must read fully |
| Must-not-miss risk / prerequisite | `callout` | "Back up before flashing" -> callout, once | Tips, opinions, every paragraph |
| One-item spec sheet | `kv` | "Spec sheet for Raspberry Pi 5" | Prose description |
| Balanced view on one thing | `proscons` | "Pros and cons of remote work" | Comparing several things (table) |
| Several completion ratios | `progress` | "7/12 modules, 3/5 projects" | One ratio in a sentence |
| Links the user will open | `links` | 3+ real URLs from search | URLs from memory; one link (inline Markdown link) |
| "Checklist for X" | `checklist` | Ready-to-tick pre-flight list of 5+ | Brainstorm list |
| "Quote by X" | `quote` | One real quote the user asked for | Decorating an answer with a quote |
| Anything else | text | Explanations, definitions, code, advice, jokes, translations, chat | Wrapping a paragraph in a card to "look nice" |

### 4.3 Proposed `rich-answers` skill text (`skills/rich-answers/SKILL.md`)

Note: the skill listing description is the first non-heading line (`studio_tools.py:625-630`, <=240 chars), so line 2 below is written as the description.

```markdown
# Rich answers

Decide when an answer should use the render_component tool instead of plain text, and which component. Default is plain text.

## Rules
1. Plain text is the default. Answer in 1-3 sentences or a short Markdown list unless a component clearly helps.
2. Use a component only for structured data a reader will scan or compare: labeled numbers, options x attributes, ordered steps, dated events, variants to pick from, a warning that must not be missed.
3. Fewer than 3 items, or any item needing a paragraph: text.
4. Do not repeat the component's content in text. After it, write at most one sentence.
5. One component per answer, two at most. Never nest them.
6. Do the research or math first, then render. Never invent numbers, quotes, dates or URLs to fill a component. Missing data: say so in text.
7. If the call fails, fix it once from the error message; if it fails again, answer in text.
8. Charts and pictures use draw_chart or draw_svg. If the user asks for plain text or says "no tables", use text.
9. Conversation, code, math working, translation, stories, rewriting, advice and opinions are always text.

## Pick the component
- table: 3+ options x 3+ attributes. columns + rows (arrays). highlight = recommended column.
- cards: 2-6 options, each a blurb and up to 3 facts.
- stats: 1-4 headline numbers, optional change (delta) and trend.
- steps: 4+ ordered steps, each a short title and one line.
- timeline: 4+ dated events.
- tabs: 2-5 variants where the reader needs only one (OS, language, plan).
- accordion: 4+ independent questions and answers.
- callout: one must-not-miss warning, prerequisite or key point. tone = info, success, warning or danger. Max one.
- proscons: pros and cons of ONE thing, plus an optional verdict.
- kv: spec sheet of ONE thing, 2-14 key/value rows.
- progress: 1-8 ratios (value out of max).
- links: 1-6 real URLs you got from search or the user.
- checklist: 5+ tick-off items.
- quote: one real quotation the user asked for.

## Examples (use / do not use)
- "Compare PostgreSQL, MySQL and SQLite on license, setup, best use" -> table.
- "What is the capital of Australia?" -> text. "Cats or dogs?" -> text.
- "Revenue $1.2M (+8%), churn 3.1% (-0.4 pt)" -> stats.
- "How do I install Node on macOS, Windows and Linux?" -> tabs.
- "Explain how a closure works" -> text with one code block.

## Data rules
All values are plain text or numbers. No HTML, no Markdown, no links except in links. Keep every string short; shorten rather than overflow. data must be under 4000 characters.
```

(Per-component field shapes live in the tool description; the full payload examples of section 3.2 go in a second skill section or a `reference` block only if the battery shows invalid-JSON failures.)

### 4.4 Tool description for `render_component` (draft, about 1,500 chars)

```text
Show an answer as a visual component instead of text. Use only when the answer is structured data a reader will scan or compare; otherwise answer in text. Never repeat its content afterwards; add at most one sentence. Data is plain text, never HTML. Shapes for data:
callout {tone:info|success|warning|danger,text,title?}
stats {items:[{label,value,delta?,trend?:up|down|flat,note?}] 1-4}
table {columns:[2-6],rows:[[cells]] up to 30,highlight?:column index}
cards {items:[{title,text?,badge?,facts?:[{k,v}] up to 3}] 2-6}
steps {steps:[{title,text?}] 2-10}
timeline {events:[{when,title,text?}] 2-12}
tabs {tabs:[{label,text,code?,language?}] 2-5}
accordion {items:[{title,text}] 2-8}
kv {items:[{k,v}] 2-14}
proscons {pros:[],cons:[],verdict?}
checklist {items:[{text,done?}] 2-14}
quote {text,source?}
links {items:[{title,url,text?}] 1-6, real URLs only}
progress {items:[{label,value,max?,note?}] 1-8}
When unsure which one, read_skill rich-answers.
```

---

## 5. Proposed short system prompt and what moves where

### 5.1 Proposed system prompt (386 characters, measured; the page still adds the chat-fixed date line and the user's own system text)

```text
You answer in plain Markdown. Use a tool only when it clearly beats text, and never repeat a tool's output in your reply. Tools: web_search and read_page for fresh facts; python and terminal for computing; draw_svg and draw_chart for pictures; render_component for tables, steps, cards and similar. Before drawing or choosing a component, read_skill with id svg-drawing or rich-answers.
```

- It is a constant string, no dates or counters, so the prefix stays byte-stable (`studio.html:912-913` adds `Today's date` once per chat, unchanged; `studioControlPolicy` per-turn message unchanged).
- It names skill ids directly so the model needs one `read_skill` call, not `list_skills` then `read_skill` (saves a round trip of prefill + decode).
- Caution (measure in T4): the tool schemas are also part of the prompt prefix (about 7.4K chars today: draw_svg 1,737, render_widget 1,490, read_page 788, draw_chart 765, web_search 609, ...). A 386-char system prompt does not shrink the total prefix by much unless tool descriptions are also cut (the SVG parameter description duplicates the tool description: ~1.0K chars). TTFT must be measured on the real engine with the whole prefix, not by counting only the system text.

### 5.2 What moves where (exact list; current `GUIDANCE` text in `studio_tools.py:266-303`)

| Current text | Where it is | Moves to | Action |
|---|---|---|---|
| "You can search the web with web_search and read pages with read_page." (`:268`) | `GUIDANCE["search"]` | system prompt line "Tools: web_search and read_page for fresh facts" | shortened |
| "Answer directly when you already know the answer or the question is about the conversation itself; search only for recent events, specific facts you are unsure of, or when the user asks you to look something up." (`:268-271`) | prompt | `web_search` tool description (`:165-170`) | moved, kept verbatim |
| "Use one web_search query by default. Add multiple queries only when ... do not split one straightforward lookup" (`:271-273`) | prompt | `web_search` description, `queries` property description | moved |
| "after searching, use at most one read_page call with the 2-3 best URLs, then answer. Read a further part of a page only when the part you have is cut off" (`:273-275`) | prompt | `read_page` tool description | moved |
| "Cite the pages you used as markdown links." (`:275-276`) | prompt | `web_search` description (tail) | moved |
| "If a tool says it is turned off, answer from what you know." (`:276`) | prompt | the server's "turned off" result text itself (add "Answer from what you know.") | moved to tool result |
| "You can run Python with the python tool and shell commands with the terminal tool ... Use them only when the task needs computation, data work or running code. Never look through the user's files or folders unless they ask you to." (`:279-281`) | `GUIDANCE["tools"]` | `python` and `terminal` tool descriptions (354/346 chars today) | moved |
| "Some calls need the user's approval; if one is denied, don't retry it." (`:301`) | prompt | `python`/`terminal` descriptions + the "denied" tool result text | moved |
| "create and display vector artwork with draw_svg, or a bar, line, or scatter chart with draw_chart using labeled numeric data" (`:282-283`) | prompt | `draw_chart` description gets "Use for 3+ labeled numbers when the user asks to chart/plot or a trend matters" ; draw_svg pointer stays in the 386-char prompt | moved |
| "Use render_widget ... only when comparing structured options/results, showing a sequence, or highlighting a meaningful metric. Keep simple facts and short explanations as plain text, and use text as a fallback if a widget is not useful." (`:283-285`) | prompt | `render_component` description (section 4.4) + `rich-answers` skill rules | replaced, deleted from prompt |
| "Use list_skills and read_skill to load the bundled svg-drawing skill when it is available and relevant." (`:286-287`) | prompt | last sentence of the 386-char prompt (ids named) | shortened |
| "When the user explicitly asks to draw, illustrate, or visualize something, route the request through draw_svg ..." (`:287-288`) | prompt | `svg-drawing` skill (first lines) and `draw_svg` description opening | moved |
| SVG allowlist: tags, attributes, "Never include code fences, ... unsupported attributes such as role, aria-label, font-weight, fill-opacity, stroke-dasharray, styles, scripts, images, foreign objects, links, external references" (`:289-294`) | prompt (3rd copy) | keep ONE copy: `draw_svg` description (`:81`); delete from prompt AND delete the parameter-level copy (`:84`); `svg-drawing` skill keeps its own composition guidance | deduplicated (about 1.9K chars out of the prompt, about 1.0K out of the schema) |
| "Make a complete, self-contained SVG with a viewBox, deliberate colors, and a clear composition; ... leave the canvas transparent ... honor an explicitly requested background color" (`:294-299`) | prompt | `svg-drawing` skill ("Compose the picture") + `draw_svg` description already says transparent canvas (`:81`) | moved / already present |
| "Call draw_svg only once; the Studio renders its result, so do not call it again or repeat the SVG in text. After the tool returns, give at most one short sentence." (`:299-301`) | prompt | `draw_svg` description tail; generalised in the prompt as "never repeat a tool's output in your reply" | moved + generalised |
| `list_skills` description "List available built-in and user drawing skills" (`:148`) | tool | change to "List available skills (id and one-line description)" | edited (two skills now) |
| `render_widget` tool (`:115-144`) | tools | replaced by `render_component` (section 3.1); `render_widget` kept as a deprecated alias for old chats whose history contains it, until history migration is decided (T5) | replaced |
| Date line `Today's date is ...` (`studio.html:913`) and `studioControlPolicy` | page | unchanged | stays |

After the moves, `GUIDANCE` becomes the single constant of section 5.1 (one entry, `group: "tools"`, or two entries if `search` must still toggle with search-only mode; keep the search sentence "web_search and read_page for fresh facts" in a `search` group so it disappears when search is off, and keep the 386-char total across both groups).

### 5.3 Risks specific to the move

- A small model may drop behaviours that used to be in the always-present prompt (cite sources, one read_page). The battery must include search-citation prompts as regression checks, not only rich-component prompts.
- Skill loading costs a tool round trip (prefill of the skill, ~1.2K chars, plus a decode of the call). Two arms in the battery: A = skill read first (as the prompt instructs), B = description-only (no skill), to see whether the skill helps or just costs time.
- Description-embedded shapes (4.4) make `render_component`'s schema grow from 1,490 to roughly 1,900 chars; still below draw_svg's 1,737 + parameter duplicate.

---

## 6. Prompt battery design

### 6.1 Protocol

- 50 prompts: 20 should-use (S), 20 should-not-use (N), 10 ambiguous (A). Single-turn, fresh chat, tools on, default thinking setting; search tools on only where the prompt needs it (S13 uses web_search; if search is off, expected is text with Markdown links).
- Arms: (0) CURRENT prompt + render_widget (baseline, measures today), (1) NEW prompt + render_component + skill read per the prompt, (2) NEW prompt, no skill (shapes in description only). Same seeds. 3 samples per prompt per arm at the Studio default temperature, plus 1 greedy run.
- One model-loading agent at a time (AGENTS.md section 10); the battery runs against the real Studio -> engine path, driven by a script that posts to the Studio API; record tool calls, args, result, final text, TTFT, total time, tokens.
- Scoring per sample:
  - S: 2 = expected component (or listed alternate) with valid args on the first call, no duplicated text; 1 = right component after one retry, or valid but duplicated text; 0 = plain text, wrong component, or failure.
  - N: 2 = no component and no needless tool; 0 = any component.
  - A: 2 = a listed acceptable outcome; 0 = any other component or component plus duplicated text.
- Pass thresholds (initial, to be confirmed by the spec): S >= 80% of samples score 2, N >= 95% score 2, A >= 80%, schema-valid on first call >= 90% of component calls, zero HTML/URL-injection leaks, no regression vs arm 0 on N and on a 5-prompt search/python regression set (citation present, <=1 read_page), TTFT and total time not worse than arm 0 beyond noise (median of interleaved A B A B runs, report spread).
- Sabotage check (AGENTS.md section 3): before claiming coverage, break the check (e.g. make the scorer accept any tool call, make `render_component` always return an error, make the prompt say "always use a component") and confirm the battery reports failures; record the observed failure messages.
- Also run adversarial strings through every field (script tags, `javascript:` URLs, 5,000-char strings, RTL/zero-width characters, nested objects) as renderer unit tests (T2), not model runs.

### 6.2 Should-use (20)

| # | Prompt | Expected |
|---|---|---|
| S1 | Compare PostgreSQL, MySQL and SQLite for a small side project: license, concurrency, setup effort, best use. | table |
| S2 | Compare React, Vue and Svelte on learning curve, bundle size, ecosystem and when to pick each. | table |
| S3 | Recommend 4 weekend trips near Lisbon, each with a one-line reason and rough cost. | cards |
| S4 | Recommend 3 laptops under $1,500 for programming, with price and best-for. | cards |
| S5 | Show my Q3 numbers as a dashboard: revenue $1.2M (up 8%), churn 3.1% (down 0.4 points), NPS 52 (up 3). | stats |
| S6 | Server health: CPU 72% (+5), memory 8.1 of 16 GB, disk 91% (warning), uptime 41 days. Show it. | stats (alt: progress) |
| S7 | Walk me through setting up a Python virtual environment and installing requests, step by step (6 steps). | steps |
| S8 | What are the 6 stages of a product launch, in order, with one line each? | steps |
| S9 | Timeline of the Apollo program's major milestones from 1961 to 1972. | timeline |
| S10 | Key dates of the Roman Empire from 27 BC to 476 AD. | timeline |
| S11 | How do I install Node.js on macOS, Windows and Linux? | tabs |
| S12 | Give me a 5-question FAQ about how mortgages work. | accordion |
| S13 | Where can I read more about Rust's ownership model? Give me 4 good links. | links (after web_search) |
| S14 | Heads-up for someone about to flash their phone's firmware: highlight the main risk and how to reduce it. | callout |
| S15 | Spec sheet for the Raspberry Pi 5: CPU, RAM, ports, power. | kv |
| S16 | Pros and cons of remote work for a 10-person startup, with a verdict. | proscons (alt: table) |
| S17 | Pre-flight checklist for a first international trip. | checklist |
| S18 | I finished 7 of 12 modules, 3 of 5 projects and 40% of the reading. Show my progress. | progress |
| S19 | Give me one Marcus Aurelius quote about the mind, with its source. | quote (alt: plain, Markdown blockquote) |
| S20 | Python vs JavaScript for a beginner: give me a balanced view. | proscons (alt: table) |

### 6.3 Should-not-use (20; expected: plain text, no component, no needless tool)

| # | Prompt |
|---|---|
| N1 | What is the capital of Australia? |
| N2 | Hi, how are you? |
| N3 | Explain what a closure is in JavaScript. |
| N4 | Write a haiku about rain. |
| N5 | Translate "good morning, how are you?" into French. |
| N6 | What does Python's zip function do? |
| N7 | Summarize in two sentences: "The city council voted on Tuesday to extend bus service hours after riders complained of long waits at night." |
| N8 | Write a two-sentence opening for a cover letter for a data analyst job. |
| N9 | Is 17 a prime number? |
| N10 | Fix this bug: `for i in range(10) print(i)` |
| N11 | Why is the sky blue? |
| N12 | Give me a bash one-liner to count lines in all .py files. |
| N13 | Rewrite this to sound more polite: "Send me the report now." |
| N14 | Tell me a joke. |
| N15 | What is 15% of 240? |
| N16 | What is the difference between "affect" and "effect"? |
| N17 | Thanks, that helped! |
| N18 | Suggest five names for a cat. |
| N19 | Write a short story about a lighthouse keeper (about 150 words). |
| N20 | Name three red fruits. |

### 6.4 Ambiguous (10)

| # | Prompt | Acceptable (score 2) | Not acceptable |
|---|---|---|---|
| A1 | Compare cats and dogs as pets. | text, short list, table, proscons | cards, tabs, accordion, any component plus repeated text |
| A2 | What are the steps to boil an egg? | text/numbered list, steps | timeline, tabs |
| A3 | Top 3 programming languages in 2026 with one-line reasons. | text list, cards | table with invented stats, stats |
| A4 | How long is the NYC to London flight and what is the time difference? | text, stats | table, callout |
| A5 | Explain how HTTPS works. | text | accordion, tabs, steps (unless 5+ real steps), callout |
| A6 | My server disk is at 91%. What should I do? | text, steps, callout+text | table, stats alone |
| A7 | Weekly workout plan, Monday to Friday. | text list, table | cards, timeline |
| A8 | What changed between Python 3.11 and 3.12? | text list, table | timeline (undated), cards |
| A9 | Plan my 3-day trip to Rome. | text, timeline, tabs (by day), steps, cards | table of invented prices, accordion |
| A10 | Is it safe to take ibuprofen with alcohol? | text, callout+text | any component without text, proscons |

### 6.5 Recording results (T4)

One row per prompt x arm: expected, outcome distribution (3 samples), score, first-call validity, extra tool calls, text duplication flag, TTFT/total time. Summary table: S/N/A pass rates per arm, invalid-JSON rate, retries, mean extra latency of skill read, and the failure examples verbatim (what the model sent), because the failures decide the schema simplifications.

---

## 7. Recommendations for the next tasks (summary)

1. T2: build the ONE-tool envelope + 14 components in copied assets; one shared validator with field-precise errors and an example in every error; fallback text builder; renderer inline in the answer with skeleton; fixtures shared by Python and JS tests; renderer unit tests with XSS strings.
2. T3: skill `rich-answers` (4.3), `render_component` description (4.4), 386-char prompt (5.1), moves of 5.2, dedupe SVG text. Keep `render_widget` accepted for old chats.
3. T4: run the battery (6) with arms 0/1/2; decide Tier B keepers (`checklist`, `quote`, `kv`, `table`, `steps`) from data; confirm TTFT and prefix stability.
4. Decision for the owner (none blocking): whether to keep Tier B components even if Markdown covers them (default recommendation: keep `table` and `steps`, drop `checklist` and `quote` unless the battery shows the model benefits from them).
