# Technical plan

## Research findings and design decision

Read the official OpenAI Apps SDK UI/resource documentation and the official MCP Apps extension/bridge specification. Record:

- how tools advertise a UI resource and when the host renders it;
- how the iframe gets tool arguments/results and calls tools/follow-up messages;
- sandbox/CSP and accessibility/display guidance;
- what `@openai/apps-sdk-ui` supplies and whether it is tied to ChatGPT's host;
- which parts apply to a local model + custom Studio host.

The source-linked findings are in `research_report.md` (official OpenAI docs and official MCP Apps docs, accessed 2026-11-28). MCP Apps associates a tool with a declared `ui://` HTML resource and renders that resource in a sandboxed iframe. The host and view communicate with JSON-RPC over `postMessage`; `@openai/apps-sdk-ui` is an optional host-styled component library, not the protocol. OpenAI recommends starting inline, using UI only when it helps, separating data tools from render tools, and keeping text fallback.

**Decision:** do not adopt MCP Apps resource negotiation/iframe/bridge for this single-page, local-model harness. Do not add `@openai/apps-sdk-ui` or React. Adopt the protocol's key boundary: tools return bounded data; the host owns presentation. Studio renders a fixed allowlist of native, on-brand components from JSON and never accepts model-authored markup.

## Implementation

Likely UI tool call flow:

```text
model -> render_widget(component, bounded data) -> server validates JSON -> Studio allowlisted DOM renderer -> inline card
```

The model-callable tool supports `metric`, `comparison`, and `timeline`. The existing `draw_chart` tool handles bar, line, and scatter charts. Tool responses carry validated structured JSON; the page builds DOM nodes with safe text APIs and only allowlisted SVG for chart visuals. Preserve ordinary text fallback. The tool description says to use a widget only when it adds clear value; simple answers remain plain text.

## File touchpoints

- T3a worker owns external `studio_tools.py`: `render_widget` schema, validation/normalization, concise model guidance. It does not edit the page.
- T3b worker owns external `studio.html`: inline component rendering, safe event handling, theme/responsive behavior. It starts only after T1b is complete.
- T3c coordinator follow-up owns `studio.html`'s SVG sanitizer: permit only the exact standard SVG namespace URI while continuing to reject other URL-valued attributes, then verify charts display in the Studio image preview.
- `spec/inkling-chat-widgets/implementation_notes.md`: research links, test commands, decisions and screenshots.

## Risks and fallbacks

- ChatGPT's component library relies on styling and build dependencies not present in the current harness. Use the documented presentation and accessibility principles without adding a build dependency.
- Model output can be malformed or adversarial. Reject unknown component types and bounds; render every string as text; provide concise tool errors.
- Model may overuse UI. Give explicit relevance rules in the tool description/system guidance and test ordinary chat.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 Research | T1 |
| 2 Close design question | T2 |
| 3–5 Widget schema, renderer, guidance | T3 |
| Existing chart remains visible through the SVG sanitizer without allowing remote references | T3c |
| 6 Browser/security/UX validation | T4 |
