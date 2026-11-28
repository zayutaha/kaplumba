# Technical plan

## Research phase

Read the official OpenAI Apps SDK UI/resource documentation and the official MCP Apps extension/bridge specification. Record:

- how tools advertise a UI resource and when the host renders it;
- how the iframe gets tool arguments/results and calls tools/follow-up messages;
- sandbox/CSP and accessibility/display guidance;
- what `@openai/apps-sdk-ui` supplies and whether it is tied to ChatGPT's host;
- which parts apply to a local model + custom Studio host.

Do not implement until the report is reviewed and the open question in `spec.md` is closed by an amended plan/spec.

## Candidate implementation (pending research)

Likely UI tool call flow:

```text
model -> render_widget(component, bounded data) -> host validates JSON -> Studio allowlisted renderer -> inline card
```

The UI should build DOM nodes and SVG with safe text APIs, not insert arbitrary HTML. Candidate components include a chart, comparison, metric card, and timeline. Use the existing `studio_tools.py` schema/tool loop and `studio.html` component host; preserve ordinary text fallback. If research suggests MCP Apps semantics are useful, implement only the subset the harness can support and document deviations rather than adding unused server protocol machinery.

## File touchpoints

- External `~/.kaplumba/bin/stack-s93/root/server/studio_tools.py`: model-facing widget schema, validation/normalization, system guidance.
- External `~/.kaplumba/bin/stack-s93/root/server/studio.html`: inline component rendering, safe event handling, theme/responsive behavior.
- `spec/inkling-chat-widgets/implementation_notes.md`: research links, test commands, decisions and screenshots.

## Risks and fallbacks

- ChatGPT's component library may rely on host styling or React APIs not available in the current harness. Prefer its visual principles and protocol boundaries over adding a heavy dependency.
- Model output can be malformed or adversarial. Reject unknown component types and bounds; render every string as text; provide concise tool errors.
- Model may overuse UI. Give explicit relevance rules in the tool description/system guidance and test ordinary chat.

## Requirement-to-task mapping

| Requirement | Task |
|---|---|
| 1 Research | T1 |
| 2 Close design question | T2 |
| 3–5 Widget schema, renderer, guidance | T3 |
| 6 Browser/security/UX validation | T4 |
