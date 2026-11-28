# Assistant-invoked interactive widgets in Inkling Studio

## Goal

Research ChatGPT's current tool-linked UI component approach, then add a safe, on-brand way for Inkling to show small interactive components inside the existing Studio conversation. The model should choose a component only when it materially improves understanding or action; ordinary questions should stay in normal chat.

## Non-goals / restrictions

- Do not change the original `~/.kaplumba/bin/splash-studio` launcher, port 3000 UI, model weights, sampler, KV, or inference service.
- Do not render arbitrary model-supplied HTML, JavaScript, CSS, external scripts, or remote iframes.
- Keep components opt-in by model tool call and preserve a useful text-only answer/fallback.
- Match the existing Studio theme, typography, spacing, accessibility, and responsive layout.
- Prefer the existing dependency-free HTML page; do not add a React/npm build pipeline unless research proves a concrete requirement that cannot be met with the current harness.
- Use small, explicit component schemas and validate all model-provided values before rendering.
- One model process only; widget rendering tests must not start a second model.

## Requirements

1. Research official OpenAI ChatGPT UI-component/App guidance and the open MCP Apps UI protocol. Record the current tool-to-UI linking mechanism, host bridge, sandbox expectations, component library role, display modes, and guidance for when not to show UI. Include direct official-source links and a recommendation for this dependency-free local Studio harness.
2. Before implementation, amend this spec and plan with the research-based design and close the open question below.
3. Implement an assistant-callable, validated widget mechanism using a small allowlist of useful components such as charts, metric cards, comparisons, and timelines. Keep the model-facing schema understandable and bounded.
4. Render widgets inline in Studio using its existing visual style. Widget payloads must be data, not executable markup. Keep them accessible, responsive, and usable with the current theme.
5. Update the tool/system instructions so the model uses a widget only when a chart, comparison, timeline, or focused interaction adds clear value. Do not use a widget for a simple factual response, short explanation, or when plain text is clearer.
6. Test valid and malformed widget calls, empty and boundary data, XSS-like strings, responsive layout, dark/light themes, screenshot output, and text-only fallback. Confirm ordinary text chat does not call the widget tool unnecessarily.

## Acceptance criteria

- A research report compares current official OpenAI UI guidance with MCP Apps and gives a specific implementation recommendation for this harness.
- A model-visible tool can request a bounded component; Studio renders it inline in the same visual language as the rest of the chat.
- Malicious strings remain text and cannot execute markup or scripts.
- A graph, comparison, metric card, and timeline render correctly when relevant; a simple fact request returns normal text without a widget call.
- Screenshots show the inline widget in dark and light themes and on a narrow viewport.
- The existing chat flow remains healthy on port 18821 with no second model process and port 3000 still stopped.

## Open questions

- Research must determine whether a local allowlisted component renderer should adopt the MCP Apps resource/bridge protocol, or whether the protocol is unnecessary for this single-page harness. Close this in the spec before implementation.
