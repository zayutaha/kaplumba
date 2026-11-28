# Inkling Studio chat widgets: research report

Accessed 2026-11-28 (Asia/Kolkata). Sources below are official OpenAI developer documentation and official Model Context Protocol documentation/specification. The Studio comparison is based on the supplied local spec/plan: one local HTML page, dependency-free, local model tool loop, and no external ChatGPT host.

## T1 questions and findings

### How are tools linked to UI resources, and when does the host render them?

In MCP Apps, the server serves a predeclared HTML resource under a `ui://` URI (MIME type `text/html;profile=mcp-app`). A tool links to it through `_meta.ui.resourceUri`. A host that negotiated the `io.modelcontextprotocol/ui` extension can fetch and render that resource for the associated tool result. The OpenAI guide says new integrations should use this shared field; `_meta["openai/outputTemplate"]` is a compatibility alias. The OpenAI guide also recommends separating data/fetch tools from a final render tool, so the model decides whether visual presentation helps before invoking the tool that carries UI.

Sources: [OpenAI: Add UI to your MCP server](https://developers.openai.com/plugins/build/chatgpt-ui) (tool/resource linkage, data-first vs render tools); [MCP Apps specification, 2026-01-26](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx) (UI resource and metadata conventions); [MCP Apps overview](https://modelcontextprotocol.io/docs/extensions/apps/overview).

### How does the iframe receive arguments/results and communicate with the host?

The host and component communicate over JSON-RPC 2.0 using `postMessage`. Lifecycle notifications deliver tool input and tool result; app-to-host requests cover capabilities such as calling tools, sending a user message, or opening a link. The host owns capability negotiation and decides which requests are permitted. OpenAI documents `window.openai` aliases for some of these features, but recommends shared MCP Apps fields/methods for portable new UI.

Sources: [OpenAI: Add UI to your MCP server](https://developers.openai.com/plugins/build/chatgpt-ui) (shared bridge and compatibility aliases); [MCP Apps specification](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx) (JSON-RPC bridge and notifications); [MCP Apps overview](https://modelcontextprotocol.io/docs/extensions/apps/overview) (host-mediated communication).

### What sandbox and security expectations apply?

MCP Apps HTML is rendered in a sandboxed iframe, isolated from host DOM, cookies, local storage, and parent navigation. Cross-boundary messaging is auditable, and the host must validate messages and enforce CSP from resource metadata. This is a host protocol security boundary, not a reason to accept arbitrary model-generated HTML: the UI resource is server-authored/predeclared, while tool arguments/results are data. For this local page, use a fixed renderer and strict schema validation; create DOM with safe text APIs and SVG elements/attributes from explicit allowlists. Do not pass model strings to `innerHTML`, compile/eval code, or construct arbitrary URLs.

Sources: [MCP Apps overview: security model](https://modelcontextprotocol.io/docs/extensions/apps/overview); [MCP Apps specification: security considerations](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx); [OpenAI UI implementation guide](https://developers.openai.com/plugins/build/chatgpt-ui) (host and widget boundary).

### What does `@openai/apps-sdk-ui` supply, and does it fit this harness?

OpenAI describes `@openai/apps-sdk-ui` as an optional component library: ready-made buttons, cards, inputs, layout primitives, styling foundations, Tailwind-based tokens, and accessible components aligned with ChatGPT's container. It speeds up building a ChatGPT-native app; it is not the tool/resource protocol and is not required to use MCP Apps. The docs do not claim it is a standalone dependency-free vanilla-JS renderer. Its ChatGPT-specific visual system also does not directly match the local Studio theme. Adding it would add a package/build dependency without solving the core security requirement (fixed schema and safe rendering).

Sources: [OpenAI: Add UI to your MCP server](https://developers.openai.com/plugins/build/chatgpt-ui) (optional library role); [OpenAI UI guidelines](https://developers.openai.com/plugins/concepts/ui-guidelines) (design tokens, components, optional status); [OpenAI Apps SDK UI package documentation](https://openai.github.io/apps-sdk-ui/).

### Which display modes are supported, and which suit Studio?

ChatGPT Apps document inline, fullscreen, and picture-in-picture (PiP). OpenAI recommends starting inline and using the smallest surface that supports the task: focused results and quick interactions fit inline; complex work may need fullscreen; persistent ongoing activity may use PiP. The local harness is a single conversation page with inline cards; it has no host-managed fullscreen/PiP lifecycle. Implement inline only. Charts should remain compact/responsive, and detailed data should keep a text fallback.

Sources: [OpenAI UI guidelines](https://developers.openai.com/plugins/concepts/ui-guidelines); [OpenAI: Add UI to your MCP server](https://developers.openai.com/plugins/build/chatgpt-ui) (presentation selection); [OpenAI: 15 lessons learned building ChatGPT Apps](https://developers.openai.com/blog/15-lessons-building-chatgpt-apps) (mode use cases).

### When should the model avoid UI?

OpenAI guidance frames UI as optional: use a visual surface when it improves the task, keep inline cards focused, and avoid overusing widgets that interrupt conversation. Its tool design guidance recommends separating data retrieval from rendering so the model can decide after seeing the data whether UI adds value. For Inkling, follow the task's explicit policy: ordinary factual answers, short explanations, and cases where plain text is clearer stay text-only. Call a bounded render tool only when a chart, comparison, timeline, or focused interaction materially improves understanding/action.

Sources: [OpenAI UI guidelines](https://developers.openai.com/plugins/concepts/ui-guidelines); [OpenAI: Add UI to your MCP server](https://developers.openai.com/plugins/build/chatgpt-ui) (decoupled data/render pattern); [OpenAI tool use guide](https://developers.openai.com/api/docs/guides/tools) (model chooses among enabled tools, guided by descriptions/instructions).

## Comparison and recommendation

```text
MCP Apps host model: tool -> ui:// resource -> sandboxed iframe <-> JSON-RPC host bridge
Studio local model:  tool call -> validated JSON -> fixed inline DOM/SVG renderer
```

MCP Apps resources and bridge solve cross-process, cross-host UI delivery and mediated interaction. Studio has one local page and an existing tool loop; it does not need negotiated capabilities, a UI resource registry, iframe lifecycle, or a `postMessage` RPC bridge. Import the useful design principles (tool opt-in, structured data, text fallback, explicit capabilities, safe boundary), not the protocol machinery. The protocol becomes appropriate if Studio later needs independently served UI resources or interoperability with MCP hosts.

Recommendation: expose one model-callable `render_widget` tool with a closed discriminator for `chart`, `metric`, `comparison`, and `timeline`; define bounded, type-specific JSON schemas (limits on item/series counts, label/text length, and numeric ranges). Validate on the server before returning accepted structured data. Render using the existing page's inline component host, DOM APIs, and allowlisted SVG construction; treat all labels/descriptions as text. Reject unknown keys/types, malformed or oversized payloads, and non-finite numbers. Always retain the tool's concise textual result for clients/render failures. Keep ordinary chat as the default and invoke the tool only when visuals add clear value.

Do not add `@openai/apps-sdk-ui` to this dependency-free harness: its value is ChatGPT-aligned styling and reusable React-oriented components, while Studio needs its own theme and a small fixed set of shapes. No library is necessary to build these few controls safely. Match local theme tokens and accessibility semantics directly.

This resolves the research decision for T1: the local allowlisted renderer should **not adopt MCP Apps resource/bridge protocol** for this single-page harness. T2 should record that choice in the spec/plan before implementation, as already required by the task workflow.

## Access notes

- Access date: 2026-11-28 (Asia/Kolkata).
- OpenAI docs consulted: UI implementation guide, UI guidelines, component bridge/reference via the guide, Apps SDK UI package docs, app-building lessons, and tool-use guide.
- MCP docs consulted: official `modelcontextprotocol/ext-apps` 2026-01-26 specification and official MCP Apps overview.
- Claims above are summarized from linked pages; no product code, local service, or model was run.
