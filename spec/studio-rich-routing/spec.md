# Studio rich answer routing

## Goal

Use ordinary Markdown for question lists and worked solutions. Read rich-answers only when the user requests a visual or rich component, or when a substantial structured dataset or complex relationship materially benefits from one.

## Restrictions

Keep the component catalog, renderer, and other skills available. Preserve any explicit format request, including plain text and standard Markdown tables. No new hardware, model loads, or live edits by the worker.

## Requirements and acceptance

1. The system prompt, component tool description, and skill agree on the same routing rule. A long list, routine steps, or equations alone do not trigger skill discovery or a component.
2. Explicit charts and diagrams, substantial statistical data, and genuinely complex structured material remain eligible. When unsure, use Markdown.
3. Verify the original question-list and worked-solution cases, plus a dense-data and explicit-visual control, through the Studio route where available. Score tool reads and renders separately.

## Open questions

None. Judge rich presentation by its effect on readability, without a fixed list length threshold.
