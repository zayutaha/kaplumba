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

## Follow-up: split display skills

Replace the single rich-answers guide with small guides for data displays, structured reading and action lists, and diagrams. Keep the existing SVG illustration guide for free-form drawings. Encourage automatic use for comparisons, milestones, progress, checklists or playbooks when structure helps. Keep worked answers, question sets, and ordinary prose in Markdown unless the user requests a visual as part of the answer. Honor explicit Markdown formats.

Score ordinary answers on zero display calls. Score positive cases on use of the appropriate guide and valid component without requiring users to ask for a specific UI tool. Sample at low and high effort and use failures to tune the candidate before rollout.
