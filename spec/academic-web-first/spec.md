# Academic answers use sources first

## Goal

For academic questions in Studio, including a direct request to “solve this,” have the model search the web before answering, read pages that contain the answer and its method, then explain the sourced answer clearly with the needed steps. Measure complete question-and-solution lengths across school and college answer pages, and set an empirically chosen per-page token cap that keeps reads small while covering most sampled pages.

## Non-goals / restrictions

- Keep model weights and the normal inference path. Apply a per-round thinking budget only on the fast route.
- Do not change when non-academic questions use web search.
- Preserve the Search toggle for ordinary web searches; academic questions are an automatic exception so they can be sourced without a manual toggle.
- Do not claim that a sampled limit is guaranteed for every site or every page; keep continuation reads available.
- Keep the system prompt fixed between turns; do not add per-turn dates or state.
- Do not invent steps that the read sources do not support.

## Requirements

1. Academic questions, including factual questions, explanations, derivations, and exercises, direct the model to use `web_search` before answering, even when the Search toggle is off.
2. The model reads relevant search-result pages and keeps searching/reading when needed until a source supports the answer and requested method or steps.
3. The response explains the sourced steps in clear Markdown, answers directly, and cites the pages it read.
4. The model does not solve academic exercises independently from memory or present unsupported steps as sourced.
5. Existing direct-answer behavior for non-academic questions and existing component guidance remain intact.
6. If Search is disabled, the prompt prohibits ordinary web searches. Academic search remains available automatically, and the model must not claim it searched unless it called the tool.
7. Research at least 60 publicly accessible question-and-answer pages across at least 10 sites, including school and college levels and at least five subject families; record URLs, level, subject, answer/steps coverage, and exact Inkling tokenizer count through the complete solution without storing copied answer text.
8. Choose the smallest per-page token cap that includes a complete question, answer, and requested steps on at least 90% of sampled pages overall and on a majority of sampled sites. Use a cap of 1,000 tokens only if the sample supports it; otherwise report and use the measured threshold.
9. Enforce the chosen cap in `read_page` output for both single-page and multi-page reads. The cap is per page excerpt; additional chunks and sources remain available until the model has enough sourced material.
10. The system guidance explicitly recognizes academic prompts phrased as “solve this” or equivalent; it instructs the model to search first, read only the capped excerpts, continue as needed, and explain the sourced steps. No special user phrasing is required.
11. Quick answer is an opt-in composer pill, off by default. On the Inkling installation with the budget-aware template, it requests a 32-token reasoning budget per round while keeping the selected effort stable. With the pill off, every turn uses the normal effort control, including academic questions and standalone image uploads. Turning the pill on also opts into source-first replies.
12. With Search off, the model-visible per-turn policy permits and requires `web_search`/`read_page` for academic questions and forbids them for ordinary requests. The call gate must not rely on a brittle keyword list to decide whether a question is academic.
13. The page refreshes server-provided tool guidance before sending a user turn, so changes to the system guidance take effect in an already-open Studio tab without requiring a model switch.

## Acceptance criteria

- The static system guidance contains the academic search-first and sourced-explanation route.
- The web-research skill has no rule that blocks continuing to read/search for academic steps.
- The prompt and skill changes are deployed to the live Studio with a backup of the replaced files.
- Source checks pass, and the live gateway serves the revised `/studio/tools` system guidance after restart.
- Research evidence meets R7 and the selected cap meets R8; the live `read_page` tool never returns more than that many model tokens of page content per page.
- A fresh academic problem phrased only as “solve this” calls web search and reads source material before answering; its answer explains the sourced steps and cites them.
- The same request uses the selected effort with Quick answer off and the reasoning budget with it on. The pill persists its setting and is hidden for models without the installed budget-aware template.
- With Search off, an academic solve request still searches and reads sources; a non-academic request answers without searching.
- After restarting the gateway with updated tool guidance, the still-open Studio page uses that guidance on its next message.

## Open questions

- None. The user selected school and college pages across subjects, a per-page cap, and continued reading when needed. “Most” is operationalized as 90% of sampled pages overall and a majority of sampled sites. Academic search bypasses the Search toggle; other web searches continue to honor it.

Explicit lookup requests such as “search it and show ans” must read and cite relevant web sources, including when the question is attached as an image. Studio keeps the offered schemas stable and rejects code execution for those turns. If sources do not support a complete answer, the model should say what it could verify.

Quick answer also opts into source-first replies. Prepend turn guidance to search, read a matching result, and quickly explain the sourced answer. If no result supports the answer, report that. Apply the same code execution guard to Quick answer turns.

Quick answer, Search, and Tools toggles must not initiate a completion or change the cached prefix of prior turns. Quick answer should keep the selected effort line and tool schemas stable, while retaining its separate thinking budget and source-only execution guard. Attachment prefill must retain a common prefix through the attachment when changing these toggles before sending.
