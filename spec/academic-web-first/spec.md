# Academic answers use sources first

## Goal

For academic questions in Studio, have the model search the web before answering, read pages that contain the answer and its method, then explain the sourced answer clearly with the needed steps. This should keep academic answers grounded in references and avoid independently deriving a solution from memory.

## Non-goals / restrictions

- Do not change model weights, inference settings, or cache behavior.
- Do not change when non-academic questions use web search.
- Preserve the existing Search toggle as the user's control over web access.
- Keep the system prompt fixed between turns; do not add per-turn dates or state.
- Do not invent steps that the read sources do not support.

## Requirements

1. Academic questions, including factual questions, explanations, derivations, and exercises, direct the model to use `web_search` before answering whenever Search is enabled.
2. The model reads relevant search-result pages and keeps searching/reading when needed until a source supports the answer and requested method or steps.
3. The response explains the sourced steps in clear Markdown, answers directly, and cites the pages it read.
4. The model does not solve academic exercises independently from memory or present unsupported steps as sourced.
5. Existing direct-answer behavior for non-academic questions and existing component guidance remain intact.
6. If Search is disabled, existing Studio policy remains authoritative and the model must not pretend it searched.

## Acceptance criteria

- The static system guidance contains the academic search-first and sourced-explanation route.
- The web-research skill has no rule that blocks continuing to read/search for academic steps.
- The prompt and skill changes are deployed to the live Studio with a backup of the replaced files.
- Source checks pass, and the live gateway serves the revised `/studio/tools` system guidance after restart.

## Open questions

- None. The user selected all academic questions and requested continued searching until steps are sourced. The existing Search toggle remains unchanged.
