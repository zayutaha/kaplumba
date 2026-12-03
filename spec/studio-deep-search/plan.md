# Plan

- Keep model-facing schemas stable across turns. Add the mode in Studio's browser adapter and select the effective mode from explicit user intent, independent of model arguments. Store the request and pending clarification with its chat messages. Keep deep instructions at the current turn, outside the shared prefix. Requirements 1–2.
- Use the existing gateway for DuckDuckGo and the browser for the public MediaWiki Action API. Expose source labels, retain usable results on partial failure, and avoid external calls before tool approval. Deep Search permits up to two search and two page-read batches (four queries or pages each). Requirements 2–3.
- Reduce repeated built-in formatting and tool guidance in the assembled prompt. Keep custom guidance intact and cover prior formatting, source and display contracts in regression checks. Compare prompt tokens against the current build. Requirement 4.
- Test in the tracked Studio copy, then update the deployed HTML after backing it up. Run the same checks against the served build. Provider checks can use mocks for deterministic errors and the public endpoint for connectivity.
