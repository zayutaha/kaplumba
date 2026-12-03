# Plan

- Keep model-facing schemas stable across turns. Expose the mode in Studio's browser adapter and bind the first tool round's model choice before executing any calls. An optional clarification tool argument becomes a question in the chat without querying any provider. Store the request and pending clarification with its chat messages. Keep deep instructions at the current turn, outside the shared prefix. Requirements 1–2.
- Use the existing gateway for DuckDuckGo and the browser for the public MediaWiki Action API. Expose source labels, retain usable results on partial failure, and avoid external calls before tool approval. Deep Search permits up to two search and two page-read batches (four queries or pages each). Requirements 2–3.
- Reduce repeated built-in formatting and tool guidance in the assembled prompt. Keep custom guidance intact and cover prior formatting, source and display contracts in regression checks. Compare prompt tokens against the current build. Requirement 4.
- Test in the tracked Studio copy, then update the deployed HTML after backing it up. Verify that the installed Splash Studio launcher uses the same gateway root and that each running Splash Studio gateway serves the updated build. Run the same checks against the served build. Provider checks can use mocks for deterministic errors and the public endpoint for connectivity.

## Model-selected mode amendment

Remove the Deep Search phrase check. The model selects deep through the existing tool schema in its first tool round, or asks for clarification in its initial answer. A clarification reply carries the existing pending state to the model. Preserve the provider gate across later tool rounds, stable shared instructions across requests, spend limits and permissions. Re-run the live Firefox fixture with both a misspelling and an intent-only research request.
