# Studio Deep Search

## Goal

Let a user request broader, cited web research by saying “deep search”. Improve coverage without slowing ordinary lookups or changing the separate Quick answer feature.

## Restrictions

- Keep the existing engine, model, search gateway and Quick answer behavior for ordinary turns.
- Preserve the user's custom system prompt and current tool permission controls. Use one loaded model.
- Do not add Python product code or require an API key.

## Requirements

1. An explicit “deep search” command authorizes research for one request, even with Search off. Ask one short clarification only if it materially changes scope. Continue Deep Search on its reply and return to normal after the answer. Allow cancellation.
2. Expose quick and deep modes in the model-facing find_urls tool. Studio selects the effective mode. Ordinary turns use DuckDuckGo only. Deep Search adds Wikipedia for background and terminology. Continue when one provider fails and report the reduced coverage.
3. Deep Search covers distinct angles, reads several relevant pages, follows up on missing or conflicting evidence, and cites read sources. Bound the extra calls.
4. Shorten the built-in model instructions while retaining math, academic, citation, display and tool behavior. Preserve the stable cache prefix across mode changes.

## Acceptance criteria

Exercise routing, clarification, cancellation, permission checks, provider degradation and ordinary tool compatibility with deterministic tests. Verify prompt size and representative answers before and after using the running Studio model where available. Test that a failed provider does not discard the other provider's results.

## Open questions

None.
