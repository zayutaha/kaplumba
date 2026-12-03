# Implementation notes

- The active gateway on port 18821 serves Studio from ~/.kaplumba/bin/stack-s93/root/server/. The tracked implementation is spec/studio-rich-components/work/studio.html. The deployed HTML additionally has an inline-math CSS fix, which must be preserved at deployment.
- The gateway Wikipedia lookup did not return within 12 seconds. The browser uses the Wikipedia Action API with origin=* after approval. A read-only curl returned search results and Access-Control-Allow-Origin: * without a key. Reference: https://www.mediawiki.org/wiki/API:Search.
- The browser adapter keeps the engine and Python gateway unchanged. This also keeps the ordinary DuckDuckGo tool path available to existing gateway callers.
- T1 test: node spec/studio-deep-search/test.cjs. Forcing deep mode for all JSON tool calls in a temporary copy gave three provider requests where the ordinary lookup expected one. The tracked implementation passed the assertion.
