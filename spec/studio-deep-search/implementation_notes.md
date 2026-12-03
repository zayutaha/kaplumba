# Implementation notes

- The active gateway on port 18821 serves Studio from ~/.kaplumba/bin/stack-s93/root/server/. The tracked implementation is spec/studio-rich-components/work/studio.html. The deployed HTML additionally has an inline-math CSS fix, which must be preserved at deployment.
- The existing reader returns JSON for application/json. A read-only curl against the public MediaWiki REST endpoint returned results without a key. Reference: https://www.mediawiki.org/wiki/API:REST_API/Reference/en.
- The browser adapter keeps the engine and Python gateway unchanged. This also keeps the ordinary DuckDuckGo tool path available to existing gateway callers.
