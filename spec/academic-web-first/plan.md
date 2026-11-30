# Plan

## Architecture and data flow

Studio receives its fixed tool guidance from `studio_tools.py` through `/studio/tools`; the browser adds that text to the conversation system prompt. The `search` guidance is included when the web-search tool group is offered. It will explicitly recognize direct academic requests such as “solve this,” search and read sources first, and explain supported steps. Search availability remains controlled by the existing Search toggle.

Before setting the read size, a research worker will examine a stratified sample of public school and college Q&A pages across subjects and sites. It will count page-prefix tokens with the active Inkling tokenizer through the end of the complete answer/steps, without retaining copied solution text. The selected cap targets at least 90% full-answer coverage in the sample overall and a majority of sites. This is empirical coverage, not a universal guarantee.

The `read_page` implementation will enforce the token cap on the page text returned to the model. Multi-URL reads apply the cap independently to each page. Existing `start` continuation and further search/page calls remain available, so the model can retrieve the next chunk when the answer lies beyond the first excerpt.

## File touchpoints

- `spec/studio-rich-components/work/studio_tools.py`: `GUIDANCE["search"]` supplies the fixed system-prompt text.
- `spec/studio-rich-components/work/system_prompt_short.txt`: canonical readable copy of the assembled prompt.
- `spec/studio-rich-components/work/skills/web-research/SKILL.md`: query/read/citation behavior and academic route.
- `spec/studio-rich-components/work/studio_tools.py`: `PAGE_LIMIT`, `MULTI_PAGE_LIMIT`, and `fetch` currently cap characters; they must be changed to enforce the researched token cap for every page returned.
- `spec/academic-web-first/evidence/`: research report and compact page-sample metadata, with no copied answer bodies.
- Live copies under `~/.kaplumba/bin/stack-s93/root/server/`: deployed after a timestamped backup; restart the Studio manager/gateway so the new prompt is served.

## Sequencing

1. T1–T2: first source-first prompt/skill and baseline deployment are already complete.
2. T3: research a diverse Q&A page sample and report complete-answer token distributions; do not modify product code.
3. T4: implement exact per-page token clipping and update prompt/skill to use the measured cap and recognize “solve this.”
4. T5: back up live copies, deploy the final cap/prompt/skill, restart the managed Studio, and verify the tool/prompt behavior.

## Risks and fallbacks

- Search may be disabled by the user's existing toggle. Preserve that policy; the model must not claim it searched in that case.
- Search results may not contain a complete derivation. Continue searching/reading; if no source supports the requested steps, say that rather than inventing them.
- Tokenization can vary with symbols, equations, and site formatting. Count using Inkling's actual tokenizer and preserve counts plus coverage by site/subject. If output clipping at the tokenizer boundary cannot preserve exact byte offsets, choose a safe boundary and validate continuation offsets.
- Restarting the manager reloads the model as well as the gateway; do this only when no request is active. The browser stays open and the existing backend lock remains the serialization mechanism.

## Requirement-to-task mapping

- R1–R6 → T1 and T4.
- R7–R8 → T3.
- R9–R10 → T4.
- R6 and deployment acceptance → T2 and T5.
