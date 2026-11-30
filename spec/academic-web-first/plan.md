# Plan

## Architecture and data flow

Studio receives its fixed tool guidance from `studio_tools.py` through `/studio/tools`; the browser adds that text to the conversation system prompt. The `search` guidance is included when the web-search tool group is offered. It will explicitly recognize direct academic requests such as “solve this,” search and read sources first, and explain supported steps. The existing Search toggle still controls ordinary web lookups; academic requests are always allowed to search.

Before setting the read size, a research worker will examine a stratified sample of public school and college Q&A pages across subjects and sites. It will count page-prefix tokens with the active Inkling tokenizer through the end of the complete answer/steps, without retaining copied solution text. The selected cap targets at least 90% full-answer coverage in the sample overall and a majority of sites. This is empirical coverage, not a universal guarantee.

The `read_page` implementation will enforce the token cap on the page text returned to the model. Multi-URL reads apply the cap independently to each page. Existing `start` continuation and further search/page calls remain available, so the model can retrieve the next chunk when the answer lies beyond the first excerpt.

The Studio page currently fetches `/studio/tools` only when the model profile is first set; an already-open tab can therefore retain old guidance across a same-model gateway restart. Refresh the fixed tool guidance immediately before each send. Add a lightweight academic-turn classifier for common school/college verbs and cues (including “solve this”) so the request uses `reasoning_effort=minimal` and does not display internal reasoning, while the model still writes a complete concise solution. Keep the user's effort setting for other turns. With Search off, the per-turn instruction says academic source reads are allowed and required and ordinary searches are prohibited. The web-tool call gate must allow this semantic exception without trying to infer academic intent from a brittle keyword list.

## File touchpoints

- `spec/studio-rich-components/work/studio_tools.py`: `GUIDANCE["search"]` supplies the fixed system-prompt text.
- `spec/studio-rich-components/work/system_prompt_short.txt`: canonical readable copy of the assembled prompt.
- `spec/studio-rich-components/work/skills/web-research/SKILL.md`: query/read/citation behavior and academic route.
- `spec/studio-rich-components/work/studio_tools.py`: `PAGE_LIMIT`, `MULTI_PAGE_LIMIT`, and `fetch` currently cap characters; they must be changed to enforce the researched token cap for every page returned.
- `spec/studio-rich-components/work/studio.html`: refresh `/studio/tools` before sending, classify academic requests for minimal effort, and hide internal reasoning for those requests.
- `spec/academic-web-first/evidence/`: research report and compact page-sample metadata, with no copied answer bodies.
- Live copies under `~/.kaplumba/bin/stack-s93/root/server/`: deployed after a timestamped backup; restart the Studio manager/gateway so the new prompt is served.

## Sequencing

1. T1–T2: first source-first prompt/skill and baseline deployment are already complete.
2. T3: research a diverse Q&A page sample and report complete-answer token distributions; do not modify product code.
3. T4: implement and deploy the immediate academic “solve this” route, automatic search exception, prompt refresh, and minimal effort while T3 runs.
4. T5: after reviewing T3, implement exact per-page token clipping and the final N-token prompt/skill line, then back up/deploy and recheck.

## Risks and fallbacks

- Search may be disabled by the user's existing toggle for ordinary requests. Academic search is an automatic exception; the model must not claim it searched unless it used the tools.
- Search results may not contain a complete derivation. Continue searching/reading; if no source supports the requested steps, say that rather than inventing them.
- Tokenization can vary with symbols, equations, and site formatting. Count using Inkling's actual tokenizer and preserve counts plus coverage by site/subject. If output clipping at the tokenizer boundary cannot preserve exact byte offsets, choose a safe boundary and validate continuation offsets.
- Restarting the manager reloads the model as well as the gateway; do this only when no request is active. The browser stays open and the existing backend lock remains the serialization mechanism.

## Requirement-to-task mapping

- R1–R6, R10–R13 → T1 and T4.
- R7–R8 → T3.
- R9 → T5.
- R6, R12, and deployment acceptance → T2, T4, and T5.

For Inkling on Splash, academic turns and image-only questions request a 32-token reasoning limit per round. Its stock template lets the model start reasoning itself, which prevents Splash from applying the limit. Append the opt-in Jinja fragment to the installed Inkling template so these requests open a reasoning block before generation. Keep the stock rendering for other requests. Test with an image-only exam question and record reasoning tokens separately from tool and answer time.

Quick answer supersedes automatic budget selection. Keep academic detection for search guidance only. A saved composer toggle controls the existing fast request fields and invalidates pending prefill when changed. Show the pill only on the current Inkling model, where the budget-aware template is installed. Ignore clicks during a reply so its tool rounds use one setting.

Detect direct requests to search or look up an answer in Studio's latest user message. Add a turn policy for source reads and remove the code tool group from the offered tools. Keep a matching execution check for a hallucinated code call. This rule is independent of Quick answer and leaves other turns' code tool setting in effect.

Share the explicit lookup policy and execution guard with Quick answer. Store the applied policy with each turn. Refresh a previously Quick answer turn's policy if it is retried with the pill off. Reflect the web lookup behavior in the pill tooltip.

Keep effort and schema framing stable across tool toggles; enforce source-only code restrictions in the existing dispatcher. Put the policy after media on new media-first turns so a prepared attachment can be reused. Toggle handlers cancel stale speculation without starting another attachment read. Add a live Firefox regression for idle toggles, attachment prefill reuse, and cached follow-ups across mode changes.
