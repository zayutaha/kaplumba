# Worker report: T3 part A

Implemented an initial deep-mode slice in `work/server/studio.html`: distinct deep state, 40 search / 60 page-read / 10-minute limits, 80 rounds, tool-group blocking, a persisted `deepSearch` setting pill, distinct `deep2` rendering, wide fan-out for deep calls, and a placeholder skill. Plan confirmation (part B) was not implemented.

Tests run:

- `node spec/deep-search/tests/test_deep_mode.mjs` — passed.
- `node spec/deep-search/tests/test_rename.mjs` — passed after updating the assertion for deep semantics and preserving legacy-render behavior.

The first rename test run failed at its blanket prohibition of any Deep search UI, which conflicts with the new required toggle. Updated the test to assert the existing Wide search pill and updated mode semantics.

Incomplete: model-selected deep turns do not yet fetch/inject the skill; tool results do not include remaining budget; coverage is wiring-oriented and sabotage checks are not yet complete. Do not treat T3 as done or deploy this slice yet.
