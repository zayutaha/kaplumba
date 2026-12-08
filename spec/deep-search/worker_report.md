# Worker report: T3 part A

Implemented an initial deep-mode slice in `work/server/studio.html`: distinct deep state, 40 search / 60 page-read / 10-minute limits, 80 rounds, tool-group blocking, a persisted `deepSearch` setting pill, distinct `deep2` rendering, wide fan-out for deep calls, and a placeholder skill. Plan confirmation (part B) was not implemented.

Tests run:

- `node spec/deep-search/tests/test_deep_mode.mjs` — passed.
- `node spec/deep-search/tests/test_rename.mjs` — passed after updating the assertion for deep semantics and preserving legacy-render behavior.

The first rename test run failed at its blanket prohibition of any Deep search UI, which conflicts with the new required toggle. Updated the test to assert the existing Wide search pill and updated mode semantics.

T3 part A completion:

- Model-selected deep turns now fetch the page-cached `deep-research` skill and append it to the assistant turn context before the next round. Toggle-started turns use the same cached fetch and retain their skill note.
- Every deep `find_urls` and `read_page` result includes remaining searches, page reads, and floored minutes; denied, capped, and failed result paths are included.
- `test_deep_mode.mjs` covers skill injection/cache/toggle, remaining-budget formatting and wiring, 40/60/deadline exits, and toggle forcing. Each assertion group was sabotage checked and the observed failures are recorded in `implementation_notes.md`.
- Final requested checks passed: `node spec/deep-search/tests/test_deep_mode.mjs`, `node spec/deep-search/tests/test_rename.mjs`, and `python3 spec/deep-search/tests/test_test_mode.py` (2 tests).

Part B plan confirmation remains intentionally deferred. No model, deployed tree, or live service was touched; no staging or commit was performed.
