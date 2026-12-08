# Worker report: deep-search

Status: **T2 and T4 complete; remaining spec work is open.** Not ready to deploy.

## Completed in this pass

- T2 renames the current parallel search mode to wide in `work/server/studio.html` and keeps `mode: "deep"` as a compatibility alias. Saved `searchMode: "deep"` parts and `_studioDeepSearch` messages display as wide. The web-research skill now uses wide terminology.
- T4 verifies the work-copy gateway's `--test-mode` protections with a launched gateway and fake backend: cache purge is refused before forwarding, and both KV endpoints are hidden.
- Added `tests/test_rename.mjs` and `tests/test_test_mode.py`; checked both with sabotage and restored the source afterward.

## Checks

- `node spec/deep-search/tests/test_rename.mjs` — passed. A temporary “Deep search” UI label made it fail with `user-visible search labels must not say Deep search or Deep searching`.
- `python3 spec/deep-search/tests/test_test_mode.py` — 2 tests passed. Temporarily disabling the purge guard made the test fail with `AssertionError: 200 != 403`; the fake backend recorded the forwarded request.
- No live engine request, purge, release, model load, deployed-tree edit, staging, or commit was performed.

## Remaining

T3 (new deep mode and confirmation flow) and T5–T8 (battery, harness, tuning, and broader test work) remain. Coordinator deployment T9 remains. This pass did not run tuning or model conversations; no speed or answer-quality results are available.
