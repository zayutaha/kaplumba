# T1 worker report

## Changed files

- `runtime/engine/Cache.cpp`: added `reclaim_candidate_decision` JSONL records while `preferredState` evaluates the ordered candidates. Each candidate record includes candidate block id, chain length, in-use state, leased descendant id (`0` when absent), unrelated eligible-state flag, ordinal, chosen flag, and result (`preference` or `fallback`). The writer uses the existing 512-record / 128-KiB limits and incomplete marker; formatting and writes are inside `noexcept` diagnostic-only code.
- `runtime/engine/Cache.hpp`: declared the diagnostic writer and made its recorder member mutable because reclaim selection is reached through a const query path.
- `dev/tests/engine/engine_cache_test.cpp`: extended the existing opt-in real-Cache trace fixture with assertions for the decision event and its fields.

## Commands and results

- `make BUILD=/tmp/inkling-prefix-reclaim-t1-build ENGINE_TEST_CXXFLAGS='-std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -DSPLASH_CACHE_LIFECYCLE_TRACE' /tmp/inkling-prefix-reclaim-t1-build/engine-tests/engine-cache` — compiled successfully.
- `/tmp/inkling-prefix-reclaim-t1-build/engine-tests/engine-cache` — failed: `required cache lifecycle/reclaim decision event or expected preference fields were not recorded`.
- After changing the fixture expectation from chain length 32 to 64, the same focused test failed with the same assertion.
- `git diff --check` — passed.

No model, server, browser, live request, or GPU job was run. Build output is task-local under `/tmp/inkling-prefix-reclaim-t1-build`.

## Trace format and caps

One JSONL object per candidate, named `reclaim_candidate_decision`, with fields `candidate`, `chain_length`, `in_use`, `leased_descendant`, `unrelated_eligible`, `ordinal`, `chosen`, and `result`. The recorder preserves the existing 512 total records and 128 KiB byte caps; overflow writes `trace_incomplete` when space permits and then stops without throwing. No prompt or token data is recorded.

## Divergence / limitation

T1 is incomplete: the added real-cache trace assertion currently fails, and this fixture does not yet establish both the T5 preference and all-protected fallback cases. The expected chain length was not isolated as the sole failing condition. Coordinator should inspect the emitted fixture trace before proceeding; do not treat T1 acceptance as met. No sabotage was performed, as requested for T2.
