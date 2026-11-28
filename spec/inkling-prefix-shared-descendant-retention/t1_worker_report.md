# T1 worker report

## Changed files

- `runtime/engine/Cache.cpp` — changed the leased-descendant protection preference to accept any other eligible state as an alternative, including a state on the same branch. If there is no alternative, `preferredState` still selects the original oldest-candidate fallback.
- `dev/tests/engine/engine_cache_test.cpp` — converted the measured-boundary Cache fixture from an unrelated pressure victim to an eligible same-branch descendant. The fixture verifies the leased 2,944-token state and 2,912-token shared state survive while the 2,976-token alternative is reclaimed. It also checks alternate-branch resume at exactly 2,912 tokens, token and salt mismatch resume at zero, pinned-state protection, and reclaim progress after leases change. Existing cache tests in the same binary cover LRU and resume-point behavior.

## State entries and bytes

The fixture uses three `TestState` entries, each 100 bytes:

- Before reclaim: 2,912-token shared prefix, 2,944-token leased descendant, 2,976-token same-branch alternative — 3 entries / 300 bytes.
- After the first reclaim: 2,912-token shared prefix and 2,944-token leased descendant — 2 entries / 200 bytes. The 2,976-token alternative is gone.
- The alternate settings branch resumes from the 2,912-token state. Changed token or salt identity resumes at zero.

No entries, bytes, limits, slots, or persistent formats were added or changed.

## Test commands and results

- `make test-engine-cache BUILD=/tmp/inkling-prefix-shared-descendant-retention/build` — did not run; this repository has no `test-engine-cache` target.
- `make /tmp/inkling-prefix-shared-descendant-retention/build/engine-tests/engine-cache BUILD=/tmp/inkling-prefix-shared-descendant-retention/build` — passed; built the focused non-model engine cache test binary in the task-local build directory.
- `/tmp/inkling-prefix-shared-descendant-retention/build/engine-tests/engine-cache` — passed: `engine cache tests passed`.
- `git diff --check` — passed.

## Caveats

- No sabotage was performed; that is assigned to T2. The lifecycle-trace-only fallback diagnostic test was not enabled in this ordinary focused build. The measured fixture does exercise fallback reclaim progress after lease changes.
- No server, model, GPU, Studio, or live request was used. No staging or commit was performed.
- This reclaim-policy change does not fix the separate 2,912-token capture refusal observed in T3.
