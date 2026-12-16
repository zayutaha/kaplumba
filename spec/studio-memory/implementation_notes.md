# Implementation notes

The deployed server directory is outside the repository and has no Git metadata. The repository's Git metadata is read-only in this sandbox, and the model manager has pre-existing staged and unstaged changes.

T1 and T2 passed 9 standard-library Python unit tests. Command from the repository root: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Users/zayaantaha/.kaplumba/bin/stack-s93/root python3 -m unittest discover -s spec/studio-memory/tests -v`. Simulated compaction failure leaves orphan rows inaccessible and the next successful memory write removes them. The effective block and digest come from a single locked read. The gateway uses in-memory request and response streams in tests.

T3 passed 9 tests with `cargo +stable test --offline --locked -p kaplumba-server --bin studio_model_manager`. The pinned nightly lacks a Cargo binary in this environment. The gateway command test checks the configured directory on both backend paths without starting a subprocess.

T4 passed 5 tests with `node --test spec/studio-memory/tests/studio_memory.test.cjs`. The tests execute the deployed page's functions with mocked browser and fetch APIs. Python also passed all 9 tests using the gateway's Python 3.12 interpreter at `~/.kaplumba/splash-runtime/.venv/bin/python`.

The chat index persists the opt-in, project ID and frozen prompt block. A personalized chat keeps its project assignment to preserve the scope of its frozen context. A deleted project's ID may remain in saved chat metadata. A new snapshot resolves a deleted project as personal scope. Each note is at most 2,048 characters, and each scope is capped at 64 entries and 8 KiB of serialized text.

Splash receives the memory-specific cache salt through the existing request path. The local llama.cpp backend reuses exact common token prefixes in `tools/server/server-context.cpp:4104`. Changed memory tokens break that prefix. Real backend and browser behavior remain for live integration.

Temporary mutation checks failed as expected. Removing project filtering exposed the other project's note. Bypassing the origin guard returned 200 instead of 403. Using a constant cache salt failed the personalized request assertion. Dropping the stored snapshot changed the reopened chat's system prompt. Replacing the Settings PATCH with POST left the original memory in the list. The deployed files were used for the final passing runs.

T5 uses the existing Settings store and permission levels. The gateway applies the loopback origin check even under open access and checks the browser-supplied chat state separately from the model's arguments. Project writes use the owning chat's project ID. The store checks scope under the write lock. New snapshots include IDs and preserve the saved text. A chat with an older snapshot can name a unique row by its exact text. Duplicate matches require an ID or an edit through Personalization.

T6 enables Memory on the initial draft and on subsequent regular drafts. Private drafts start with Memory off. The completion builder omits the tool schema without a frozen snapshot, including for previews and prefill. Nonlocal and standalone Studio pages receive memory availability from the tool catalog and can start a regular chat without fetching a snapshot. Memory writes do not refresh the owning chat's snapshot.

Verification from the repository root:

- `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Users/zayaantaha/.kaplumba/bin/stack-s93/root ~/.kaplumba/splash-runtime/.venv/bin/python -m unittest discover -s spec/studio-memory/tests -v` passed 13 tests.
- `PYTHONDONTWRITEBYTECODE=1 RC_SERVER=/Users/zayaantaha/.kaplumba/bin/stack-s93/root/server python3 -m unittest discover -s spec/studio-rich-components/tests -v` passed 43 tests. `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s spec/studio-visual-routing -v` passed 16. The scorer script in spec/studio-rich-components passed all 17 cases.
- `node --test spec/studio-memory/tests/studio_memory.test.cjs` passed 7. The separate attachment-latency composer and warmup tests and deep-search test reported 15 failures while extracting JavaScript from the unchanged historical studio-rich-components fixture. The PDF browser test could not start because selenium-webdriver was unavailable.
- `cargo +stable test --offline --locked -p kaplumba-server --bin studio_model_manager` passed 9. `cargo +stable test --offline --locked --workspace --lib --bins --no-fail-fast` reported 410 passed, 28 failed, and 6 ignored. Metal availability, the sandboxed sysctl, and socket binding account for 27 failures. The model scanner assertion expected one discovered model and found two.
- Mutations ran on temporary copies. Skipping the private check returned 200 instead of 403. Removing the scope filter let a cross-scope write succeed. Omitting memory text from the digest left the digest unchanged after saving. Reverting the default produced a false draft toggle. Suppressing the first snapshot removed the tool from the enabled chat. Removing the request schema filter exposed the tool to an opted-out chat. Removing the dispatch guard made an opted-out call succeed in the browser mock. Dropping the project ID sent null instead of the active project.
- Git refused to create .git/index.lock. The deployed gateway package has no Git metadata. Verification used in-memory HTTP and mocked browser requests.

T7 resolves the new draft's memory scope before building the purge's keep prompt. The lookup shares the existing two-second purge deadline and abort signal. If the destination changes during lookup or the snapshot fails, Studio skips that purge. The lookup does not persist the snapshot, so first send still reads the latest saved memories.

- `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/Users/zayaantaha/.kaplumba/bin/stack-s93/root ~/.kaplumba/splash-runtime/.venv/bin/python -m unittest discover -s spec/studio-memory/tests -v` passed 13 tests.
- `node --test spec/studio-memory/tests/studio_memory.test.cjs` passed 9 tests. The new tests exercise the deployed page's purge code with a mock cache that retains the common token prefix only under the matching salt. They check repeated reuse, project changes, a canceled destination, lookup failure, and private drafts.
- The old implementation failed with `:nomem` where the test expected the destination digest salt. A temporary copy that sent empty keep tokens with the correct salt failed the next-chat reuse assertion.
