# Tasks

- [x] T1 — studio_memory.py and Python tests for persistence, validation and scopes.
- [x] T2 — studio_gateway.py and Python tests for routes and origin checks.
- [x] T3 — studio_model_manager.rs and model-manager unit test run.
- [x] T4 — studio.html and JavaScript tests for snapshot lifecycle and controls.
- [x] T5 — studio_tools.py, studio_gateway.py, studio_memory.py and Python tests for local, scoped tool writes and failures. Memory suite passed 13 tests. Commit blocked.
- [x] T6 — studio.html and Node tests for default-on drafts, tool schema and dispatch, private mode, and snapshot lifecycle. Memory suite passed 7 tests and model manager passed 9. Broader suite failures are recorded in implementation_notes.md. Commit blocked.
- [x] T7 — deployed studio.html and studio_memory.test.cjs. Reproduced the old purge's salt failure and verified that removing keep tokens breaks reuse. Python passed 13 tests and Node passed 9. Commit blocked by read-only Git metadata and the deployed directory's lack of Git metadata.
- [ ] T8 — deployed studio.html and studio_memory.test.cjs. Exercise boot prefill and first-send reuse with the same memory scope, system prompt, tool schemas, and salt. Run the Studio Memory Python and Node suites.

T1 and T2 passed in the deployed package. The deployed directory has no Git metadata.
T3 passed 9 Rust tests and T4 passed 5 JavaScript tests. Commits were blocked by read-only Git metadata. Live integration remains outside the sandbox by request.
