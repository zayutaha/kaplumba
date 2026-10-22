# T10b forced interactive loading

The CLI already calls `TextModel::load_from_dir_with_force_load(..., chat)`.
The server's `KaplumbaModelOwner::load` called `load_from_dir`, which could
reject at host memory admission. It now calls the forced API with `true`.
Admission plan checks are routed through `admission_check_for_load`: forced
requests still log the estimate, but it cannot reject; normal requests continue
to receive `AdmissionError::Insufficient`. Host-counter failures in forced mode
remain warnings. Errors from actual model loading, Metal/allocation, or
tokenizer setup still propagate through `Result`.

Checks passed:

- `cargo test -p kaplumba-engine --lib admission::tests`
- `cargo test -p kaplumba-server --lib` (36 passed)
- Focused forced-estimate and host-counter tests
- Focused server loader-path test

Mutation checks were restored after expected failures:

- Changed the forced estimate branch to always call `plan.check()`; the test
  failed at `admission_check_for_load(true, &plan).is_ok()`.
- Changed the server loader argument from `true` to `false`; the server test
  failed with “interactive server loading must force the engine's warning-and-
  continue path”.

No model was loaded for T10b tests. The existing host-counter test additionally
proves missing/malformed OS observations stay fatal for normal load requests
and become an advisory warning for forced requests. Raw pass/failure logs are
in this directory.
