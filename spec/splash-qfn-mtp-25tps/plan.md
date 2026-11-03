# Plan

## Architecture and data flow

The selected path is target Qwen3.8-Flash-Next IQ3_S plus exactly one draft mechanism: either the existing DFlash2 weights/state or the standalone Q8 MTP block. When `--mtp-model` is selected, Splash must not load or execute DFlash. Target verification remains authoritative and commits only accepted target state.

MTP carries two per-request values across cycles: (1) one independent QSA KV/index state for the prediction layer and (2) the wide four-stream residual hidden row selected from the target's accepted verify rows. At prompt prefill, the target exposes every required residual row; MTP input synchronization shifts those rows by one token, seeds the first with the request's pending hidden, and runs the MTP block so its KV/index state reaches the prompt boundary. Proposal generation repeatedly embeds the previous MTP token, normalizes its embedding and the carried wide hidden, applies `nextn.eh_proj`, executes MTP attention/MoE/head, and feeds the newly generated wide hidden into the next proposal. The target verifies proposals using the existing exact greedy/sampling acceptance path. Acceptance commits the independent MTP KV/index through exactly the accepted prefix and selects the corresponding target wide hidden as the next anchor. Rejection and cancellation restore/trim all MTP state to the same committed boundary as target state.

MTP state must follow request activation, cache restore, snapshot, disk persistence, lane reuse, cancellation and rollback. Any path that cannot faithfully preserve it must be disabled or explicitly rejected for MTP mode. MTP KV spilling is unsupported by current graph helpers and must be rejected before allocation until implemented. Memory planning charges MTP weights, independent KV/index state, pending wide hidden and scratch, while removing the DFlash weight/ring/window allocations in MTP mode.

## File/module touchpoints

- `runtime/model/GgufImage.cpp`, `Qwen4Exp.cpp/.hpp`: MTP GGUF planning, validation, loading, weight identity and accurate byte accounting.
- `runtime/model/Qwen4ExpTarget.cpp/.hpp`, `QwenTarget.cpp/.hpp`, `Qwen4Steps.*`: target stream export, MTP stem, prompt synchronization, iterative proposals and prediction-layer attention/MoE/head.
- `runtime/model/RuntimeArenas.*`, `QwenState.*`, `Runtime.cpp`: MTP mode-specific scratch, request state, candidate loop, target verification, accepted-prefix commit, rollback, and cache/state lifecycle.
- `runtime/model/ModelFactory.*`, `ModelDescriptor.*`, `RuntimeResources.*`, `NativeArguments.*`, `main.mm`: choose one draft mode, validate selection and account for it before loading.
- `dev/tests/engine`: fixture-backed GGUF loader tests, graph/kernel numerical oracles, state/rollback tests, argument/startup tests and runtime integration tests.

## Sequence and dependencies

1. Establish persistent GGUF planner/loader tests and exact standalone-MTP memory accounting (T1).
2. Validate every MTP graph stage against independent CPU math and target residual streams; add an iterative proposal graph with reusable kernels (T2).
3. Add MTP state in independently verifiable parts: T3.1a places pending QSA keys and wide hidden in each existing state cell; T3.1b implements request-owned MTP KV page lifecycle on `KvPool`; T3.1c creates the MTP pool under the runtime memory governor; T3.1d connects request activation/release and disables unsafe target prefix reuse/snapshots; T3.1e adds and binds MTP GPU page/index tables. T3.1f grows MTP pages before decode graph submission and refreshes the lane tables; allocation refusal prevents graph submission. Accepted-length commit belongs to T3.3 with the MTP graph transaction, so no unwritten KV rows are marked committed. Then T3.2a adds and binds per-chunk target-stream capture; T3.2b budgets bounded eight-row MTP stem scratch, including its projection plan. T3.2c shifts each prompt row's captured four-stream target hidden by one token, seeds the first row from the lane's current pending hidden, and processes at most eight rows per stem dispatch. When a request spans chunks in one command, the preceding chunk supplies that hidden; otherwise the current state cell does. T3.2d computes only the MTP state needed for the first proposal: QSA pending/index rows and the MTP attention K/V rows. It skips MTP MoE and vocabulary-head work for prompt tokens because those logits are discarded. Per-lane auxiliary state ping-pongs through two bounded scratch cells without writing the rollback source, with the final result always written to next parity. Save the last target hidden to next parity and advance MTP KV committed length only after the corresponding target prefill command succeeds. Continue through acceptance, rejection, restore and rollback (T3.3–T3.4).
4. Make model loading and arenas select DFlash or MTP mutually exclusively and verify all refusal paths (T4).
5. Assemble the exact downloaded IQ3_S target and MTP, prove greedy/sampling identity and memory ceiling, then run interleaved repeated benchmarks and optimize to the throughput threshold (T5).

No live speed measurement is meaningful until T2–T4 form a complete proposal/verification cycle. Do not infer success from weight loading, helper probes, target-only runs, or generic engine tests.

## Risks and fallbacks

- The independent QSA KV/index state can diverge after a rejected candidate unless acceptance commits exact rows and all other paths restore the same prefix.
- The prompt hook is one target row behind: MTP token row `p` consumes the target's wide residual from `p-1`. Chunk joins must source the previous chunk's last captured row and preserve QSA pending keys across each chunk; the last chunk's pending state must land in next parity for the runtime's single parity swap.
- The MTP target hook must use the exact shifted stream convention used by the reference driver; a one-token offset error can look plausible while degrading acceptance.
- Q8 MTP experts add resident bytes; loading DFlash too would waste memory and is prohibited in MTP mode.
- Current helpers reject spilled MTP KV. MTP mode must select an in-memory allocation that fits the 18 GiB process limit or refuse clearly.
- MTP sampled verification must retain target distribution exactness; greedy-only shortcuts are not acceptable.
- If accurate proposals or adequate acceptance fail, preserve DFlash as the default and keep MTP opt-in while reporting measured results.

## Requirement-to-task mapping

- Requirement 1 → T1.1–T1.4.
- Requirement 2 → T2.1–T2.5, T3.1–T3.5 and T4.1–T4.3.
- Requirement 3 → T5.1–T5.4.
