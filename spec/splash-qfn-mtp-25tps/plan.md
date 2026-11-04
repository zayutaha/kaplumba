# Plan

## Architecture and data flow

The selected path is target Qwen3.8-Flash-Next IQ3_S plus exactly one draft mechanism: either the existing DFlash2 weights/state or the standalone Q8 MTP block. When `--mtp-model` is selected, Splash must not load or execute DFlash. Target verification remains authoritative and commits only accepted target state.

MTP carries two per-request values across cycles: (1) one independent QSA KV/index state for the prediction layer and (2) the wide four-stream residual hidden row selected from the target's accepted verify rows. At prompt prefill, the target exposes every required residual row; MTP input synchronization shifts those rows by one token, seeds the first with the request's pending hidden, and runs the MTP block so its KV/index state reaches the prompt boundary. Proposal generation repeatedly embeds the previous MTP token, normalizes its embedding and the carried wide hidden, applies `nextn.eh_proj`, executes MTP attention/MoE/head, and feeds the newly generated wide hidden into the next proposal. The target verifies proposals using the existing exact greedy/sampling acceptance path. Acceptance commits the independent MTP KV/index through exactly the accepted prefix and selects the corresponding target wide hidden as the next anchor. Rejection and cancellation restore/trim all MTP state to the same committed boundary as target state.

Each autoregressive MTP proposal advances the MTP cache by **one token**. Unroll those one-token steps in proposal order in the same command graph, feeding each step's sampled token and four-stream hidden output into the next step; then run the target's existing eight-row verify. Do not call `Qwen4ExpTarget::addMtpVerify` once per proposal as-is: it uses the fixed eight-row verify tile and would write eight MTP KV rows per call. The proposal implementation must either add a real one-row MTP path or generalize its row count and all related attention/indexer/FFN plans. Share per-step scratch across the unrolled chain and preserve the current state cell as rollback source; use bounded per-lane scratch for intermediate hidden and auxiliary state. Greedy proposals use argmax; sampled proposals must also retain the normalized proposal probability needed by exact acceptance.

The one-row MTP forward reuses bounded prefill scratch. Its QSA key row must be copied into per-proposal history before the next one-row forward reuses that scratch; the history is then used to commit exactly the accepted MTP prefix. `addMtpStateCommit` currently reads the fixed verify scratch and is not suitable for a chain whose rows were produced by separate one-row steps. Sampled acceptance needs the MTP proposal distribution at each step, not only the chosen token. The current shared `Sampling::addInitial` path selects tokens but does not export the candidate/probability table required by rejection sampling; T2.5 must add a shared sampler output or an MTP-to-acceptance bridge while preserving configured temperature, min-p, top-k/top-p, penalties and stop-token rules.

MTP state must follow request activation, cache restore, snapshot, disk persistence, lane reuse, cancellation and rollback. Any path that cannot faithfully preserve it must be disabled or explicitly rejected for MTP mode. MTP KV spilling is unsupported by current graph helpers and must be rejected before allocation until implemented. Memory planning charges MTP weights, independent KV/index state, pending wide hidden and scratch, while removing the DFlash weight/ring/window allocations in MTP mode.

## File/module touchpoints

- `runtime/model/GgufImage.cpp`, `Qwen4Exp.cpp/.hpp`: MTP GGUF planning, validation, loading, weight identity and accurate byte accounting.
- `runtime/model/Qwen4ExpTarget.cpp/.hpp`, `QwenTarget.cpp/.hpp`, `Qwen4Steps.*`: target stream export, MTP stem, prompt synchronization, iterative proposals and prediction-layer attention/MoE/head.
- `runtime/model/RuntimeArenas.*`, `QwenState.*`, `Runtime.cpp`: MTP mode-specific scratch, request state, candidate loop, target verification, accepted-prefix commit, rollback, and cache/state lifecycle.
- `runtime/model/ModelFactory.*`, `ModelDescriptor.*`, `RuntimeResources.*`, `NativeArguments.*`, `main.mm`: choose one draft mode, validate selection and account for it before loading.
- `dev/tests/engine`: fixture-backed GGUF loader tests, graph/kernel numerical oracles, state/rollback tests, argument/startup tests and runtime integration tests.

## Sequence and dependencies

1. Establish persistent GGUF planner/loader tests and exact standalone-MTP memory accounting (T1).
2. Validate every MTP graph stage against independent CPU math and target residual streams; implement and test a one-token MTP forward, then unroll it sequentially into proposals with reusable scratch and exact proposal probabilities (T2).
3. Add MTP state in independently verifiable parts: T3.1a places pending QSA keys and wide hidden in each existing state cell; T3.1b implements request-owned MTP KV page lifecycle on `KvPool`; T3.1c creates the MTP pool under the runtime memory governor; T3.1d connects request activation/release and disables unsafe target prefix reuse/snapshots; T3.1e adds and binds MTP GPU page/index tables. T3.1f grows MTP pages before decode graph submission and refreshes the lane tables; allocation refusal prevents graph submission. Accepted-length commit belongs to T3.3 with the MTP graph transaction, so no unwritten KV rows are marked committed. Then T3.2a adds and binds per-chunk target-stream capture; T3.2b budgets bounded eight-row MTP stem scratch, including its projection plan. T3.2c shifts each prompt row's captured four-stream target hidden by one token, seeds the first row from the lane's current pending hidden, and processes at most eight rows per stem dispatch. When a request spans chunks in one command, the preceding chunk supplies that hidden; otherwise the current state cell does. T3.2d computes only the MTP state needed for the first proposal: QSA pending/index rows and the MTP attention K/V rows. It skips MTP MoE and vocabulary-head work for prompt tokens because those logits are discarded. Per-lane auxiliary state ping-pongs through two bounded scratch cells without writing the rollback source, with the final result always written to next parity. Save the last target hidden to next parity and advance MTP KV committed length only after the corresponding target prefill command succeeds. Continue through acceptance, rejection, restore and rollback (T3.3–T3.4).
4. Make model loading and arenas select DFlash or MTP mutually exclusively and verify all refusal paths (T4).
5. Assemble the exact downloaded IQ3_S target and MTP, prove greedy/sampling identity and memory ceiling, then run interleaved repeated benchmarks and optimize to the throughput threshold (T5).

### T5.4 profiling procedure

Use `decode-profile` with `--mtp-model GGUF --mtp-sampled --max-width 1` to
run the current standalone sampled MTP cycle under the normal 18 GiB process
footprint guard. The profile-only sampled policy is temperature 0.7, top-p
0.80, top-k 20, min-p 0, presence penalty 1.5, repetition penalty 1.0, seed
42. Reuse the same target, MTP file, format, expert-memory budget and prompt
length as the trace-off MTP request. Profile one isolated cycle after warmup;
aggregate every dispatch by pipeline name with count, total GPU time, mean and
maximum. The profile is diagnostic and stays outside the throughput interval.
The profile records an instrumentation-only stage label beside each dispatch
(`mtp_draft`, `target_verify`, or `mtp_commit`) so shared pipeline names can
still be attributed to proposal versus verification. Labels follow graph
encoding order and must not alter command ordering or dispatch names; compare
GPU costs without attributing time to host callback counters.
The tool option must load only the selected MTP model, validate target
compatibility before model weight loading, and keep the existing process
footprint guard active. The profiler must not change runtime sampling or
verification behavior. The production sampled MTP exactness tests remain the
semantic check; independently seeded sampled output is not expected to match a
target-only token sequence.

The measured MTP one-row path runs the shared full-vocabulary Q6_K output head
for every proposal. A prefix-vocabulary experiment was tested at 32,768 and
131,072 candidate IDs. Both produced zero accepted proposals and about 3.5–3.8
tok/s, so a vocabulary-ID prefix is the wrong approximation. A second
experiment computed all vocabulary rows from only 1,024 and 2,048 of the 2,560
hidden dimensions; both also produced zero accepted proposals at 2.81 and 4.02
tok/s. The 3,072 case silently took the full-head fallback because it exceeded
the model's 2,560-wide hidden state; its 16.89 tok/s result was not an
approximate-head measurement. Both partial-head shortcuts are discarded. The
5 Q6_K head calls cost about 22 ms per profiled verify cycle, while routed
expert and expert-load dispatches dominate the remaining GPU time. Next test a
greedy-only reduced-fanout approximation of the MTP block's routed experts
(sweep top-1 through top-7 against the full top-10), and proposal depth jointly.
It reduces draft work while the target's full verification remains
authoritative and output-exact. A prompt-length-1 run has already exposed a
large acceptance/throughput regression despite the prompt-length-9 gain; test
at multiple lengths and do not retain a configuration on a single prompt.
Sampled decoding remains on the full exact path.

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
- Requirement 2 → T2.1–T2.6, T3.1–T3.5 and T4.1–T4.3.
- Requirement 3 → T5.1–T5.4.
