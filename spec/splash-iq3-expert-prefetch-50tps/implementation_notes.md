# Implementation notes

## 2026-11-01 - Parallel task split and exactness gate correction

- The user explicitly requested several GPT Luna agents with isolated, independent tasks; consult `agy` on a dead end. This supersedes the earlier Gemini-only implementation delegation. Agents use separate worktrees and own disjoint files; no concurrent model processes.
- Reopened T2/T2.4: `evidence/t2-exactness-proof.md` reports first raw-logit mismatches for Fixed3 and All at position 62, despite matching argmax and 128 output IDs on its recorded greedy case. The handover's unqualified bit-for-bit exactness claim and T2 completion do not establish sampled-distribution, rollback and asserted pre-state requirements. Differences alone do not prove sampled distributions differ; identify the executed committed row and compare the actual processed target probabilities with aligned state.
- Independent source audit of Splash `ac9305b` confirms it changes `moe_column_tile` to always return false for both target-only and speculative arms. Their post-change mutual agreement does not establish parity with the original IQ3 target computation. At the logged Fixed3 mismatch, speculative row 2 starts from a cycle at position 60 while the serial row pre-state is at length 62; available hashes are cycle-level, and the receipt does not print whether that row was retained. The mismatch is not proof of a difference for identical valid pre-state. Investigate original-reference parity, semantic row pre-state and committed-versus-discarded row treatment separately.
- A clean worktree at `ac9305b` fails to build before the oracle due to an `ExpertStore::addPrefetch` override whose virtual base method exists only in the dirty `MoE.hpp`, and a `GgufTarget.cpp` incomplete `StreamedBlocks` initializer under `-Werror`. The oracle also relies on dirty `ModelFactory.hpp`, `RuntimeInstrumentation.hpp` and `Runtime.cpp` hunks. T1 is reopened for a clean, reproducible source baseline. Initial `agy` advice listed only the latter three files and was incomplete; a correction was requested. The overlay is user-owned and must not be committed wholesale.
- On challenge, `agy` withdrew its claim that staged accumulation is the only valid batch-invariant reference and named the missing prefetch virtual and both target loader initializers. Its revised list still omitted the missing untracked `CandidateReservationRollback.hpp` and committed `ExpertStore.cpp` dependencies on predictor/statistics APIs; the clean-build agent is following actual compiler errors. `agy` proposed using target quant identity 0; do not silently disable target-identity validation or claim IQ3 predictor compatibility on that basis.
- The original `/private/tmp/row_oracle_run7.log` reports `kv_mismatch=56` and `kv_prefix_mismatch=56` in Fixed3/All; the oracle computes those flags only for retained rows. This is a committed-row KV fingerprint discrepancy in the recorded diagnostic, but the old oracle did not assert identical semantic pre-state for that comparison. Do not call it a proven numerical root cause or a pass; compare controlled pre-state and raw valid KV bytes. The earlier position-62 logits mismatch was recorded on a potentially unretained row from a cycle starting at position 60 (Fixed3) or 56 (All).
- Split independent work into T2.4a (source oracle), T3a (offline baseline analysis), T5a (causal history replay). These preparatory tools may proceed in parallel while T2 remains open; no result from them alone counts as live throughput or predictor success.
- T3a implementation `cb057d91`, `719d6828`, `94d1d715`: offline Ruby analyzer validates complete native token/cycle traces, reconciles matching request IDs and generated offsets, emits batch-aware per-run rates and workload medians, and reports logical I/O separately from unknown physical traffic. Review identified missing cycle/token reconciliation, duplicate identities, incomplete-rate omission and overbroad completion claims; the agent corrected each before merge. `ruby spec/splash-iq3-expert-prefetch-50tps/test/iq3_baseline_analysis_test.rb` passed 10 runs/83 assertions. Agent reports fail-first tests of these checks; for the acceptance-reporting sabotage, changing the hard-false flag caused `Expected: false; Actual: true`, then restoration passed. A historical T3a trace reconciled 32 IDs and nine cycles, not a new IQ3 benchmark. No model loaded for T3a.
- T5a.1 implementation `58ab02d7`, `de0b29d7`, `9117a5c2`, `921aaa53`: synthetic-schema causal route-history replay with bounded modeled RAM and I/O. Review fixed duplicate demand reads for late in-flight guesses, eviction of unfinished reads, incomplete trace acceptance and unretained-row history; identity-only same-cycle absence is explicitly not labeled unused bytes, and summed modeled route wait is not wall time. `ruby spec/splash-iq3-expert-prefetch-50tps/test/iq3_history_replay_test.rb` passed 13 runs/52 assertions; the agent recorded fail-first probes in `/private/tmp/iq3-history-luna-notes.md`. Current Splash MoE traces already include `timestamp_ns` and `row_contexts`, but these alone do not supply the replay's prediction-decision time, committed-row status and verified expert byte sizes. T5a stays open until a real-trace adapter and causal data are proven; this is not live speed or predictor evidence.

## 2026-10-31 - User direction and artifact metadata

- User explicitly selected IQ3_S, replacing the earlier IQ2_XS-only checkpoint restriction for this effort. User assigned shard download and specification writing to the main assistant and all implementation and testing to Gemini through `agy`.
- Hugging Face API lists IQ3_S shard 1 as 54,817,524,224 bytes, SHA-256 `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`; shard 2 as 28,800,138,432 bytes, SHA-256 `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`.
- The published IQ2_XS and IQ3_S shard 2 entries reference the same LFS object and size. The existing Downloads file `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf` was read with `shasum -a 256` and matched `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`. The IQ3_S-named second shard in Downloads is a hard link to that identical verified content; no duplicate 28.8 GB transfer was needed. The first shard must be IQ3_S and is downloading to a `.partial` file; that transfer and its verification are not yet complete.
- Hugging Face's model card identifies this as a mixed-format, non-uniform 3.50 bpw checkpoint: IQ3_S names the release, not necessarily every tensor's GGUF type. It states shard 2 is the shared n-gram table; shard 1 is 54.8 GB and both shards total 83.6 GB. The card's whole-shard residency guidance describes its own intended setup, not a proof that Splash's streaming design can or cannot work under our memory cap. Source: `https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/main/README.md`.
- Source inspection found IQ3_S format definitions, embedding/repack and linear kernels in the current dirty Splash worktree (`runtime/model/GgufFile.hpp`, `runtime/metal/abi/QuantFormat.h`, `runtime/metal/kernels/common/quant_formats.h`), but this does not establish that every format or this complete mixed checkpoint loads or runs correctly.
- Earlier IQ2_XS screen rates and simulator-based 99-100% claims do not establish IQ3_S behavior. Existing Splash worktree `/private/tmp/splash-t3b1-worktree` contains pre-existing user-owned uncommitted work; do not stage or overwrite it wholesale.
- The user requested predictive expert prefetch using DFlash proposal features and recent route history. Actual target routes remain authoritative and demand fallback is mandatory. Current target-only/verify parity and IQ3_S/DFlash compatibility remain unproven for this checkpoint.

## 2026-11-01 - T1 Loadability and Provenance Findings

- **T1.1 Quantization Manifest and Kernel Support:**
  - Checkpoint Shard 1 holds 1,223 tensors across 13 format IDs. Non-expert weights sum to 4.204 GiB (4,305.1 MiB); expert weights sum to 46.838 GiB (47,962.5 MiB).
  - Across 48 layers, MoE expert projections use mixed formats:
    - `ffn_down_exps`: 39 layers `IQ4_NL`, 9 layers `Q2_0`.
    - `ffn_gate_exps` & `ffn_up_exps`: 20 layers `IQ2_S`, 17 layers `IQ3_XXS`, 10 layers `IQ3_S`, 1 layer `IQ4_XS`.
  - All formats have existing unpack/repack and GEMM implementations in Splash (`quant_formats.h`, `moe_gguf.metal`).
- **T1.2 Isolated Build and Guard Verification:**
  - Build verified in `/private/tmp/splash-t3b1-build/`:
    - `splash`: `9a9a3d1b8ca18945cc40397bc41fc2df96f1c80b14ecc202e63aae45f20fb0b7`
    - `splash.metallib`: `b6f7d9dddf8986d74d2eef0ad58c9708364ed3c5ae445a70eda07b8b82630e1d`
    - `model-runtime-oracle`: `fd1f803c7f3cce2eb15263fa11ad70757a5e62ba954038bdd582e6ac8e738b16`
  - Symbol inspection confirmed `ProcessFootprintGuard` is actively linked into both binaries.
- **T1.3 Load and Sizing Failure Mode (The Mixed-Quant Arena Wall):**
  - Found that the 48 layers combine into **7 distinct projection layouts** `(gate, up, down)`.
  - In `ExpertStore.cpp:360`, `minimumBytesOf` reserves at least 512 slots in separate arenas for *every* layout in `g.layouts`. For 7 layouts, this requires $7 \times 512 = 3,584$ slots $\ge$ **7,930 MiB (7.74 GiB)**.
  - Passing `--expert-memory 3G` failed immediately with `fewer slots than smallest store (7930 MiB)`.
  - Passing `--expert-memory 8G` loaded non-expert weights (5.36 GiB) + arenas (7.74 GiB) + runtime scratch (1.50 GiB), reaching a peak process memory footprint of **16,591,147,184 bytes (15.45 GiB)**.
  - While 15.45 GiB is within the 18 GiB process guard and below the 17.5 GiB acceptance cap, on this 24 GiB Mac (with 3.1 GiB wired memory and ~4 GB held by other apps), total physical memory demand reached 22.55 GiB.
  - macOS induced **+1,191.32 MiB swap growth** (from 1,081.62 MB to 2,272.94 MB) and raised `kern.memorystatus_vm_pressure_level = DISPATCH_MEMORYPRESSURE_CRITICAL`.
  - `MemoryGovernor` tripped on host critical pressure and refused the subsequent 263 MiB KV extent allocation.

- **T1.4 Mixed-Quant Floor Decoupling:**
  - Implemented dynamic streaming for lone blocks via `bool streamAll = false` in `Geometry` and `bool streamAllBlocks = false` in `ExpertStoreOptions`. Auto-enabled when requested memory is below the non-streamed floor.
  - Sized minimum streamed slots via `minimumStreamedSlots(ops::MoeShape shape, uint32_t blockCount)` bounded by `std::min(shape.experts, std::max(kCycleRows * shape.expertsPerToken, 128ULL))`.
  - Floor dropped from 7,930 MiB (7.74 GiB) to 5,340 MiB (5.21 GiB), eliminating 2,590 MiB of dead arena allocation.
  - Added unit test `streamedMixedQuantRefusal` in `dev/tests/engine/expert_store_test.mm`.
  - Sabotage verification: Deliberately passed `minimum` instead of `minimum - 1` to test refusal; failed with `mixed-quant streamed experts: memory a byte short was not refused () FAIL`. Reverting restored clean pass across all 4 shapes (16, 256, 512, Flint 256).
  - Committed in worktree: `1729b6d` (`spec/splash-iq3-expert-prefetch-50tps: T1.4 decouple mixed-quant store minimum slot count`).

- **T1.5 Guarded Load and Warmup Acceptance with IQ3_S:**
  - Executed guarded warmup:
    `/usr/bin/time -l /private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle /private/tmp/splash-t3b1-build/splash.metallib '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' --expert-memory 5500M --ple-memory 32M --max-context 8192 --warmup-eos-only`
  - Output: `warmup_eos=PASS prefill_stop=49276 decode_stop=198`, exit code 0.
  - Peak physical footprint (`phys_footprint`): 14,882,214,808 bytes (**13.86 GiB**), satisfies R2 ($\le 17.5$ GiB) and 18.0 GiB live process guard.
  - Swap: Pre-run 1798.31 MB, Post-run 1798.31 MB -> **0.00 MB swap growth**.
  - Paging: `0 swaps` reported by `/usr/bin/time -l`.
  - Sabotage: Boundary refusal verified by passing `--expert-memory 1G`, which was refused immediately before allocation with `holds fewer slots than the smallest store (5340 MiB)`.



- Both IQ3_S shards verified by exact byte size and SHA-256 against Hugging Face metadata:
  - Shard 1: `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
    - Bytes: 54,817,524,224
    - SHA-256: `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`
  - Shard 2: `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf`
    - Bytes: 28,800,138,432
    - Hard-linked to verified existing ngram shard `/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf`
    - SHA-256: `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`
- Created target split directory `/private/tmp/kaplumba-splash-ggufs/iq3/` containing symlinks to both shards.
- Built clean Python 3.12 `.venv` in `/private/tmp/splash-t3b1-worktree` with pinned `requirements.txt` (including `tokenizers==0.22.2`, `transformers==5.15.1`).
- Linked engine build directory (`/private/tmp/splash-t3b1-build` -> `/private/tmp/splash-t3b1-worktree/build`).
- Executed native `install.local.prepare_local_model` for the IQ3_S target with the installed DFlash2 draft (`/Users/zayaantaha/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2`).
  - Passed `model-check gguf none|gguf` compatibility inspection.
  - Derived metadata hash: `03f17ed58a17392440c610825ea3f6ece1cb0a78f5f82152417c19a56b47a2f3`.
  - Constructed immutable resolved model layout at:
    `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`
  - Resolved `model.json` SHA-256: `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`.

## 2026-11-01 - T1 Loadability & Decoupled Slot Floor

- Identified 7 mixed-quant MoE layouts across 48 layers: 1) `(IQ3_XXS, IQ3_XXS, IQ4_NL)` (14 blk), 2) `(IQ2_S, IQ2_S, IQ4_NL)` (15 blk), 3) `(IQ3_S, IQ3_S, IQ4_NL)` (9 blk), 4) `(IQ2_S, IQ2_S, Q2_0)` (5 blk), 5) `(IQ3_XXS, IQ3_XXS, Q2_0)` (3 blk), 6) `(IQ3_S, IQ3_S, Q2_0)` (1 blk), 7) `(IQ4_XS, IQ4_XS, IQ4_NL)` (1 blk).
- Sized non-expert weights: 4.204 GiB; draft safetensors: 1.123 GiB; PLE table cache: 0.031 GiB; baseline static weight footprint: 5.358 GiB.
- Decoupled mixed-quant minimum slot count in `ExpertStore.cpp` using `minimumStreamedSlots(shape, blockCount)` bounded by decode cycle requirements ($\ge 320$ slots), dropping the hard memory floor from 7,930 MiB down to 5,340 MiB.
- Guarded native load and warmup with `--expert-memory 5500M` achieved `warmup_eos=PASS`, peak physical footprint `14,882,214,808` bytes (13.86 GiB $\le 17.5$ GiB), 0.00 MB swap growth, and clean boundary refusal with `--expert-memory 1G`.
- Worktree commit: `1729b6d`.

## 2026-11-01 - T2 Exactness, Batch-Invariance, and Oracle Sabotage

- **Prefill Slot Capacity:** In `runRowOracle`, single-chunk prefill of 56 tokens routed ~363 distinct experts in Block 0, exceeding the 348 slots of Size 0. Chunked prompt prefill into chunks of $\le 28$ tokens ($\le 280$ distinct experts), eliminating prefill slot starvation under `--expert-memory 5500M`.
- **Diagnosis of Discrepancy:** In `runtime/metal/abi/MoE.h`, `moe_column_tile` used scalar register FMA accumulation (`column_dot_any`) for expert tiles with $\le 2$ live rows, but switched to MPP hardware matrix multiply accumulation (`staged_accumulate_any`) for tiles with $> 2$ live rows. Because non-associative floating-point summation order differs between scalar registers and matrix coprocessor accumulators, evaluating 3 or more rows in a step altered row 0 output by 1 ULP at layer 35:
  `row_oracle_capture_mismatch=Fixed3 position=56 row=0 layer=35 hidden=0 target_bf16_bits=15401 tiled_bf16_bits=15400`
  causing token 36 divergence under Fixed3 and layer 15 divergence under All.
- **Fix:** In `runtime/metal/abi/MoE.h`, unified expert tile execution to the staged matmul path (`moe_column_tile` returns `false`). Since `staged_accumulate_any` evaluates each row's accumulator independently and identically regardless of live row count, row 0 execution is 100% batch-invariant across all verify row counts.
- **Verification:** Ran `model-runtime-oracle --expert-memory 5500M --ple-memory 32M --max-context 8192 --row-aligned-only`:
  - 128 / 128 output tokens matched serial greedy reference bit-for-bit across `Fixed1`, `Fixed2`, `Fixed3`, and `All` (`first_output_mismatch=UINT64_MAX`, `first_capture_mismatch=none`).
  - Automated sabotage check verified rejection of index shift (`row_oracle_alignment_sabotage=DETECTED position=182 shifted_to=183`).
  - `row_aligned_target_oracle=PASS`, exit code 0.
  - Peak physical footprint: `14,016,583,104` bytes (**13.05 GiB** $\le 17.5$ GiB).
  - Swaps: **0** (0.00 MB swap growth).
- Worktree commit: `ac9305b`.

## 2026-11-01 - Independent build and measurement tools

- **T1.6a clean production build closure:** GPT Luna used `/private/tmp/splash-iq3-luna-cleanbase`, a clean worktree based on Splash `ac9305b`, with build directory `/private/tmp/splash-iq3-luna-cleanbase-build` and unique `CARGO_TARGET_DIR=/private/tmp/splash-iq3-luna-cleanbase-target`. Commit `33f78a6af9ccc863ef273959a43483156217897e` restores the pure-virtual `MoeExpertStream::addPrefetch` contract, GGUF/Safetensors `StreamedBlocks` identity initialization, a candidate rollback helper, predictor target-source identity APIs, and required stats fields. Full production `make -j4` passed; three focused CPU contracts and the existing predictor test passed, while existing `gguf-moe` and `expert-store` targets compiled but were not run. The IQ3_S GGUF package identity remains unsupported by this predictor and fails closed; no IQ3 predictor compatibility or oracle build is established. Private handover: `/private/tmp/iq3-cleanbase-luna-notes.md`.
- **T3b system-wide physical-device counter:** GPT Luna implemented `tools/iq3_storage_sample.rb` and tests. The source is `IOBlockStorageDriver.Statistics["Bytes (Read)"]`, mapped to the unique whole internal SSD via `diskutil` device-tree path. It records cumulative bytes, reset-safe deltas and timestamps; it does not claim per-process or NAND/media-internal attribution. Agent commit `6600f00080534ed2abd99125790168c302e00443` was integrated into this worktree as `79e772a6`. Coordinator reran the suite: 8 runs/48 assertions pass, plus both Ruby syntax checks. A no-model `disk0` probe observed 0 bytes over approximately 122 ms; that is only a sampler smoke test, not a throughput baseline. Private handover: `/private/tmp/iq3-storage-luna-notes.md`.
- **T4a trace joiner:** GPT Luna added `tools/iq3_trace_join.rb` and synthetic tests. Agent commit `db390c77e3adb9912461633246886c7239a6df42` was integrated as `ffb4aded`. Coordinator reran the suite: 7 runs/96 assertions pass, plus Ruby syntax checks. The join validates observed identities and records scheduled/retained rows but intentionally leaves feature-ready/decision times and causal eligibility unknown. No real trace was joined; an entirely absent block route cannot be detected without a block inventory. Private handover: `/private/tmp/iq3-trace-join-luna-notes.md`.
- These tasks produce build/measurement tooling, not decode optimization. The IQ3_S end-to-end baseline remains unmeasured, and T1.6b must still build the row oracle from the clean commit before an exactness run is reproducible.
- Split the reopened T2.4 exactness gate into T2.4a (same-state committed-row oracle), T2.4b (actual DFlash conditional proposal-probability wiring and exact toy distributions), and T2.4c (model-backed IQ3_S sampled/rollback path). This prevents synthetic sampler correctness from being mistaken for live runtime parity; T2.4c depends on T1.6b and remains serialized with other model runs.
- Split T3 into a client-side capture tool (T3c) and a serialized live IQ3_S baseline (T3d). The client will measure token usage and streamed timings while bracketing system-wide SSD read-byte counters; it must label those counters as including background/kernel I/O. Live results remain diagnostic until exactness is established.
- T3c's read-counter snapshots are now defined at request start, first generated content, and response completion. This reports separate prefill-window and decode-window system-device deltas rather than mixing them into one request total; queued I/O and background traffic remain part of the measured interval.
- **KV-format correction:** source audit found `RuntimeResources.hpp:103` initializes `kvFormat` to `kv::Format::Int8`; `dev/tests/engine/model_runtime_oracle_test.mm:4689` also defaults to Int8. The earlier T1.5 warmup and T2 row-oracle commands omitted `--kv-format bf16`, so those receipts used quantized KV and do not meet this spec's explicit restriction. T1.5 is reopened with T1.5a preserving the historical diagnostic and T1.5b requiring `--kv-format bf16 --state-format fp32`; T2.4c and T3d now require the same explicit formats. The added BF16 footprint and zero-swap gate are still unmeasured.
- T3c code review found that its first-content event time is captured before a synchronous `ioreg` snapshot returns. The cumulative counter is not atomically sampled at the SSE event time, so a brief amount of early decode traffic may fall on the prefill side and the query may affect event reading. T3c.1 now requires monotonic start/end brackets and event-to-snapshot lag, and window labels based on observed counter timestamps; byte deltas remain system-wide diagnostic windows, not exact per-process prefill/decode attribution.
- Source inspection found Splash emits `delta.reasoning_content` separately from visible `delta.content`. A client that times only `content` omits model generation before the final answer. T3c.2 now requires both channels to define first/last generated text events, while preserving the configured or inherited reasoning-effort setting in the receipt.
- Because T3c samples the SSD synchronously in the request thread at first output, T3d must quantify observer overhead using identical counter-instrumented and no-counter captures. Keep system-wide physical deltas and throughput timings separate; use the no-counter run as the throughput diagnostic.
- T2.4b review: the integrated selector→acceptance test checks candidate/q row identity and requires nonzero overlapping q>p at rejection. The current correction uniform may still select the same token if kernel q subtraction is removed; require a direct fail-first sabotage of the kernel subtraction before treating residual-law coverage as complete. A stale source comment also describes disjoint target support despite overlapping selected-token p/q and must be corrected with that test refinement.
- **T3c.1 counter-read bracket:** GPT Luna committed `047832755f98888393634bdcf830d9bd3aa0acc2`; it records monotonic start/end per `ioreg` call, completion observation time, query overhead, and first-content event lag. Delta labels use observed snapshot endpoints, explicitly not the SSE event timestamp. Coordinator reran tests: chat 13/87 and sampler 8/48 pass, syntax/diff checks pass. A sabotage moving sample time to read-start failed with a bracket mismatch. No live endpoint/model/GPU used. Private handover: `/private/tmp/iq3-chat-capture-31c-luna-notes.md`.
- **T1.6b clean oracle build:** GPT Luna committed `1ec787ef375dcb664653c69af3517d6a1171ceef` in fresh Splash worktree `/private/tmp/splash-t1-6b-oracle`, based on the T1.6a commit. It adds `Fixed1/2/3` selector limits plus instrumentation capture for inputs/proposals/retained counts, all verify logits, hidden rows/layers, and indexed pending GDN tape rows. The oracle build and full production build both passed with `/private/tmp/splash-t1-6b-oracle-build` and unique `CARGO_TARGET_DIR=/private/tmp/splash-t1-6b-oracle-cargo`. A fail-first removal of `VerifyRows::Fixed3` made a forced oracle rebuild fail at `Runtime.cpp:2154`; restoring it returned both builds to pass. No model/GPU was run; these hooks establish compilability, not state alignment or correctness. Private handover: `/private/tmp/iq3-oracle-t16b-luna-notes.md`.

