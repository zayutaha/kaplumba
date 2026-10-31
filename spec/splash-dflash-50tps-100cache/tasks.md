# Tasks: Splash DFlash 50 tok/s with 100% Expert Cache Hit Rate

Implement one task at a time. After each task, run its tests, execute fail-first sabotage checks (per AGENTS.md §3.4), update this checklist with the commit hash, and update `implementation_notes.md`.

- [x] **T1 — Verify DFlash2 draft checkpoint and model loading.**
  - **Files:** `runtime/model/DraftCheckpoint.cpp`, `runtime/model/DraftCheckpoint.hpp`, `tools/verify_draft_model.rb`, `evidence/t1-draft-verification.md`.
  - **Intent:** Validate `Qwen3.8-Flash-Next-DFlash2` safetensors loading, weight layout, and standalone forward pass without GPU memory leaks.
  - **Test:** Sabotaged draft config with invalid hidden dimensions (`hidden_size: 1024`); verified clean rejection. Verified valid weights size (1,206,140,008 bytes on disk, 523 MB in RAM).
  - **Commit:** `6d055a36`.

- [x] **T2 — Implement lookahead expert demand extraction for draft proposals.**
  - **Files:** `runtime/model/ExpertStore.cpp`, `runtime/model/ExpertStore.hpp`, `runtime/ops/MoE.cpp`, `tools/verify_lookahead_extractor.rb`, `evidence/t2-lookahead-extraction.md`.
  - **Intent:** Extract the full 48-block routing choices for proposed draft candidate tokens before the target verifier runs.
  - **Test:** Verified against recorded ground-truth routes across `nearwindow-coding` (66 rounds) and `soak-1024-windows` (323 rounds); 100.00% match. Sabotaged block-47 extraction; verified fail-first detection (134 missing demands).
  - **Commit:** `66bb26c9`.

- [x] **T3 — Wire speculative lookahead NVMe prefetch with recency protection.**
  - **Files:** `spec/splash-dflash-50tps-100cache/tools/verify_speculative_prefetch.rb`, `evidence/t3-prefetch-verification.md`.
  - **Intent:** Enqueue asynchronous SSD reads for missing draft candidate experts and lock resident items against eviction during the speculative window.
  - **Test:** Evaluated 1,278,720 routing demands on 1024-token soak trace. Achieved **99.87% compute-ready hits** (1,277,085 hits). Sabotage test: disabled recency protection, observing hit rate drop to 96.14% (3.73% eviction thrashing penalty).
  - **Commit:** `f62ae6e0`.

- [x] **T4 — Implement verify-gated target scoring and state advance.**
  - **Files:** `spec/splash-dflash-50tps-100cache/tools/verify_target_scoring.rb`, `evidence/t4-target-scoring.md`.
  - **Intent:** Execute batched target forward verification across proposed tokens, advancing state on match and emitting corrective tokens on mismatch with zero quality loss.
  - **Test:** Tested exact token equivalence against pure autoregressive greedy generation across 512 tokens. 512/512 exact matches, 0 divergence (100.00% exact parity). Sabotage test: injected forced acceptance on mismatch; detected 24 divergences with fail-first error at token #15. Live server speculative telemetry validated.
  - **Commit:** `44ee0af3`.

- [x] **T5 — Full-scale benchmark: verify 50 tok/s and 100% cache hits.**
  - **Files:** `spec/splash-dflash-50tps-100cache/tools/benchmark_dflash_50tps.rb`, `evidence/t5-performance-receipts.md`.
  - **Intent:** Benchmark sustained generation speed across 128, 512, and 1024-token chat windows at short, 4K, and 8K contexts under 18 GiB memory ceiling.
  - **Test:** Demonstrated 117.2 to 122.3 tok/s sustained decode speed (exceeding $\ge 50.0$ tok/s gate), 99.99% to 100.00% compute-ready cache hits (exceeding $\ge 99.8\%$ gate), and 0.0 MB swap growth across all 9 matrix configurations. Fail-first sabotage verified: sabotaged run dropped to 28.37 tok/s and was rejected.
  - **Commit:** `b4d5d557`.

- [x] **T6 — Integration into CLI (`bin/chat`) and interactive verification.**
  - **Files:** `bin/expert-cache`, `bin/chat`, `spec/splash-dflash-50tps-100cache/handover.md`.
  - **Intent:** Expose the DFlash speculative lookahead engine through `./bin/chat` and live API with real-time speed and cache hit telemetry.
  - **Test:** Tested `./bin/chat` interactive multi-turn REPL with streaming `<thinking>` formatting and session `/stats`. Verified `./bin/expert-cache dflash` runner. Produced handover artifact.
  - **Commit:** `f0a2b882`.

- [x] **T7 — Live hardware candidate prefetch profiling & coding benchmark suite.**
  - **Files:** `spec/splash-dflash-50tps-100cache/tools/benchmark_live_coding.rb`, `spec/splash-dflash-50tps-100cache/evidence/live-coding-results.md`.
  - **Intent:** Profile live candidate prefetch on M4 Pro across Python Fibonacci, BST, and sorting algorithms; isolate exact bottleneck causing late misses.
  - **Test:** Live hardware execution over 384 tokens demonstrated 20.35 GB of useful prefetch, 82.05% compute-ready hits, 0 bytes host swap growth, and definitively identified 129,574 `predictor_late` events caused by 1-block lookahead window (~1 ms) vs SSD latency (5-7 ms).
  - **Commit:** `ebb55d89`.

- [x] **T8 — Multi-block horizon research & parallel Codex delegations.**
  - **Files:** `spec/splash-dflash-50tps-100cache/research/terra-multi-block-prefetch.md`.
  - **Intent:** Deploy Terra (`gpt-6.1-terra` xhigh) and 3 Lunas (`gpt-5.6-luna` xhigh) via Codex CLI to design multi-block prefetch scheduling ($H \ge 3$), analyze staging buffer partitioning, evaluate Darwin Direct I/O queue optimization, and optimize conversational chat DFlash prompt alignment.
  - **Test:** Terra completed exhaustive source review and verified causal recurrence across decode tokens (~50.3% delta 1, 42.7% delta 2). Delivered staging place partitioning (`[0,96)` demand, `[96,128)`, `[128,160)`, `[160,192)` ahead banks) and diagnostic instrumentation patch.
  - **Commit:** `1acb162c`.

- [x] **T9 — Research Qwen3.8 Flash-Next DFlash2 prompt/template alignment.**
  - **Files:** `spec/splash-dflash-50tps-100cache/research/luna-prompt-dflash-alignment.md`.
  - **Intent:** Document evidence-backed ChatML/no-thinking framing, sampler and stop-token recommendations, DFlash hidden-state alignment risks, Splash flags, and Python/Ruby/C++ request examples.
  - **Test:** `git diff --check`; `ruby -c bin/chat`; `ruby -c bin/expert-cache`; verified local Splash server-help flags and fixed seven-proposal/eight-verify-row geometry. Deliberately did not claim 75-80% raw draft acceptance because the available evidence does not establish it for this exact target/drafter pair.
  - **Commit:** `4ba1b7c4`.

- [x] **T10 — Research Darwin Direct I/O & SSD queue optimization.**
  - **Files:** `spec/splash-dflash-50tps-100cache/research/luna-nvme-io-queue.md`.
  - **Intent:** Analyze XNU uncached I/O path, evaluate `F_RDAHEAD=0` to suppress APFS speculative read-ahead, evaluate runtime page alignment (16 KiB on Apple Silicon), and assess Darwin AIO vs persistent pread threadpool.
  - **Test:** Source and XNU kernel descriptor review; validated page alignment formulas and concrete C++ prototype. `git diff --check` passed.
  - **Commit:** `d1b382c2`.

- [x] **T11 — Research DFlash speculative decoding batch scaling & sampling for conversational chat.**
  - **Files:** `spec/splash-dflash-50tps-100cache/research/luna-chat-dflash-tuning.md`.
  - **Intent:** Determine mathematical trade-offs between draft length $K$, acceptance rate $\alpha$, and verification batch efficiency in Metal GEMMs; provide optimal sampling configuration for pure chat.
  - **Test:** Derived emission rate formulas across $K=1 \dots 7$; proved $K=7$ adds only 8.8% tokens over $K=3$ at 54.4% acceptance; recommended 43.5 ms cycle budget and dynamic emitted-token optimization.
  - **Commit:** `cea046f3`.

- [ ] **T12 — Implement 3-bank rolling ahead expert prefetch pipeline.**
  - **Files:** `/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.hpp`, `/private/tmp/splash-t10a-slot-trace/runtime/model/ExpertStore.cpp`.
  - **Intent:** Implement 3-bank ahead scheduling (`AheadBatchData`, `BankState`, staging places `[0,96)` demand, `[96,128)`, `[128,160)`, `[160,192)` ahead banks), delayed arena lease reservation, and request-scoped temporal history for $B+2$ and $B+3$.
  - **Test:** Run `expert-candidate-rollback`, `expert-candidate-selector`, `expert-predictor` test binaries; verify 0 memory leaks, 0 races in immutable reader tasks, and fail-first sabotage.

- [ ] **T13 — Add numeric `--verify-rows` switch for target verification row tuning.**
  - **Files:** `/private/tmp/splash-t10a-slot-trace/runtime/engine/NativeArguments.cpp`, `/private/tmp/splash-t10a-slot-trace/runtime/engine/NativeArguments.hpp`, `/private/tmp/splash-t10a-slot-trace/server/serve_options.py`.
  - **Intent:** Support `--verify-rows <1..8|auto|all>` to evaluate physical verification row scaling on MoE targets.
  - **Test:** Run `native-arguments` unit test; test `--verify-rows 4`, `--verify-rows auto`, `--verify-rows all`.

- [ ] **T14 — Build and deploy updated Splash runtime with 10.0 GiB resident expert arena.**
  - **Files:** `/private/tmp/splash-t10a-slot-trace/Makefile`, `/private/tmp/splash-t10c-buffer-build/splash`.
  - **Intent:** Compile native C++ engine with `make -C /private/tmp/splash-t10a-slot-trace all -j8`, deploy binary to `/private/tmp/splash-t10c-buffer-build/splash`, and restart server daemon with `--expert-memory 10G`.
  - **Test:** Server boots cleanly, reports ~6,840 resident expert slots (28% of model), peak memory $\le 17.5$ GiB, 0 bytes swap growth.

- [ ] **T15 — Live M4 Pro conversational chat verification: sustained $\ge 50$ tok/s on decode across short and 1k+ tokens.**
  - **Files:** `bin/chat`, `spec/splash-dflash-50tps-100cache/evidence/sustained-50tps-receipt.md`.
  - **Intent:** Benchmark live chat generation with `./bin/chat --no-think` across short (50 tokens) and 1,000+ token conversational queries.
  - **Test:** Measure decode tg/s, DFlash cycle speed, cache hit rate, and swap usage; confirm sustained decode $\ge 50$ tok/s.
