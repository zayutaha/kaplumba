# Tasks: Splash Expert Cache Large-Scale 99% Acceptance

- [ ] **T0 — Spec, Plan, and Framework Setup.**
  - Files: `spec/splash-expert-cache-large-scale-99/{spec.md,plan.md,tasks.md,implementation_notes.md}`.
  - Intent: Establish technical plan, verify hardware envelope, confirm context boundaries up to 64K, and initialize task tracker.
  - Test: Check file links, verify directory layout, confirm clean git state.
  - Status: not started. Commit: none.

- [ ] **T1 — Large-Scale Multi-Domain Corpus & Manifest Generator.**
  - Files: `spec/splash-expert-cache-large-scale-99/tools/generate_large_scale_corpus.rb`, `spec/splash-expert-cache-large-scale-99/evidence/manifest_summary.json`.
  - Intent: Generate a deterministic corpus of 50 to 500 English prompts spanning coding, chat, explanation, unexpected high-entropy data (logs, ASTs, stack traces), variable token generation depths (128, 512, 1K, 2K, 4K), and accumulating multi-turn sessions scaling context up to 64K.
  - Test: Execute generator; verify prompt entropy, token counts, multi-turn accumulation, and manifest validity.
  - Status: not started. Commit: none.

- [ ] **T2 — Durable Persistent Batch Execution & Accounting Harness.**
  - Files: `spec/splash-expert-cache-large-scale-99/tools/batch_runner.rb`, spec notes.
  - Intent: Build a robust, crash-resilient runner that checkpoints after every request, captures per-window hit rates, supports automatic resumption, and writes structured audit receipts (`receipts.jsonl`).
  - Test: Run smoke test with interruption and resumption; verify state recovery and receipt format.
  - Status: not started. Commit: none.

- [ ] **T3 — High-Context Runtime Configuration & Memory Proof (64K Context).**
  - Files: `spec/splash-expert-cache-large-scale-99/evidence/t3-memory-proof.md`.
  - Intent: Configure Splash runtime parameters (`--expert-memory 8.8G`, `--ple-memory 32M`, `--kv-format int8`, `--max-context 65536`) and verify that 64K context execution operates with zero swap growth under unified memory limits.
  - Test: Run memory footprint probe during extended context decode; assert 0 bytes OS swap growth.
  - Status: not started. Commit: none.

- [ ] **T4 — Phase 1: 50-Prompt Comprehensive Validation (All Contexts & Lengths).**
  - Files: `spec/splash-expert-cache-large-scale-99/tools/audit_large_scale_acceptance.rb`, `spec/splash-expert-cache-large-scale-99/evidence/phase1_results.md`.
  - Intent: Execute Phase 1 benchmark (50 distinct sessions across all domains, generation depths up to 4K, accumulating multi-turn contexts).
  - Test: Assert `compute_ready_hits / routed >= 0.990` in every single 128-token window; verify 0 divergent tokens against baseline.
  - Status: not started. Commit: none.

- [ ] **T5 — Phase 2: 100-Prompt Scaling & Stress Verification.**
  - Files: `spec/splash-expert-cache-large-scale-99/evidence/phase2_results.md`.
  - Intent: Scale the evaluation suite to 100 prompts, incorporating expanded unexpected data and deep context runs.
  - Test: Assert `compute_ready_hits / routed >= 0.990` in 100% of 128-token windows; verify memory stability.
  - Status: not started. Commit: none.

- [ ] **T6 — Phase 3: 500-Prompt Audit, Full Acceptance Verification & Handover.**
  - Files: `spec/splash-expert-cache-large-scale-99/evidence/phase3_results.md`, `spec/splash-expert-cache-large-scale-99/handover.md`.
  - Intent: Complete the comprehensive 500-prompt evaluation battery, compile final window pass statistics, verify parity, and generate handover documentation.
  - Test: Full corpus audit asserting 100% per-window compliance ($\ge 99.0\%$ in every window) and zero swap growth.
  - Status: not started. Commit: none.
