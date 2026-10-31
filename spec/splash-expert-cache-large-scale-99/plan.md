# Technical Plan: Splash Expert Cache Large-Scale 99% Acceptance

## Architecture and Data Flow

```mermaid
flowchart TD
    A["Corpus Generator: 50 / 100 / 500 prompts (English, unexpected, multi-turn)"] --> B["Workload Manifest: workload_manifest.json (lengths 128 to 4K, ctxt up to 64K)"]
    B --> C["Persistent Runner: batch_runner.rb (checkpointing & resume)"]
    C --> D["Splash Engine Process (6,209 slots, --ple-memory 32M, int8 KV)"]
    D --> E["Candidate Admission Prefetch (Trained Checkpoints + Recency Protection)"]
    E --> F["MoE Layer Execution (Zero Routing / Token Changes)"]
    F --> G["Per-Window Accounting: Trace Receipts & compute_ready_hits"]
    G --> H["Acceptance Audit: verify_large_scale.rb (>= 99.0% every window)"]
```

### 1. Workload Generation Architecture
- A deterministic synthetic and curated English prompt generator constructs diverse requests:
  - **Coding:** AST refactoring, low-level systems algorithms, regex engines, compiler passes.
  - **Chat & Instructions:** Step-by-step reasoning, logical riddles, multi-persona dialogues.
  - **Explanations:** Formal mathematical proofs, hardware architecture treatises.
  - **Unexpected / High-Entropy Data:** Raw parser logs, dense JSON/YAML ASTs, compiler stack traces, memory hex dumps, unstructured conversational context shifts.
- Generation depths: 128, 512, 1,024 (1K), 2,048 (2K), 4,096 (4K) tokens.
- Multi-turn accumulating conversations: Each session executes 2 to 8 consecutive turns, carrying forward history up to 64K tokens.

### 2. Runtime Caching & Prefetch Architecture
- **Memory Layout:**
  - Expert Arena: 6,209 slots (8.8 GiB) in unified memory.
  - PLE Memory: 32 MiB.
  - KV Cache: int8 quantized KV (`--kv-format int8`), allowing 64K context to occupy only ~3.0 GiB of RAM.
  - Total process memory stays safely under ~18 GiB, leaving >6 GiB of headroom on the 24 GiB host with 0 bytes swap.
- **Candidate Admission Pipeline:**
  - Neural predictor checkpoints (`candidates-iq2xs-rank8-rw10-serving`) evaluate early router features and nominate top-16 candidates.
  - **Recency Protection (`runtime/model/ExpertStore.cpp`):** Before admitting missing candidates, all upcoming resident candidates are pinned/refreshed in `SlotRecycler`, preventing prefetch-induced eviction of resident working sets.
  - NVMe asynchronous prefetch stages missing candidates before MoE dispatch timestamps.

### 3. File Touchpoints
- `spec/splash-expert-cache-large-scale-99/spec.md`: Formal specification and requirements.
- `spec/splash-expert-cache-large-scale-99/plan.md`: Technical architecture and data flow.
- `spec/splash-expert-cache-large-scale-99/tasks.md`: Task checklist with status and commits.
- `spec/splash-expert-cache-large-scale-99/implementation_notes.md`: Handover log and measurements.
- `spec/splash-expert-cache-large-scale-99/tools/generate_large_scale_corpus.rb`: Multi-domain prompt and session generator.
- `spec/splash-expert-cache-large-scale-99/tools/batch_runner.rb`: Durable, persistent background batch execution harness.
- `spec/splash-expert-cache-large-scale-99/tools/audit_large_scale_acceptance.rb`: Strict per-window 99.0% verification script.

### 4. Requirement to Task Mapping
- **R1, R2, R4 (Corpus, Domains, Multi-Turn):** Task T1 (Corpus generation and manifest builder).
- **R3, R6 (Variable Depths, Persistent Runner):** Task T2 (Durable persistent batch harness and checkpointing).
- **R5 (Model & Predictor Integration):** Task T3 (Runtime engine configuration and memory envelope verification).
- **R7 (Acceptance Gate):** Task T4 (Phase 1 50-prompt validation), Task T5 (Phase 2 100-prompt scaling), Task T6 (Phase 3 500-prompt audit and final handover).

### 5. Risks and Fallbacks
- **Long Generation Time Risk:** Generating 4K tokens at 15 tok/s takes ~270 seconds per prompt.
  - *Mitigation:* The harness writes durable per-request JSONL receipts and supports instant resumption (`--resume`), saving progress incrementally.
- **Context Memory Pressure at 64K:**
  - *Mitigation:* Verified int8 KV caching reduces per-token memory by 50% (~96 KiB -> ~48 KiB/token), keeping 64K context footprint to ~3.0 GiB.
