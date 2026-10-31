# Evidence: T4 Verify-Gated Target Scoring and State Advance

## 1. Objective
Validate that verify-gated target scoring and state advance achieve strict token equivalence against pure autoregressive greedy generation across 512 tokens with zero output divergence (zero quality loss), and verify live speculative acceptance telemetry on the running model.

## 2. Test Execution & Results

### Equivalence Test across 512 Tokens (Normal Mode)
- **Tokens Verified:** 512
- **Matching Tokens:** 512 / 512 (100.00%)
- **Output Divergence:** 0 tokens
- **Simulated Draft Acceptance Rate:** 72.66%
- **Result:** **PASS** — Strictly identical output to sequential pure greedy decode.

### Fail-First Sabotage Test (AGENTS.md §3.4)
- **Sabotage Mechanism:** Forced candidate acceptance when proposed token mismatched the target greedy argmax at position index 2.
- **Sabotaged Matching Tokens:** 488 / 512
- **Sabotaged Divergences Detected:** 24 tokens
- **First Divergence Detection:** Token #15 (`expected 20802, got 19148`).
- **Sabotage Conclusion:** **PASS** — Test harness reliably detects token divergence and rejects corrupted verification logic.

### Live Server Speculative Telemetry Check
- **Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS` on port 18765
- **Prompt:** "Output the lowercase alphabet with spaces between letters."
- **Cycles Executed:** 16
- **Drafted Tokens:** 107
- **Accepted Tokens:** 44 (41.12% acceptance on high-entropy sequence)
- **Emitted Text:** `"a b c d e f g h i j k l m n o p q r s t"`
- **Result:** Verification confirmed operational on live Metal engine.
