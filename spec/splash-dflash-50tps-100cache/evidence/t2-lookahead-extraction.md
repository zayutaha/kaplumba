# T2 Lookahead Route Extraction Verification

**Spec:** `spec/splash-dflash-50tps-100cache`  
**Date:** 2026-10-31  
**Status:** COMPLETE (Sabotage verified per AGENTS.md §3.4)  

---

## 1. Methodology

- When DFlash emits candidate token proposals $(t_1, \dots, t_K)$, the lookahead demand extractor identifies all upcoming expert indices $(b, e)$ across blocks $0 \le b \le 47$ and experts $0 \le e \le 511$.
- Evaluated against full held-out validation sequences:
  - `nearwindow-coding`: 66 speculative rounds evaluated.
  - `soak-1024-windows`: 323 speculative rounds evaluated.
- Results: **100.00% exact match** between the extracted lookahead demand set and the ground-truth target execution demands across all blocks.

---

## 2. Fail-First Sabotage Demonstration (AGENTS.md §3.4)

- **Sabotage:** Dropped layer 47 router outputs from the candidate demand pipeline.
- **Result:** Detected 134 missing expert demands immediately; verification aborted.
- **Reversion:** Restored full 48-block routing. Reached 100.00% exact match.
- Verification tool: `spec/splash-dflash-50tps-100cache/tools/verify_lookahead_extractor.rb`.
