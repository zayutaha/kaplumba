# 84 Implementation Notes — Handover Log

## 2026-11-22: Spec 84 Initialization
- User Mandate: Memory strictly $\le 10.70\text{ GB}$ steady-state footprint (`--expert-memory 4950M`). No RAM expansion. Path A: Maximize exact software throughput toward ~13.8–14.1 tok/s ceiling.
- Worktree: `~/.kaplumba/dev/wt-77-draft` (branch `agent/77-shared-draft`, clean build `build-wt77`).
- Levers addressed:
  1. $k$-contiguous expert projection emission order in `ExpertStore.cpp`.
  2. Exploration spike clamp in `VerifyBudget.hpp`.
  3. Victim tie-break refinement in `GlobalSlotPool.hpp`.
