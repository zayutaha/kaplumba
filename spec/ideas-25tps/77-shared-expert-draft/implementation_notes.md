# 77 Implementation Notes — Handover Log

## 2026-11-22: Spec 77 Initialization
- Goal: Reach $\ge 25.0\text{ tok/s}$ at strictly $\le 10.70\text{ GB}$ steady-state memory with zero quality loss.
- Core mechanism: Guide speculative draft candidate selection toward tokens sharing active/resident MoE experts, reducing SSD read bytes per cycle from 971 MB to $\le 400\text{ MB}$.
- Mathematical foundation: Speculative rejection sampling guarantees 100% exact output distribution for any proposal distribution $\tilde{q}(x)$.
- Worktree: `~/.kaplumba/dev/wt-stack` (linked to `wt-59-t4i`).
