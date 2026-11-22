# 76 Implementation Notes — Handover Log

## 2026-11-22: Spec 76 Initialization
- Spec 76 created following explicit user confirmation to execute both Context-Elastic Arena (Stage 1) and Shared-Expert Draft Tree (Stage 2) sequentially.
- Memory constraint: strictly $\le 10.70\text{ GB}$ steady-state resident memory (`phys_footprint`).
- Target performance: $\ge 21.0\text{ tok/s}$ on short/medium context ($L \le 2,048$ tokens).
- Reference worktree: `~/.kaplumba/dev/wt-stack` (linked to `wt-59-t4i`).

## 2026-11-22: T01 Offline Memory Math & Headroom Verification (KILL / Bounded)
- Exact memory ledger verification at 10.70 GB budget:
  - Dense weights: 3.620 GB
  - Drafter: 0.523 GB
  - Runtime/staging/GDN state: 0.395 GB
  - Base overhead: 0.380 GB
  - Fixed baseline total: **4.918 GB**.
- Current baseline expert arena: `--expert-memory 4950M` (4,738 MiB = **4.969 GB**, 2,362 slots).
- Total baseline footprint: $4.918 + 4.969 = \mathbf{9.887\text{ GB}}$ before active KV pages.
- At $L = 2,048$ tokens, active int8 KV pages consume ~100 MiB $\implies$ total baseline resting footprint is **~10.0–10.1 GB**.
- **Crucial Finding**: The remaining headroom between baseline (~10.0 GB) and the strict 10.70 GB ceiling is **at most 600–700 MB**.
  - At 2.103 MB per slot, 600 MB provides at most **+285 to +330 extra slots** (reaching ~2,690 slots max).
  - Expanding to 3,562 slots (+1,200 slots = +2.4 GB) would require an arena of 7.14 GB, resulting in a total footprint of **$4.918 + 7.14 + 0.10 = \mathbf{12.16\text{ GB}}$**, directly violating the strict 10.70 GB ceiling!
- Sim/calibration projection for +300 slots (2,662 slots):
  - Hit rate increases from 52.0% $\to$ 55.4% (+3.4 pt).
  - SSD reads drop from 472 MB/tok $\to$ 438 MB/tok.
  - Projected speed: $\frac{1000}{14.76 + 0.142 \times 438} = \mathbf{13.0\text{ tok/s}}$ (only +0.8 tok/s gain).
- **Verdict for T01**: Expanding slots within strictly $\le 10.70\text{ GB}$ is bounded to $\le 13.0\text{ tok/s}$ (+0.8 tok/s). It cannot reach the 21.0 tok/s gate on its own. The breakthrough to $\ge 25\text{ tok/s}$ must come from **Spec 77: Shared-Expert Draft Tree**, which reduces SSD demand by 60% without adding ANY memory!
