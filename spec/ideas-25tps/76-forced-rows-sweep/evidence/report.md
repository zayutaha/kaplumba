# Spec 76 report — forced-rows sweep (coordinator-written; worker report write was refused)

Worker: Haiku, 2026-11-22. Knobs are in `evidence/knobs.md`. Per-arm data is in `evidence/runs/<ARM>/{analysis.json,split.txt}`.
Coordinator re-check: physical MB/cycle re-read from every `split.txt` (fast-gbps 6), all match the table.

| arm | rows K | τ | MB/cycle | experts/block | tg/s (median of 4 turns) |
|---|---|---|---|---|---|
| S_K1 | 1 | 1.000 | 362.6 | 10.0 | 8.49 |
| S_K2 | 2 | 1.789 | 646.4 | 16.3 | 10.23 |
| S_K3 | 3 | 2.384 | 847.3 | 21.7 | 10.81 |
| S_K8 | 8 | 3.193 | 1772.9 | 43.1 | 6.94 |
| S_REF (shipped adaptive) | ~2.55 | 2.269 | 746.7 | 18.5 | 11.16 |
| G_K8 greedy | 8 | 3.452 | 2016.9 | 42.9 | 7.20 |
| G_REF greedy adaptive | — | 2.333 | 741.0 | 18.0 | 11.25 |
| S_RELAX (DRAFT_MATCH_SAMPLER=0) | — | 2.155 | 707.4 | 17.6 | 10.64 |

- **Sampled K=8 survival P(acc ≥ j), j = 1..7:** 0.760, 0.495, 0.322, 0.230, 0.173, 0.128, 0.086. Conditional α is 0.76 / 0.65 / 0.65 / 0.71 / 0.75 / 0.74 / 0.67.
- **Greedy α1:** 0.755 (n = 440, CI ±0.04).
- **Bytes per row:** marginal 283 → 201 → 185 MB per added row (K = 1→2→3→8). The least-squares fit is 222 + 196·K MB. That is about 2× the 100 MB/row Fable assumed. Experts per block grow roughly linearly (10 → 43 at K = 8).
- **Ceiling with a perfect drafter (τ = K)** on the fitted bytes and the ledger: K=4 → 15.3, K=8 → 17.9, K=20 → 20.0, K→∞ → ~21.7 model tok/s. **24 is unreachable at 10.7 GB exact, even with a perfect drafter.**
- **Check A:** triggered (B_phys(8) = 1773 > 1150), so drafter training is not worth it.
- **Check B:** inconclusive (α1 0.755 sits between 0.72 and 0.78). It no longer matters, because Check A gates it.
- **Draft filter:** no draft top-p or temperature knob exists. SAMPLER=0 is worse.
- **Caveats:**
  - Each K is one rep.
  - The K=8 split covers 153 of 481 cycles because of the trace cap.
  - K=4–7 cannot be forced in sampled mode.
