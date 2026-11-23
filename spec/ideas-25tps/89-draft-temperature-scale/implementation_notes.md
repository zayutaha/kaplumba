# Spec 89 — implementation notes

## 2026-11-24 T3 screen (`wt-85-ssd/out/s89/screen/`, 3 rounds interleaved, build-wt85b, all arms spec-88 ON)
per-run median tok/s | mean tok/cycle | fp_peak GB
- S88 (scale 1.0, no RO): 12.1 12.1 12.1 | 2.62 2.55 2.55 | 11.80
- RO  (1.0 + RESIZE_ORDER): 12.15 12.3 12.1 | 2.58 2.62 2.60 | 11.89
- T070: 12.2 12.25 12.55 | 2.65 2.70 2.62 | 11.88 (RO on)
- T085: 12.1 12.05 12.0 | 2.62 2.70 2.62 | 11.88 (RO on)
- T120: 12.8 12.7 12.9 | 2.55 2.67 2.57 | 11.89 (RO on)   ← +0.7, every round; τ not visibly higher (mechanism TBD:
  flatter q changes which candidates are drawn; verify rows chosen from confidence at T=1, unchanged)
T4 ABAB: S88 / T120 / T150 / T200 ×4, RO off → `out/s89/abab/`.
