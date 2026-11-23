# Spec 90 — implementation notes

## 2026-11-24 T3 screen ×3 (`wt-85-ssd/out/s90/screen/`, build-wt85c, spec-88 ON) — KILL
Shader warm-up took 14 s (cache hit; no recompile despite the metallib change).
median | per-run | mean tok/cycle — all fp_steady 10.68, fp_peak 11.78–11.81
- F12 (flat 1.2, via SPLASH_DRAFT_TEMP_SCALE): 12.95 | 12.65 12.95 13.0 | 2.58 2.60 2.67
- RISE 1.0→1.4: 12.35 | 12.35 12.2 12.45 | 2.75 2.60 2.62
- FALL 1.4→1.0: 12.35 | 12.25 12.55 12.35 | 2.62 2.75 2.60
- FRONT 1.2 at pos 1 only: 12.60 | 12.8 12.6 12.5 | 2.53 2.65 2.55
Every profile < flat 1.2 in every round. Flat is the optimum within this family; KILL. Code stays (default 1.0 = no-op)
in wt-85-ssd only; not to be merged.
