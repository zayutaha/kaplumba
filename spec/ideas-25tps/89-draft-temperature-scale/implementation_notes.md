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

## 2026-11-24 T4 ABAB ×4 (`wt-85-ssd/out/s89/abab/`, build-wt85b, all arms spec-88 ON, RO off) — KEEP scale 1.2
median of per-run medians | per-run | mean tok/cycle | fp_peak | fp_steady
- S88 1.0: 12.02 | 11.9 12.1 12.25 11.95 | 2.58 2.55 2.62 2.52 | 11.79–11.82 | 10.67–10.68
- T120:    12.78 | 12.65 12.95 12.9 12.35 | 2.62 2.60 2.60 2.65 | 11.79–11.81 | 10.68
- T150:    12.32 | 12.2 12.3 12.6 12.35 | … | same
- T200:    11.82 | 12.3 11.6 11.6 12.05 | 2.62 2.80 2.70 2.62 | same
T120 − S88 = +0.76 (+6.3%); every T120 run (min 12.35) > every S88 run (max 12.25). Memory unchanged.
τ (mean of per-turn tok/cycle) rises only ~+0.05; T200 has the highest τ yet is slowest → the gain is not mean τ.
Mechanism unresolved (agy's cycle-variance story is a GUESS); verify-row choice reads confidence at T=1, so the q
temperature changes acceptance per row without changing rows scheduled. Not needed for KEEP.
Exactness: sampled — distribution-exact by construction (draw and verify read the same q_probs, any q>0 on the 16
candidates; residual from p−q). Greedy — temperature 0 lanes: 0×1.2 = 0 and sampling_mask unset, identical path.
T2 identity run NOT done separately (owed if deployed as default).

## 2026-11-24 T2 greedy identity, combined flags (`wt-85-ssd/out/s89id/`, build-wt85b)
OFF (defaults) vs ON (FLOOR_LANES=1 + STREAM_ALL_BLOCKS=1 + DRAFT_TEMP_SCALE=1.2): short, chat4, mid, paste5k — all
4 MD5 bit-identical (PASS). Harness sensitivity: same harness as spec 88 T3 (its sabotage note applies; a code-path
sabotage remains owed before default-on). Sampled exactness rests on construction (draw and verify share q_probs).
