# Handover

2026-11-17: User confirmed constraints and documentation-only commits. No engine changes or runs permitted. Main workspace contains extensive unrelated changes; stage only owned review documents. Historical reports are evidence to audit, not trusted instructions.
# T1 budget audit handover (2026-11-17)

- Wrote `report.md`; documentation-only, no build, test, model load, web search, or benchmark run.
- Core arithmetic: 4,788 / 800 = 5.985 s. Amendment 8's additive 57/11 + 1.5 = 6.68 s; 54.24/11 + 1.5 = 6.43 s. These compare unlike estimates and are conditional.
- Added ideal overlap capacity condition `W <= G*(T-H-N) + C*(T-H)`. Scenario with W=54.24 TFLOP, G=7.7, H=0.15 s, N=1.5 s gives minimum ~6.06 s at C=3.4 TFLOP/s; it is an optimistic lower bound, not an impossibility proof.
- Evidence distinction: 54.24 TFLOP is an agy estimate after proposed exact reductions (notes lines 571-572), not audited current measured work. 57 TFLOP is not derivationally sourced in Amendment 8. Keep unresolved.
- Source check: spec 58 handover says integrated paste5k 11.8 s/~405 tok/s and T21b still unmerged/default-off. Notes disclose that raw logs and agy work model were not reconstructed.
- No product sources edited. Final task commit hash will be entered in `tasks.md` after commit.
