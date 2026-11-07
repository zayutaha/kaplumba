# SPLASH_MOE_COLUMN_TILE greedy logit drift (cand-gpu3)

These are greedy multi-turn runs, base vs COL, with per-token top-5 logits dumped to /tmp/topk-{base,col2}.jsonl.

- The first token difference is at row 83 (position 131). Base gives 78229 at 19.756 vs 279 at 19.730, a 0.026 near-tie, and COL flips it.
- Drift over the shared top-5 entries before the divergence: median 0.045, p99 0.45, max 1.44.
- Waiver threshold: about 0.11 max diff. **COL FAILS the rounding waiver.** The drift is too large to be accumulation-order-only, which suggests a bug or a precision difference.
- Status: not shipped. Fix it before any re-test.
