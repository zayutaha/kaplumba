Feedback:
- Idea 1 (residency-steered drafts) is already bounded by spec 44: realistic ~2%, ceiling 6.5%. Killed.
- Idea 2 (idle-turn warm) was specced in spec 14 but never built.
- Block verification has never been tried here.

Data limit for the block-verify replay: our dumps store, per cycle,
- the drafter's q over 16 candidates at positions 1..7, and
- the verifier's post-filter p over those 16 candidates at positions 1..4, conditioned ONLY on the actually drafted prefix.
There are no target probabilities for alternate prefixes.

Live verify today:
- the engine verifies a fixed K-row block (best K from the ledger, typically 3-4);
- rows are paid for whether accepted or not;
- the draft is sampled from q.

Questions (<=350 words):
1. Exact formula for block-verification expected accepted length using only p_i(.), q_i(.) along the drafted path. Is that sufficient, since block verification only uses the drafted path's p/q plus residuals? Give the per-sample estimator I can Monte-Carlo from these dumps (draw X_i ~ q_i, need p_i at the drafted X_i only?). Say what is missing if anything.
2. For idle-turn warm: the 4.3 GB arena plus ~4.7 GB of page cache already hold the last turn's experts. Where would the gain come from? Give the precise measurable quantity (e.g. SSD bytes in the first N tokens of turn 2 vs steady state) that decides it.
