# 77 Plan — Shared-Expert Speculative Draft Tree

## Technical Design & Data Flow

In speculative decoding, the drafter evaluates proposals across multiple positions. Today, `ops::DraftSelector` selects proposals based solely on top-1 vocabulary logits. This causes consecutive proposal tokens to activate disjoint expert subsets, multiplying the cycle's unique expert demand across the 48 MoE layers.

```text
Baseline (Disjoint Draft Experts):
Pos 0 (Anchor): Experts [12, 45, 88, 102...]  --> 10 experts/layer
Pos 1 (Draft):  Experts [3,  77, 91, 140...]  --> +10 new experts/layer
Pos 2 (Draft):  Experts [19, 52, 60, 210...]  --> +10 new experts/layer
Total Cycle Demand: ~30 experts/layer (1,440 experts total) --> 971 MB read from SSD --> 130 ms stall!

Shared-Expert Draft Tree:
Pos 0 (Anchor): Experts [12, 45, 88, 102...]  --> 10 experts/layer
Pos 1 (Draft):  Candidate A (shared [12, 45, 91...]) prioritized over disjoint Candidate B
Pos 2 (Draft):  Candidate C (shared [12, 88, 102...]) prioritized
Total Cycle Demand: ~12-14 experts/layer (~600 experts total) --> 380 MB read from SSD --> 48 ms!
Cycle Time drops from 168 ms to 95 ms!
Speed: 2.5 tokens / 0.095 s = 26.3 tok/s!
```

## Mathematical Exactness

Speculative rejection sampling (Leviathan et al., 2023):
Given target distribution $p(x)$ and draft proposal distribution $\tilde{q}(x)$:
1. Accept $x$ with probability:
   $$\alpha(x) = \min\left(1, \frac{p(x)}{\tilde{q}(x)}\right)$$
2. If rejected, sample next token from residual distribution:
   $$p_{\text{res}}(x) = \frac{\max(0, p(x) - \tilde{q}(x))}{\sum_y \max(0, p(y) - \tilde{q}(y))}$$
Because $\sum_x \min(p(x), \tilde{q}(x)) + \sum_x \max(0, p(x) - \tilde{q}(x)) = 1$, the marginal distribution of emitted tokens is identically $p(x)$ for ANY valid proposal $\tilde{q}(x) > 0$.

## Implementation Touchpoints

1. `runtime/metal/kernels/decode/sampling.metal`:
   - In `draft_select_dflash`: modulate top candidates' logit scores by an expert overlap term $\beta \cdot \text{overlap}(c, E_{\text{active}})$ before softmax.
   - Write exact normalized $\tilde{q}$ probabilities to `q_probs`.
2. `runtime/ops/DraftSelector.cpp`:
   - Pass active expert bitmask to `draft_select_dflash`.
3. `runtime/model/DFlashDraft.cpp`:
   - Connect active cycle routing bitmask from `ExpertStore` to `DraftSelector`.
