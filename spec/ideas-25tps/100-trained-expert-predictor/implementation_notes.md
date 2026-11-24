# implementation notes
- T1/T2 worker: SPLASH_HIDDEN_TRACE (bf16 router input per live decode row; join on request,cycle,position,block);
  agent/100-pred ba487cf. T3 runs (MEASURED): train 6 prompts × 192 tok, test 6 DIFFERENT prompts; ~384 MB hidden each.
- T4 (MEASURED, held-out test prompts, per-row recall of the true top-10 of block L+k, mean over blocks):
    today's lookahead k=1 (router_{L+1}(h_L)):   @10 66.6%   @16 79.5%
    trained ridge (PCA128) k=1:                   @10 41.7%   @16 50.4%     k=2 38.6/47.2  k=3 37.1/45.5  k=4 36.7/45.1
    today + 0.25·ridge (best blend):              @10 66.8%   @16 81.4%  (+0.2 / +1.9)
    frequency prior (no input):                   @10  8.5%   @16 12.5%
- VERDICT: NO-GO. The model's own next router is already a strong predictor (67% / 80% per row); a predictor trained
  on ~1k rows/block is far worse and blending adds ≤ 2 pts. Multi-layer-ahead trained recall (37% at k=4) is too
  imprecise to prefetch with an SSD-bound budget (depth 2/3 already lost 10%). The "1/3 unpredicted" share is a
  budget/timing limit of the prefetch (limit 12/block), not a predictor-quality limit.
