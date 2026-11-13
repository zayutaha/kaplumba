# splash-drafter-whatswrong — research spec
## Goal
Three drafter fine-tunes failed (latest ft3: val CE −10% but held-out tau 2.685→2.707, +0.8%; spec/splash-drafter-ft3/evidence/result.md; postmortem spec/splash-drafter-postmortem/evidence/postmortem.md). Find what we are doing WRONG in training, with a cheap check per hypothesis, and produce a corrected recipe that can plausibly give ≥+15% held-out tau.
## Hypotheses to check (each: evidence file:line or a measured number; verdict confirmed/refuted)
H1 Update too small: LoRA r=32, lr 3e-5 is ~5–10x below usual LoRA lr. Measure LoRA weight-delta norm vs base weight norm; check which modules got LoRA (attention only? MLP? lm_head/embeddings frozen?). Does tau change at all at 10x lr on a short run?
H2 Wrong target distribution: acceptance under exact sampling = Σ min(p_target_processed, q_draft). The chat uses temp 0.7, top_p 0.8, top_k 20, PRESENCE PENALTY 1.5. Does the dump store raw logits or the processed (penalised, truncated, tempered) distribution? Does the drafter at serve time sample with the same processing (SPLASH_DRAFT_MATCH_SAMPLER)? Is training targeting the same distribution acceptance is computed on? Presence penalty 1.5 is large — quantify how much it moves mass.
H3 Wrong objective: CE/KL vs acceptance. Compute offline whether ft3 lowered KL but not TV (1−Σmin). Propose direct TV/acceptance loss (as in DFlash/EAGLE-style training) and per-position weighting for positions 2–7.
H4 Feature mismatch: the drafter (incoai DFlash2) was trained on the original BF16 target's hidden states; ours is an abliterated IQ3_S target. Are the dumped hidden-state layers exactly the ones the drafter consumes at serve time, same normalisation, same position ids/anchor convention? Any train/serve mismatch (block masking, anchor token, positions offset by 1)?
H5 Multi-turn / context: real chat is multi-turn with long context; data is mostly single-turn (43/210 multi-turn). Does held-out tau differ for multi-turn vs single-turn, early vs late positions in a reply? Does the training sample long contexts or truncate?
H6 Data/eval sanity: is the offline evaluator using the processed distribution (H2) and the same R as online? Is val really disjoint by prompt?
H7 Anything else found (e.g. frozen parts that matter, LayerNorm, dropout on, bf16 underflow in LoRA, gradient not reaching positions >1).
## Restrictions
Research; small offline experiments allowed (short training runs ≤20 min each, offline eval), ≤1 short engine run via lock if essential. No changes to splash-chat. Kill only own PIDs.
## Deliverable
evidence/findings.md: plain-language "what we did wrong" first, ranked by evidence; table H1–H7 verdicts; corrected recipe for attempt #4 with expected gain and a kill gate; whether more/multi-turn data is needed.
Sources: ~/.kaplumba/scratch/draft-ft/ (ft3/run1, collect/, Q1-training-code.md, T*-result.md), data200k dump, original drafter ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2(.orig), engine draft code in ~/.kaplumba/dev/wt-stack (grep DFlash/draft).
