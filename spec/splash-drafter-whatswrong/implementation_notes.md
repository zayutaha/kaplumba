# implementation_notes (research spec: what went wrong in drafter ft1-ft3)

Scripts (run with /usr/bin/python3, which has mlx; -I hides user site and breaks the import):
- evidence/h1_lora_delta.py : LoRA delta norms per checkpoint vs base weights (36 modules)
- evidence/h2_dump_stats.py : presence-penalty overlap, request spans, prompt-prefix leakage on data200k dump

## Hypothesis verdicts
| H | Verdict | Key number / file:line |
|---|---|---|
| H1 lr too small | Refuted as main cause | mean |dW|/|W| = 0.95% at last (0.55% step1000, 0.93% step10000); CE -10%; ||B_last-B_10k||/||B_last|| = 18%. 10x-lr run NOT done. |
| H2 target distribution | Confirmed as target property; tau effect unproven | DraftDump.cpp:105-106 (verifier p includes presence penalty). 200,458 decode samples: top-1 already emitted 51.7%; mass on emitted top-32 tokens mean 0.515 (median 0.62). Shipping preset leaves SPLASH_DRAFT_MATCH_PENALTIES unset. Penalty-on A/B: acceptance 73.3% vs 75.4% (spec/splash-sampled-tgs/evidence/draft-penalties2-ab.md). |
| H3 objective | Confirmed | run1_history.json: val KL 4.733->3.606 (-24%), CE 3.613->3.250 (-10%), tau(R=4) 2.685->2.707 (+0.8%). loss.py:161-183: tau uses verify_rows_cap=3 and top-16 q; loss.py:logits[:,1:8] equal weight on 7 positions and full vocab. |
| H4 feature mismatch | Refuted for decode | T1-review.md sec 1-2 PASS for decode (record = token at p, feature of p-1). Prefill bugs fixed in T1b (6c90fc3). Parity only checked on pilot. |
| H5 multi-turn/context | Partly confirmed (coverage gap) | request spans median 989, p90 1137, max 1700 tokens; 2048 window never reached. 272 of 272 requests have distinct 64-token prompt prefixes, so multi-turn cannot be identified in the dump. Per-position tau not measured. |
| H6 eval sanity | Mostly refuted | split by request_id (ft3_train.py:43-52); 0 of 27 val requests share a 64-token prefix with train. Val set is only 27 requests / 200 samples: too small to resolve 1%. |
| H7 other | Mixed | CE on raw logits (T=1) mixed with KL on logits/0.7 (ft3_train.py:76): confirmed, effect unmeasured. LoRA dropout 0. Adapters saved fp32, no bf16-underflow evidence. |

## Ranked "what we did wrong"
1. Optimised a proxy (CE/KL over 7 positions, full vocab) that the engine metric does not use (3 proposals, top-16 candidates, chained).
2. Ran 12k steps after the curve was flat (tau 2.680 at 2k, 2.707 at 12k) for 47 min.
3. Equal position weighting: positions 4-7 carry about 4/7 of the gradient but cannot change tau(R=4).
4. Mixed temperatures inside one loss (CE at T=1, KL at T=0.7).
5. Target includes a history-dependent presence penalty the drafter cannot see (52% of positions).
6. Training contexts stop at ~1.7k tokens; no multi-turn identification.
7. Validation too small (27 requests); the +0.8% and -0.3% readings are within noise (no SE computed).
8. Offline baseline 2.685 vs online median 2.50, plus baselines 2.058 / 2.38 / 2.90 and gates +15% / 2.40 never reconciled.

Dataset size does not explain ft3: it used the 200k-token dump (about 10x the pilot) and tau stayed flat.

## Corrected recipe for attempt #4
1. Baseline first: step-0 tau(R=4) on the offline evaluator and on 60 engine prompts (ABAB). Write one baseline and one gate into spec.md.
2. Objective: acceptance surrogate on positions 1-3 only. loss = -sum_k w_k sum_{x in top16(q)} min(p_k(x), q_k(x)), w_1=1, w_2=alpha_1 (detached), w_3=alpha_1*alpha_2 (detached); q at T=0.7, top-k 20, top-p 0.8 as the engine. Small KL term (0.1). Drop CE or compute it at T=0.7.
3. Zero-training check: offline acceptance on positions 1-3 with and without the penalty applied to q. If the gap is large, consider a dump with pre-penalty logits.
4. Data: +~100k tokens with >2k-token spans and at least 50 identifiable multi-turn conversations; hold out >=100 requests.
5. LoRA r=32, lr 3e-5 cosine, stop near 2,000 steps; early-stop on held-out tau(R=4).

Expected gain: realistic +5 to +10% offline. +15% needs positions 2-3 acceptance up about 0.1; treat as stretch.
Kill gate: (a) after 2k steps tau gain < +3% over step 0 on >=100 requests -> kill; (b) offline >= +10% but online ABAB < +5% -> kill and fix evaluator; (c) held-out CE rises while train falls at best checkpoint -> kill (T5b mode); else go to full run and online check.

## Not done
- 10x-lr run (H1): not run; weight change already shows the update is not too small.
- Per-position and multi-turn tau split (H5): needs a model forward on val (~20 min); first step of attempt #4.
- Standard error on tau: needs per-request bootstrap on ft3 val output.
- findings.md was not written as a standalone report (agent rule); this file and the final report carry the findings.
