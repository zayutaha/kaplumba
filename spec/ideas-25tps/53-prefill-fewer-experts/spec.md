# spec/ideas-25tps/53 — fewer routed experts during prompt reading (user request 2026-11-16)

## Goal
Measure how far the number of routed experts per token can be cut during prefill (long prompts only; decode and verify keep
all 10) before answers change, and what it buys in prefill time. User: "see how many you can reduce without any quality".

## Restrictions
- Decode, verify and short prompts (< 512 rows) unchanged. No new hardware. Memory must not rise.
- Quality is judged against the 10-expert engine. Any k is reported with its measured drift; none is adopted silently:
  the standing rule is greedy identity, so a k that changes answers needs the user's explicit call.

## Requirements
- R1 SPLASH_PREFILL_EXPERTS=<k> (experiment): top-k_eff of the router's 10, softmax renormalized over k_eff, others weight 0.
- R2 Quality harness: 8 long prompts (paste 1.5k-5k tokens, several tasks), greedy, 64 tokens, top-5 logits per token
  (SPLASH_DUMP_TOPK); per k: exact-match count, first divergence, first-token top-1 agreement and logit deltas.
- R3 For the k values that pass, a real speed build (routes past k not computed) and ABAB timing.

## Acceptance
Table k = 10, 9, 8, 7, 6 (and lower if 6 is clean): quality metrics, then speed for the survivors. User decides.
