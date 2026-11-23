Read WORKER-RULES.md first. Spec folder /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/87-agy-idea-loop/ — read
implementation_notes.md fully (round 1–4 verdicts, census, the Q2 ledger: 18 tok/s needs physical SSD MB/cycle
684 → ≤450–506 at τ 2.6, or equivalent).

Round 5 — ideas only (no edits, no runs, no builds). Write out/r5/ideas.md.
CLOSED families (do not propose anything inside them; each has a measured kill): cache replacement policy incl. global
arena (ceiling 545 vs 553 now); any next-cycle/draft-guided retention or prefetch (spec 27: perfect next-cycle oracle
+3.5%); route predictors F1–F6, token tables, Markov, cold-score (spec 73); seam prefetch (0.17 ms); lossless recode
(ratio 0.99); layout/coalescing (spec 74/83); page-cache pollution (census: none); draft temperature (done); verify
row count (VerifyBudget online); multi-candidate at flat rows (spec 86); self-draft (spec 04); retraining; KV quant;
any quality loss; any memory increase; any new hardware.

For each idea you MUST first give its ORACLE CEILING — the best tok/s if it worked perfectly — with arithmetic on the
ledger tok/s = τ·1000/(MB_phys/4.25 + idle_ms) (τ 2.6, MB 684, idle 25–40). Drop any idea whose ceiling is < 14.
Then: mechanism, why it is outside every closed family, evidence path, cheapest decisive test, files.
If you conclude no exact idea can reach 18 on this box, say so plainly with the strongest argument, and list the
3 ideas with the highest ceilings anyway. Stop when out/r5/ideas.md is written; 5-line summary.
