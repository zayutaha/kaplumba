# Assignment T7 — offline multi-candidate acceptance bound (R5)

Goal: produce the expected accepted-tokens-per-cycle τ for EXACT multi-candidate verification,
so the Phase 2 GO/NO-GO gate (R7) can be decided without any GPU or model load.

## Read first
- Spec: /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/70-sixteen-at-10gb/spec.md (R5, R7) and plan.md step 4.
- Spec 68 dataset format: /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/68-draft-proofreader/tools/analyze_proofreader.py,
  verify_dump.py, collect.py. Data at ~/.kaplumba/data/draft-proofreader/ (draft_reference.bin 7x16 candidates
  with raw logits and q per cycle; chunk-00000.bin has committed tokens / target logits).
- Spec 68 evidence: .../68-draft-proofreader/evidence/t3/t3-report.md for what the dataset supports
  (oracle top-8 τ=4.13 at W5; target token in drafter top-8 in 77-91% of rejections).

## Deliverable (in THIS worktree only)
Create `bench/multicand_bound.py` and run it offline. Write results under `./out/`:
`bound.json`, `summary.md`, `sabotage.txt`.

The script must:
1. Parse the dataset using the exact record format from the spec 68 tools (verify the header and record counts;
   fail loudly on mismatch). Do NOT edit anything under ~/.kaplumba/data/.
2. Implement the exact acceptance rule for k candidates per position: draw k distinct candidates WITHOUT
   replacement from the drafter distribution q (with the draft's own top-k ordering as tie-break), then
   apply recursive rejection sampling on the residual: for candidate i, accept with min(1, p_i / q'_i) where
   q'_i is the remaining conditional proposal mass after earlier rejections; on rejection remove that candidate,
   update the residual, and try the next; on acceptance commit that token and move to the next position.
   Cite the rule's exactness argument in summary.md (this is standard rejection sampling with replacement
   removed by conditioning; the accepted distribution is exactly p for any q with q_i>0 wherever p_i>0).
3. Compute τ (expected accepted tokens per verify cycle) for k = 1,2,4,8 and W = 2..8 rows (W = number of
   positions/rows verified per cycle). Use the TRUE target probability p at the parent/anchor level (first
   divergence level exact). Deeper siblings' target p is NOT in the dataset: estimate it from committed-path
   acceptance rates and label those numbers ESTIMATE, not MEASURED. Report both τ and the row count per cycle
   for each (k,W).
4. Self-test of exactness: brute-force enumeration on a small vocabulary (e.g. |V|=6, several random p,q pairs).
   The accepted-token distribution must match p within 3 sigma over 1e6 draws. Include the test in the script
   as `--self-test`.
5. Sabotage: temporarily change the residual update (e.g. do NOT renormalise q after a rejection), re-run
   `--self-test`, confirm it FAILS, record the exact failure message in `./out/sabotage.txt`, then REVERT the
   sabotage. The final script must be the correct version. A coverage claim without this sabotage is invalid.

## Report format
`summary.md`: a table of τ(k,W) and rows/cycle, a plain-language explanation of what τ means (how many draft
tokens a verify cycle commits on average), and the exactness argument. Label every number MEASURED / DERIVED /
GUESS as appropriate. State explicitly which cells are ESTIMATE.

## Hard rules
No GPU, no model load, no engine code changes. Do not git add/commit. Stop when done and report the files
changed, the self-test result, and the sabotage failure message.
