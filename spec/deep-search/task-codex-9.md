Finish spec/deep-search T5 + T6 (read WORKER-RULES.md; worker_report.md has the last run's state). The battery (40 questions), drive.cjs, run_batch.cjs, run_gateway.sh, stop.sh and score.py exist. Start immediately.

1. The "nosearch" variant searched because Studio's academic-web-first policy uses web tools even with Search off (by design). Define nosearch as: no tools offered at all. In drive.cjs, for nosearch, set `TOOLS = []` in the page (page.evaluate) before sending, so the request carries no tool schemas, and verify from the captured request bodies that no `tools` field was sent and no /studio/tool call happened; fail the run otherwise. Record the definition in implementation_notes.md.
2. score.py: real argparse (--help works, exit 0), args: variant(s), --battery, --runs-dir.
3. Run the nosearch baseline for all 40 questions (≤ 2 concurrent), score it, write battery/baseline.jsonl (id, correct, score, notes). Replace every question the model already answers correctly without search with a new verified one in the same area (web search to verify), re-run nosearch on the replacements, and repeat until no battery question is answered correctly without search. Keep ≥ 8 per area.
4. Smoke: 2 questions each for wide and deep (deep auto-approves the plan; record plan source model vs fallback), score them.
5. Tick T5/T6 in tasks.md, notes (timings, DDG failures, plan-fallback rate), worker_report.md. Stop the gateway/browsers.

RESUME NOTE: the previous run of this task was stopped on purpose (the user needed the engine for 2 hours). 20 nosearch runs already exist in harness/runs/nosearch/: keep them, run only the missing questions, then continue with steps 3–5.
