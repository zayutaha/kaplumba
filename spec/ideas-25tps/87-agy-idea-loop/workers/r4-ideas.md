Read WORKER-RULES.md first. Spec folder: /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/87-agy-idea-loop/ (read
implementation_notes.md: round 1–3 verdicts). Also read specs 88, 89, 90 implementation_notes.md in
/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/.

Round 4 — analysis + ideas only (no code edits, no model runs, no builds). Write out/r4/ideas.md.
State (MEASURED): 11.8 → 12.95 tok/s tg4 (spec 88 floor+stream-all, spec 89 draft temp ×1.2). Goal 18, exact,
≤10.70 GB steady, no new hardware, no retraining, no extra verify rows (each ≈196 MB).

Q1 (data, do this first): spec 89 ABAB shows tok/s and mean tok/cycle are decoupled (T200 highest τ, slowest; T120
fastest at ~flat τ). Using the run directories out/s89/abab/*/ and out/s89/screen/*/ (result.json done_lines, server.log
`[lookahead]` lines: MB/token, unused, late), compute per arm: tokens/cycle, MB/token, cycles/s, ms/cycle, and decompose
the tok/s change into (τ) × (1/ms per cycle) × (MB per cycle). Say with numbers what actually moved. Do the same for
spec 88 bench (out/s88/bench_s88b/). No guesses — if a field is missing, say so.
Q2: From Q1, where are the remaining ms per cycle going (SSD bytes / GPU compute / idle)? Use the P0 ledger
tok/s = τ·1000/(MB_phys/4.25 + idle_ms) and say which term must move by how much to reach 18.
Q3: ≥6 ideas targeting the term from Q2, each: mechanism, evidence path, closest killed idea and difference,
DERIVED/GUESS tok/s, cheapest test, files. Ranked by gain ÷ cost. Ideas that only re-tune temperature or VerifyBudget
priors are not wanted (temperature family done; VerifyBudget already refits online).
Stop when out/r4/ideas.md is written; 5-line summary.
