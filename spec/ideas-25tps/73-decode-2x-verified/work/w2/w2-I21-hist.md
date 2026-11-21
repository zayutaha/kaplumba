verdict: SURVIVES (core Δunion=0 RRSw) — the two row-adding sub-mechanisms inherit the old tree/sibling kills and must be stripped.

killing fact (if KILL): none found. No engine code/flag implements RRSw; shipped acceptance is single-candidate `if (!(uniforms[...] * q < p)) break;` — `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/metal/kernels/decode/sampling.metal:1660-1672`. The only sampled-verify flag present, `SPLASH_VERIFY_SEQUENTIAL_SAMPLED`, is a row stop rule, not multi-candidate acceptance — `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/model/VerifyBudget.hpp:122-138`. Repo-wide grep of `wt-59-t4i`, `splash-exact`, `wt-70-t7`, `wt-70-t10` found zero RRSw/"without replacement"/multi-candidate code.

recomputed gain (physics angle): N/A for history; the gain inputs are historical, not recomputed here. Provenance check: ×1.10 is τ(k=4,W=4)=2.6093 / τ(k=1,W=4)=2.3716 — both labeled **ESTIMATE** (W≥3), only W=2 is DERIVED exact level-1 — `/Users/zayaantaha/.kaplumba/dev/wt-70-t7/out/summary.md:3,15,29,42-43`. At the shipped ~2.3 adaptive rows (FACTS.md:15) the same table gives +4.2% (W=2: 1.7842/1.7131) to +7.5% (W=3: 2.2919/2.1329) — summary.md:13,20-22,27-28. Labels: DERIVED ratios over ESTIMATE cells.

what would prove it offline (if SURVIVES/UNSURE):
1. Re-run `~/.kaplumba/dev/wt-70-t7/bench/multicand_bound.py` on `~/.kaplumba/data/draft-proofreader/` at the shipped preset, W=2,3, k=1 vs k=4 → honest τ ratio (dataset present: FACTS.md:104-106).
2. Assert Δunion=0: on `69…/t3/oracle/routes.jsonl`, for each accepted row compare the candidate token's expert set via `inverse` to today's selected token's set; count distinct pairs/cycle vs the ~2064 cliff (FACTS.md:92,101-103).
3. Record the ratio; feed frame.tps() with B flat (physics killer's sketch) — no model run.

notes:
- Spec 70 did the offline bound only (T7); T10/T11/T12 (tree mask, engine acceptance, memory proof) were never done — `70-sixteen-at-10gb/tasks.md:18-21` all unchecked, `70-sixteen-at-10gb/implementation_notes.md:44-61` STOP. No engine or live measurement of RRSw exists anywhere.
- Old kills hit wider rows/tree branches: D15 union 21.8→45.5 experts (2.09×), +0.5–0.6 GB/cycle — `work/w0/w0-F8d-a.md:19`; cycles 112→237 ms — `work/w0/w0-F8c-b.md:15`. Neither touches fixed-row Δunion=0 RRSw.
- Changed condition is explicit: trees were dead in spec 67 but spec 73 allows multi-candidate verify — `work/w0/w0-F8c-c.md:83`, `spec.md:20`. The 70 "likely NO-GO" was W=8 needing T(W=8)≤196 ms — `work/w0/w0-F8c-a.md:96`, not applicable at flat rows.
- Invariants do not block the core: 8-row tile / kSampledMaxRows=4 (FACTS.md:75) unchanged; all 16 candidates already materialized (FACTS.md:74; sampling.metal:1661-1663) and the residual already subtracts every candidate (sampling.metal:763-769); union flat → no 2064-pair cliff; ~0 MB.
- Sub-mechanisms "byte-gated extra sibling node" (GB1-05) and "resident-candidate ordering" (GB2-03) add verified rows/candidate unions; with flat bytes violated they are D15 again (FACTS.md:119) — kill them before the stack forecast.
- Main uncertainty is historical, not fatal: the τ lift above W=2 is ESTIMATE and positions 5–7 were never live-verified (summary.md:3,14-19; FACTS.md:104-106); no 10.7 GB measurement of any multi-candidate rule exists.
