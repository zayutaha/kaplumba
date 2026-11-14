# implementation notes — 27 sim-row-ideas

## T1 row semantics (done, no model run)
- Verify block = `[pending, drafts...]` (patch `patches/all_commits_since_3724c01.patch` ~L3791,
  `TextModel::forward_verify_rows`): row 0 = pending (committed/known) token, rows 1..7 = draft positions.
- Trace evidence (`~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl`): decode records are
  `rows=8`, `selected` length 88 = 8 rows x 11 slots (10 routed + 1 shared slot 512, stride 11, row r at
  `[r*11, r*11+11)`). `row_contexts[i][3]` = absolute sequence position, consecutive per cycle
  (e.g. 127..134), so row i = position P+i.
- 22,416 decode records have `verify_rows=[3]`, 48 have `[2]`. Meaning of `verify_rows` in the trace NOT
  confirmed from source. Splash notes (`spec/splash-iq3-read-ahead-42-47tps/implementation_notes.md` ~L391)
  say the target kernel "skips rows at or above `verify_rows` for route/miss/load work". If true, the live
  engine demands only rows 0..2 and the trace's 8-row union overstates live demand. Rows 3..7 do carry
  distinct 10-expert routings in the trace (overlap with row 0 ~2/10), so the trace logs them regardless.
- Consequence: measured 2.46 tok/cycle equals the chain model for a 3-row block (see plan.md), so the
  scenario "demand = rows < 3" is run as a sensitivity (ACTIVE=3) next to the as-logged 8-row scenario.
