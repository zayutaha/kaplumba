# spec 95 — toward a perfect expert cache (10-agent research round)

## Goal
User 2026-11-24: "get it to perfect — deploy 10 agy agents and figure it out". The expert cache (per-layer slots of
streamed MoE experts) today hits ~53–55% at ~45 slots/layer (4.5 GB) on decode; Belady (perfect future knowledge)
hits ~69–70% on the same trace, ~43% vs ~30% at 20 slots/layer (2 GB). A learned next-cycle linear model (spec 94)
gets only +2 pts over the LRFU-like baseline; a 1-cycle oracle is worth only ~+2.3 pts (spec 27). Find what closes
MORE of the Belady gap, offline, with a common evaluation, so the coordinator can pick what to build.

## Non-goals / restrictions
- Offline research only: no model runs, no engine edits, no builds. Python allowed for research tools in your own
  out/ folder (never in engine code). Traces are read-only.
- Cache policy only changes WHEN bytes are read — never values. Any idea that changes model outputs is out.
- No memory increase beyond tiny host-side state (≤ a few MB); no new hardware of any kind; no model retraining of the
  target or drafter (a small cache-policy model trained on traces is fine).
- The policy must be computable in the engine at eviction time from information the engine has THEN (past routes,
  this cycle's per-row picks and weights, draft tokens / lookahead predictions if you argue they are available).
  No peeking at future routes except to build labels.

## Common evaluation (mandatory, so results compare)
- Traces: ~/.kaplumba/dev/r95/traces/*.routes.jsonl (SPLASH_MOE_TRACE format: {"type":"routes","block","phase",
  "rows","selected" (rows x 11 incl. shared id 512),"weight_bits" (float32 bits),"verify_rows" (live rows per
  lane),...}). sc1/sc2: chat config, 2 turns x ~192 tokens each. s91p1: no weights.
- Baseline + scorer: eval_baseline.py in the spec folder (copy it; read simulate()). Per-layer cache of S slots;
  all of a cycle's routed experts are admitted, then trim to S; score = hit rate on decode accesses of the SECOND
  half of each layer's cycles (train on the first half only). Report S = 20 and S = 45 for sc1 AND sc2, with
  lfud0 (≈ engine LRFU) and belady from the same scorer, as a table. Also report cross-trace: train sc1 → test sc2.
- Engine cost: estimate per-eviction compute (µs) and state bytes.

## Requirements
R1. Each agent does ONLY its assigned angle (tasks/aNN.md), writes out/report.md with the table, method, numbers
    labelled MEASURED/DERIVED/GUESS, cost estimate, and a verdict (gain over lfud0 in points at S=20/45).
R2. Any claimed gain must survive a sabotage check (e.g. shuffle the key → hit rate must fall to ~LRU or below),
    recorded in the report.
R3. Stop when the report is written; 5-line summary.

## Acceptance
Coordinator ranks the 10 reports by measured cross-trace gain over lfud0 at S=20 and S=45 and specs the winner(s).
