# 71 — Kill-test the 60 ideas (one read-only agent per idea)

## Goal
Evaluate every idea in `spec/ideas-25tps/70-sixteen-at-10gb/ideas/SIXTY.md` (30 decode + 30 prefill),
one agent per idea, and return a curated verdict for each: **KILL** (its cheap kill test fails),
**SURVIVES–NEEDS-LIVE** (offline portion passes, live GPU/SSD test still required), or
**WAIVER-REQUIRED** (idea needs approval of a standing rule before it can proceed).
Aggregate all 60 reports verbatim into a `LOG.md` and a ranked `SHORTLIST.md`.

## Non-goals / restrictions
- Agents are **read-only**: no file edits, no commits, no shell/build/model/GPU/SSD/powermetrics runs.
  They report via their final response only. (User directive 2026-11-20: last batch hit ~16 GB
  compressor / 37 GB swap; memory risk must be zero.)
- No new or external hardware. No increase to the ~10.7 GB memory footprint. No KV quantisation.
  No quality loss. No Python in engine code (offline analysis only).
- Do not re-propose ideas already killed in `SIXTY.md`'s LOG/PREFILL_LOG/EXTREME_LOG/SHORTLIST/spec 67/69.
- Agents decide verdicts from code/data reading and offline arithmetic only; anything needing a live
  run is labelled NEEDS-LIVE, never claimed as measured.

## Requirements
- R1 One agent per idea, labelled D01–D30 (decode) and P01–P30 (prefill), matching SIXTY.md numbering.
- R2 Each agent attempts the idea's stated "kill test" using only read-only inspection of the engine
  source (`~/.kaplumba/dev/splash-exact`, alias `wt-stack`) and any offline data under `~/.kaplumba/`;
  GPU/model-dependent kill tests are reported as NEEDS-LIVE with the exact command that would settle them.
- R3 Each report contains: idea restated in one line, tag ([EXACT]/[WAIVER]), verdict, evidence with
  `path:line` citations, the kill-test result, and (where a measurement could be reasoned about offline)
  an explicit MEASURED / DERIVED / GUESS label.
- R4 All 60 final responses are saved verbatim (or near-verbatim) to `ideas/SIXTY_LOG.md`.
- R5 A ranked `ideas/SIXTY_SHORTLIST.md` lists ideas that survived, ordered by expected payoff vs cost,
  with KILL and WAIVER groups called out separately.
- R6 No memory/quality/hardware rule is violated at any point; no engine binary or config is changed.

## Acceptance criteria
- A1 Exactly 60 reports exist in SIXTY_LOG.md, one per idea, each with a verdict and evidence.
- A2 SIXTY_SHORTLIST.md ranks every surviving idea and separately lists KILL / WAIVER ideas.
- A3 No agent edited or committed any file; no GPU/model run occurred (memory stayed safe).

## Open questions
- None. Agent type (kill-test), GPU policy (read-only only), launch (all 60 parallel), and output
  (log + ranked shortlist) were confirmed by the user 2026-11-20.
