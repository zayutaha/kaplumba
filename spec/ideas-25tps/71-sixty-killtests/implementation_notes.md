# 71 implementation notes
- 2026-11-20 spec written after user confirmed: kill-test each idea, read-only only (no GPU/model/
  build/edits, no new hardware, no memory increase), all 60 agents launched in parallel, output =
  verbatim log + ranked shortlist. Prior pivot context: ~20 idea agents hit 16 GB compressor /
  37 GB swap from many gpujob model runs; this batch is strictly offline to avoid that.
- Idea source: `.../70-sixteen-at-10gb/ideas/SIXTY.md` (30 decode + 30 prefill, each with a cheap kill test).
- Engine agents may read: `~/.kaplumba/dev/splash-exact` (= wt-stack, HEAD at spec 70 dfcca31),
  Rust engine `~/coding/kaplumba/crates/`, offline data `~/.kaplumba/data/draft-proofreader/`.
- Prior negatives (do not re-propose): SIXTY.md front matter checked against LOG.md, PREFILL_LOG.md,
  EXTREME_LOG.md, SHORTLIST.md, specs 67/69.
- Reports go to `.../70-sixteen-at-10gb/ideas/SIXTY_LOG.md` and `SIXTY_SHORTLIST.md`.
- No engine binary, config, or committed engine file is touched by this spec.

## Results (2026-11-20)
- All 60 agents (D01–D30, P01–P30) launched in parallel as read-only `explore` subagents; all 60 returned.
  No agent edited/committed a file or ran a model/GPU/build command. Memory stayed safe.
- Outputs: `.../70-sixteen-at-10gb/ideas/SIXTY_LOG.md` (60 near-verbatim reports, 0 placeholders) and
  `SIXTY_SHORTLIST.md` (ranked). Verdicts: **43 KILL, 16 SURVIVES-NEEDS-LIVE, 1 WAIVER-REQUIRED**.
- Dominant kill reason: already implemented in splash-exact (typeahead, persistent prefix cache, expert page-cache
  flags, drafter head-sharing, 4-bit drafter, QSA indexer skip) or duplicate of a prior measured kill (drafter
  fine-tune, merged-chunk S1d, protect-decode, cost-min width, 15 GB arena config).
- Top survivors by payoff/cost: P10 (prefill on arrival, 8.2× measured at d=382), D23 (I1, +8–12% tg/s),
  P29 (fixed split-K, unlocks typeahead at any cut — waiver already approved in spec 59), D05 (unused lanes).
- P14 flagged SURVIVES by rule but coordinator recommends KILL: four archived live runs refute thermal throttling,
  and powermetrics needs interactive sudo (refused via `sudo -n`).
- D22 is the lone WAIVER-REQUIRED: mechanism already exists, needs the repeatedly-refused memory-cap raise.
- No coverage claims made (AGENTS §3); survivors still require live A/B + sabotage before any speed claim.
