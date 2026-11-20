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
