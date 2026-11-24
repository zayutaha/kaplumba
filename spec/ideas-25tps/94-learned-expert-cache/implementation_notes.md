# implementation notes — 94 learned expert cache (offline phase)
User 2026-11-24: "train a model that makes the cache perfect... extremely fast to train so we can iterate".
- Tool: learn.py (sklearn HGB / logistic; features per (layer, expert) per cycle: age, log age, lifetime freq,
  decayed counts (0.5/0.8/0.95), layer, used-now, rows picking it, weight sum, picked by row 0, decayed weight
  (0.5/0.85), prompt-prefill usage). Label = cycles to next use (Belady key); train first half / test second half.
  Runs in 3–7 s. Input: SPLASH_MOE_TRACE routes.jsonl (needs weight_bits/verify_rows) or conv17.py output.
- MEASURED (trace out92/sc1: stack-s92 chat config, 2 turns x 192 tok, 6672 route records), hit rate:
  | slots/layer | LRU | LFU-decay0.5 (≈engine LRFU) | learned GBM next1 | learned linear | Belady |
  | 20 (~2.0 GB) | 25.1 | 29.8 | 32.1 | 31.2 | 43.7 |
  | 25 (~2.5 GB) | 31.2 | 35.6 | 38.0 | 37.0 | 51.6 |
  | 45 (~4.5 GB) | 52.1 | 53.5 | 55.6 | 54.9 | 69.2 |
  History-only features (routes91 trace) gave learned ≈ LRU (+0–2). Per-row pick strength is the useful signal.
  Prefill-usage feature: no gain. Targets: next1 classifier > next2 > next4 ≈ dist regression.
- Ceiling context: spec 27 measured a perfect 1-cycle "keep" oracle at +2.3 pt hit / +3.5% tg. Belady's 15–20 pt
  lead needs 5–50-cycle horizons (conversation-dependent) — not predictable from engine state. Learned (+2.1 pt vs
  LRFU-like) is near the 1-cycle ceiling.
- Live cache-size sweep q7 (MEASURED, stack-s92, quick, 2 reps): 4540M 13.34/13.23 @10.41 GB; 4040M 12.75/12.65
  @9.89 GB (−4.5%); 3540M 12.37/12.25 @9.36 GB (−7.5%).
- Plan: if the longer trace (sc2) confirms, implement the LINEAR model as SPLASH_EXPERT_CACHE_POLICY=learned (15-feature
  dot product per candidate) and ship at ~4.0 GB expert memory (≈ today's speed, −0.5 GB).
- 2026-11-24 Sonnet worker T1–T4 done; committed agent/94-learned (see git log). Features match learn.py (max diff 4.8e-6); 9 sabotages caught; eviction 1.6–1.7 µs MEASURED. Open: routingWeights host-readability at route(), prefetched-unrouted slots score −inf, cross-block score comparison. Live A/B deferred until spec 95's 33 research agents finish (CPU load would skew timing).
- LIVE A/B (MEASURED, quick tg4, old server root via run69q92.py; build-94 = agent/92-pipe base):
  ab2: LRFU 12.98/13.42, learned 11.65/11.46 (−13%), learned@4040M 10.91/11.32.
  Variant (fresh loads score +inf instead of −inf, so prefetched slots survive): ab3 LRFU 13.48/13.63,
  learned 11.53/11.46 (−15%). Not the cause.
- VERDICT: KILLED. The engine's LRFU is better than the sim's lfud0 proxy (it also carries lookahead "votes"/potential
  and interacts with the page cache); a +2-pt sim gain over a proxy does not survive. Sim-only cache wins are not
  trustworthy on this box (see also spec 97).
