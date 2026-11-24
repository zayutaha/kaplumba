# implementation notes
- T1: scorer sabotage MEASURED: random arena eviction −0.08 (arena order barely matters once the tier is exclusive), random tier eviction −2.15, file-reading policy REJECTED. Cross-layer leakage fixed by time-major simulation. Free memory 5.5 GB at launch ⇒ memory gate (3 GB) will hold ~12–15 leads.
- 2026-11-24 13:00 swarm STOPPED after 43/200 waves (122 findings, 175 scored policies): opencode free usage limit
  reached for ALL free models (hy4, deepseek, mimo, nemotron, flint: "Free usage limit reached").
- METRIC BUG found: cross (train sc1 → test sc2) is leaky — sc1/sc2 are the same prompts, 76.3% of (layer, cycle)
  expert sets identical, so kNN/trajectory policies memorise sc2's future (top "cross" 75.78 > Belady bound 75.33).
  Valid numbers = own-trace splits. Best MEASURED: sc1_T30 71.15 (T08-w01-s2) vs today 68.2; sc2_T30 71.09
  (T10-w02-s2) vs 68.56; sc2_T40 74.48 vs 71.99; bound 75.4/75.3/79.8. ⇒ +2.5–3 pts over exclusive-today.
- Fix before any resume: primary = own-trace splits, plus a held-out trace with DIFFERENT prompts (one model run).
- Board, findings, teams, policies mirrored into this folder (board/, policies/).
