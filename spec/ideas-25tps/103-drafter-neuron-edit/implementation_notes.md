# implementation notes
- Root-cause hypothesis for ft3 +0.8%: loss.py uses batch["unary"] = stored dump logits (no gradient to body unary path).

## 2026-11-24 results (edit.py, 2171 train / 983 held-out cycles, base held-out ledger 10.14)
| run | edited | held-out ledger | train300 |
|---|---|---|---|
| L4n256 lr1e-4 | 256 layer-4 MLP neurons (up/gate/down) | 9.96–10.07 | — |
| L4n256rand | 256 random neurons | 10.08–10.11 | — |
| L4n64down lr3e-5 acc8 | 64 down_proj cols | 10.14 (flat @100; run ended) | 10.59→10.66 |
| SEL16 lr1e-4 acc8 (Codex r1 plan) | top-16 selector hidden_projection rows | 10.11–10.13 | 10.59→10.73 |
| SEL16rand | 16 random selector rows | 10.12–10.14 | 10.59→10.81 |
Pattern: every edit fits train, none moves held-out; attributed == random. With 3.1k cycles, sparse edits overfit.
Codex gpt-6.2-astra r1 (discussion/r1-out.txt): body edits a dead end; selector edit one bounded try, needs ~40k fresh
cycles split by conversation; max upside ~+5% ledger (10.65). Selector try on existing data: NO gain.
Remaining open lever: collect ~40k cycles (multi-hour engine dump run) and repeat SEL16 — not run (user: short tests only).
