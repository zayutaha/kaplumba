Read WORKER-RULES.md first. Spec: /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/87-agy-idea-loop/ (spec.md,
implementation_notes.md). Also read spec/ideas-25tps/88-single-lane-slot-floor/implementation_notes.md and
spec/ideas-25tps/89-draft-temperature-scale/implementation_notes.md (both in /Users/zayaantaha/coding/kaplumba).

Round 3 — ideas only (no code edits, no model runs, no builds). Write to out/r3/ideas.md. Your round-2 list is in
out/r2/ideas.md; ideas 1–2 became spec 88 (+4.2%, measured), idea 3 became spec 89 (scale 1.2 ≈ +0.7, measured,
being confirmed). We are at ~12.3–12.8 tok/s; the goal is 18, exact, ≤10.70 GB steady, no new hardware, no retraining.

Q1 (most important): spec 89 scale 1.2 raised tok/s ~6% while mean tok/cycle barely moved (2.57 vs 2.57). Read
runtime/metal/kernels/decode/sampling.metal (draft_select_dflash ~1340-1500, the verify acceptance and the verify-row
model draft_verify_rows), runtime/ops/DraftSelector.cpp, and explain the mechanism with code citations. What does it
predict for scale 1.5 / 2.0? Is there a principled optimal q (e.g. q matched to the target's tempered distribution, or
a per-position scale fitted from logged acceptance), still exact?
Q2: ≥6 new ideas on H1–H4 (see workers/r2-ideas.md) that build on these two wins, each with mechanism, measured
evidence path, closest killed idea and why different, DERIVED/GUESS tok/s on the P0 ledger
tok/s = 2.4295·1000/(MB_phys/4.25 + idle_ms), cheapest test, files touched. Rank by gain ÷ test cost.
Stop when out/r3/ideas.md is written; 5-line summary.
