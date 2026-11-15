# 35 late-prediction-rescue — why are 27% of demand loads correct-but-late predictions, and can earlier submit fix it?
Source: agy r42 turn3 #1 (~/.kaplumba/scratch/research/agy/r42/turn3-full.md). Measured: 23,630 of 88,906 demand loads were
correct predictions that arrived late (splash-ssd-stall-rootcause notes). agy claims ahead reads are submitted late in layer
staging (ExpertStore.cpp ~1903) — but SPLASH_EXPERT_EARLY_AHEAD=1 already ships (ssd-fill-gaps notes). Verify.
## Goal (offline, no model runs)
Using the existing per-read trace spec/splash-ssd-fill-gaps/evidence/t2-base/trace.csv.gz (+ gap_report), measure for
correct-but-late predicted reads: submit time, start, end vs the moment demand needed them (lead time histogram); queue vs
service share of their lateness; and when in the cycle/layer the prediction became available. Decide which lever applies:
(a) submit earlier (prediction available earlier than submitted), (b) prioritize them over other speculative reads,
(c) nothing (prediction only exists too late). Estimate ms/cycle saved with arithmetic; go only if >= 5 ms/cycle (~+5%).
## Restrictions
Offline only, no engine edits, scripts under ~/.kaplumba/scratch/r35 (no Python in the repo).
## Acceptance
implementation_notes.md with histogram numbers, chosen lever, ms estimate, go/kill. If the trace lacks needed fields, say
exactly which fields and stop.
