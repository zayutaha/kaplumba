# Spec 60: decode speed ideas (freebuff)

## Goal
Find concrete, exact ways to raise decode speed (tokens/s while the answer streams) in splash-chat, today ~15 tok/s
with a ~123 ms mean cycle (≈53% SSD expert waits, 33% GPU, 13.5% host; drafter ~5-7 ms/step). First deliverable is
a ranked, evidence-backed idea list; implementation comes in a later amendment after coordinator review.

## Restrictions
- Bitwise/greedy-identical output; sampling distribution unchanged. No quantisation change, no expert skipping.
- Memory not higher (decode). No new hardware. No Python in engine code.
- All builds/GPU/model runs via spec/ideas-25tps/bench_common/gpujob.py only; one at a time.
- Do not duplicate in-flight work: spec 59 (follow-up TTFT), prefill-800 (cold prefill).

## Requirements
- R1 Decode cycle ledger from existing evidence (cite files) + at most one fresh traced decode run via gpujob.
- R2 Up to 5 ideas, each: mechanism with path:line, why exact, memory delta, expected ms/cycle (MEASURED/DERIVED/GUESS),
  checked against past dead ends in spec/ideas-25tps/*/implementation_notes.md and SESSION-2026-11-15-insights.md.
- R3 For the top idea only: a microbenchmark or trace that supports the estimate.

## Acceptance
ideas.md under this folder with R1-R3, every number labelled; coordinator spot-checks 5 citations.

## Open questions
- Which decode metric the user cares most about (sampled tok/s per the project convention).
