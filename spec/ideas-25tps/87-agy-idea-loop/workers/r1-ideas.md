Read WORKER-RULES.md first.

Round 1 of spec /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/87-agy-idea-loop/ (read spec.md and
../85-ssd-saturation/research/t1r-report.md and ../85-ssd-saturation/implementation_notes.md first).

TASK (ideas only — do not edit code, do not run the model, do not build):
Propose at least 8 "crazy but exact" ideas for making splash-chat decode faster at 10.7 GB, tg4 multi-turn sampled.
Write them to out/r1/ideas.md. For EACH idea give:
1. Mechanism in one paragraph (what physical cost it removes: SSD bytes, GPU time, host wait, idle gap, or tokens per cycle).
2. Which measured result it relies on, with the spec/path it came from, and whether any already-measured result contradicts it.
3. Expected tok/s gain with label DERIVED or GUESS and the arithmetic.
4. Cheapest test that would show it is worth building (offline if possible).
5. Files it would touch (runtime/... path and line if known).

Rules:
- Do NOT repeat ideas already killed in t1r-report.md §2b/§4 or spec 85 T2a/T2b/T2c or spec 86 unless you name the new mechanism.
- No retraining of the drafter. No more memory. No new hardware of any kind.
- Exact output only.
- Rank the ideas by expected gain ÷ cost of the cheapest test.

Stop when out/r1/ideas.md is written. Finish with a 5-line summary: the top 3 ideas and their ranks.
